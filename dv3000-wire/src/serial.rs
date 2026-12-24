//! Request / reply transport for DV3000 packets over a serial stream
//! (ThumbDV / DV3000 over USB-serial).  Shared by the `ambe` crate's
//! ThumbDV backends and the `ambeserver` serial relay.
//!
//! The stream has no framing beyond `START_BYTE` and no sequence
//! numbers, so each request first discards unread input (e.g. a late
//! reply to a timed-out request, which would otherwise pair with
//! this request and skew every later frame by one), then reads until
//! a packet that answers it (`is_reply_to`) arrives or the deadline
//! passes.  Garbage and false starts are skipped byte by byte, so a
//! misaligned stream resyncs on the next real packet.

use std::io;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::time::Duration;
use std::time::Instant;

use tracing::debug;
use tracing::warn;

use crate::HEADER_SIZE;
use crate::MAX_PACKET;
use crate::Packet;
use crate::START_BYTE;
use crate::is_control;
use crate::is_reply_to;
use crate::parse;

/// Reply deadline for control requests (RESET, RATEP, GAIN, PRODID).
/// Init / reconfigure only, so generous: chip reset is slow relative
/// to a voice frame, and failing startup on it gains nothing.
pub const CONTROL_TIMEOUT: Duration = Duration::from_secs(2);

/// Reply deadline for per-frame voice requests (encode / decode).
/// Worst case round trip is ~40 ms: a 329-byte audio packet takes
/// ~14 ms at 230400 baud (7 ms at 460800) plus up to a frame time of
/// chip processing.  100 ms keeps >2x margin while failing a stalled
/// chip within ~2 bursts instead of seconds.
pub const VOICE_TIMEOUT: Duration = Duration::from_millis(100);

/// Serial transport failure.
#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// No matching reply arrived within the request's deadline.
    #[error("no reply from device within {0:?}")]
    Timeout(Duration),
}

/// Serial port operations [`SerialTransport`] needs; a trait so tests
/// can drive the transport with an in-memory fake device.
pub trait SerialIo: Read + Write {
    fn set_read_timeout(&mut self, timeout: Duration) -> io::Result<()>;

    /// Discard bytes received but not yet read.
    fn discard_input(&mut self) -> io::Result<()>;
}

#[cfg(feature = "serialport")]
impl SerialIo for Box<dyn serialport::SerialPort> {
    fn set_read_timeout(&mut self, timeout: Duration) -> io::Result<()> {
        Ok(self.set_timeout(timeout)?)
    }

    fn discard_input(&mut self) -> io::Result<()> {
        Ok(self.clear(serialport::ClearBuffer::Input)?)
    }
}

/// DV3000 request / reply transport over serial port `P`.
pub struct SerialTransport<P> {
    port: P,
    /// Bytes read from the port but not yet consumed as a packet.
    pending: Vec<u8>,
}

impl<P: SerialIo> SerialTransport<P> {
    pub fn new(port: P) -> Self {
        Self {
            port,
            pending: Vec::with_capacity(2 * MAX_PACKET),
        }
    }

    /// Send `request` and return the first packet that answers it, or
    /// `TransportError::Timeout` if none arrives within the request's
    /// deadline (`CONTROL_TIMEOUT` / `VOICE_TIMEOUT`).
    pub fn send_recv(&mut self, request: &[u8]) -> Result<Packet, TransportError> {
        let (packet, len) = self.exchange(request)?;
        self.pending.drain(..len);
        Ok(packet)
    }

    /// [`Self::send_recv`], returning the reply's raw bytes.
    pub fn send_recv_raw(&mut self, request: &[u8]) -> Result<Vec<u8>, TransportError> {
        let (_, len) = self.exchange(request)?;
        Ok(self.pending.drain(..len).collect())
    }

    /// Send `request` and wait for its reply, left at the front of
    /// `pending`; returns it parsed and its length.
    fn exchange(&mut self, request: &[u8]) -> Result<(Packet, usize), TransportError> {
        self.port.discard_input()?;
        self.pending.clear();
        self.port.write_all(request)?;
        self.port.flush()?;
        let timeout = if is_control(request) {
            CONTROL_TIMEOUT
        } else {
            VOICE_TIMEOUT
        };
        let deadline = Instant::now() + timeout;
        loop {
            let Some((packet, len)) = self.next_packet() else {
                self.fill(deadline, timeout)?;
                continue;
            };
            if is_reply_to(request, &packet) {
                return Ok((packet, len));
            }
            warn!("DV3000 serial: discarding unexpected packet {packet:?}");
            self.pending.drain(..len);
        }
    }

    /// Parse one well-formed packet at the front of `pending`, dropping
    /// garbage before it; returns it and its length (still in
    /// `pending`), or `None` if more bytes are needed.  A `START_BYTE`
    /// whose header or packet is invalid is a false start: drop that
    /// one byte and rescan.
    fn next_packet(&mut self) -> Option<(Packet, usize)> {
        loop {
            let start = self
                .pending
                .iter()
                .position(|&b| b == START_BYTE)
                .unwrap_or(self.pending.len());
            if start > 0 {
                debug!("DV3000 serial: skipping {start} bytes before start byte");
                self.pending.drain(..start);
            }
            if self.pending.len() < HEADER_SIZE {
                return None;
            }
            let payload_len = u16::from_be_bytes([self.pending[1], self.pending[2]]) as usize;
            let total = HEADER_SIZE + payload_len;
            if total <= MAX_PACKET {
                if self.pending.len() < total {
                    return None;
                }
                match parse(&self.pending[..total]) {
                    Ok((packet, consumed)) => return Some((packet, consumed)),
                    Err(e) => debug!("DV3000 serial: false start: {e}"),
                }
            }
            self.pending.drain(..1);
        }
    }

    /// Append whatever the port has to `pending`, waiting no later
    /// than `deadline`.
    fn fill(&mut self, deadline: Instant, timeout: Duration) -> Result<(), TransportError> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(TransportError::Timeout(timeout));
        }
        self.port.set_read_timeout(remaining)?;
        let mut chunk = [0u8; MAX_PACKET];
        match self.port.read(&mut chunk) {
            Ok(0) => Err(io::Error::from(ErrorKind::UnexpectedEof).into()),
            Ok(len) => {
                self.pending.extend_from_slice(&chunk[..len]);
                Ok(())
            }
            Err(e) if e.kind() == ErrorKind::TimedOut => Err(TransportError::Timeout(timeout)),
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(()),
            Err(e) => Err(e.into()),
        }
    }
}

/// In-memory serial device for transport tests, here and in
/// consumers.
#[cfg(any(test, feature = "testing"))]
pub mod fake {
    use std::collections::VecDeque;
    use std::io;
    use std::io::ErrorKind;
    use std::io::Read;
    use std::io::Write;
    use std::time::Duration;

    use super::SerialIo;

    /// Most bytes one fake `read` returns, so packets arrive split
    /// across reads like they do from a real UART.
    const READ_CHUNK: usize = 7;

    /// Fake serial device: each write releases the next scripted reply
    /// into the input buffer.
    pub struct FakePort {
        /// Bytes "received" from the device, not yet read.
        pub input: VecDeque<u8>,
        /// Device output per request, in order; one entry is
        /// released into `input` per write.
        replies: VecDeque<Vec<u8>>,
        /// Last read timeout the transport set.
        pub read_timeout: Option<Duration>,
    }

    impl FakePort {
        /// `stale` is input already buffered before the first request.
        pub fn new(stale: &[u8], replies: Vec<Vec<u8>>) -> Self {
            Self {
                input: stale.iter().copied().collect(),
                replies: replies.into(),
                read_timeout: None,
            }
        }
    }

    impl Read for FakePort {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.input.is_empty() {
                return Err(ErrorKind::TimedOut.into());
            }
            let len = buf.len().min(READ_CHUNK).min(self.input.len());
            for (dst, src) in buf.iter_mut().zip(self.input.drain(..len)) {
                *dst = src;
            }
            Ok(len)
        }
    }

    impl Write for FakePort {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(reply) = self.replies.pop_front() {
                self.input.extend(reply);
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl SerialIo for FakePort {
        fn set_read_timeout(&mut self, timeout: Duration) -> io::Result<()> {
            self.read_timeout = Some(timeout);
            Ok(())
        }

        fn discard_input(&mut self) -> io::Result<()> {
            self.input.clear();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use dmr_types::AMBE_FRAME_SIZE;
    use dmr_types::AmbeFrame;
    use dmr_types::PCM_SAMPLES;
    use dmr_types::PcmFrame;

    use super::fake::FakePort;
    use super::*;
    use crate::build_ambe;
    use crate::build_audio;
    use crate::build_ready;
    use crate::build_reset;
    use crate::is_ready;

    const SILENT_PCM: PcmFrame = [0; PCM_SAMPLES];

    fn frame(fill: u8) -> AmbeFrame {
        [fill; AMBE_FRAME_SIZE]
    }

    fn encode(transport: &mut SerialTransport<FakePort>) -> Result<AmbeFrame, TransportError> {
        match transport.send_recv(&build_audio(&SILENT_PCM))? {
            Packet::Ambe(frame) => Ok(frame),
            other => panic!("expected AMBE, got {other:?}"),
        }
    }

    #[test]
    fn garbage_and_false_starts_are_skipped() {
        let reply = [
            // Plain garbage.
            &[0x00, 0xff][..],
            // START_BYTE with an oversized length.
            &[START_BYTE, 0xff, 0xff, 0x00],
            // START_BYTE with a plausible header but unknown type.
            &[START_BYTE, 0x00, 0x01, 0x07],
            &build_ambe(&frame(3)),
        ]
        .concat();
        let mut transport = SerialTransport::new(FakePort::new(&[], vec![reply]));
        assert_eq!(encode(&mut transport).unwrap(), frame(3));
    }

    #[test]
    fn unexpected_packets_are_discarded() {
        // Stale input (a late reply still buffered) is discarded before
        // the request; a wrong-kind packet that arrives after it is
        // skipped by reply matching.
        let reply = [
            build_ready(),
            build_audio(&SILENT_PCM),
            build_ambe(&frame(5)),
        ]
        .concat();
        let mut transport =
            SerialTransport::new(FakePort::new(&build_ambe(&frame(4)), vec![reply]));
        assert_eq!(encode(&mut transport).unwrap(), frame(5));
    }

    #[test]
    fn late_reply_does_not_skew_next_request() {
        let mut transport = SerialTransport::new(FakePort::new(
            &[],
            vec![vec![], build_ambe(&frame(2)), build_ambe(&frame(3))],
        ));
        assert!(matches!(
            encode(&mut transport),
            Err(TransportError::Timeout(VOICE_TIMEOUT))
        ));
        // Reply to the timed-out request arrives before the next one.
        transport.port.input.extend(build_ambe(&frame(1)));
        assert_eq!(encode(&mut transport).unwrap(), frame(2));
        assert_eq!(encode(&mut transport).unwrap(), frame(3));
    }

    #[test]
    fn timeouts_follow_request_kind() {
        let mut transport = SerialTransport::new(FakePort::new(&[], vec![]));
        assert!(matches!(
            encode(&mut transport),
            Err(TransportError::Timeout(VOICE_TIMEOUT))
        ));
        assert!(transport.port.read_timeout.unwrap() <= VOICE_TIMEOUT);
        assert!(matches!(
            transport.send_recv(&build_reset()),
            Err(TransportError::Timeout(CONTROL_TIMEOUT))
        ));
        assert!(transport.port.read_timeout.unwrap() > VOICE_TIMEOUT);
    }

    #[test]
    fn reset_gets_ready() {
        let mut transport = SerialTransport::new(FakePort::new(&[], vec![build_ready()]));
        assert!(is_ready(&transport.send_recv(&build_reset()).unwrap()));
    }

    #[test]
    fn raw_reply_is_exact_packet_bytes() {
        let reply = build_ambe(&frame(6));
        let mut transport = SerialTransport::new(FakePort::new(
            &[],
            vec![[&[0x00][..], &build_ready(), &reply, &[0xff]].concat()],
        ));
        assert_eq!(
            transport.send_recv_raw(&build_audio(&SILENT_PCM)).unwrap(),
            reply
        );
    }
}
