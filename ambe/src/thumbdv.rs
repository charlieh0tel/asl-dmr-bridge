//! ThumbDV serial backend.
//!
//! Communicates directly with a DVSI AMBE-3000 device (ThumbDV, DV3000,
//! etc.) over USB-serial using the DV3000 packet protocol.

use std::io;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
#[cfg(target_os = "linux")]
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;

use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::Decoder;
use crate::Encoder;
use crate::VocoderError;
use crate::chip::ChipClient;
use crate::chip::build_ambe_for_bits;
use dmr_types::AmbeFrame;
use dmr_types::PcmFrame;
use dv3000_wire::HEADER_SIZE;
use dv3000_wire::MAX_PACKET;
use dv3000_wire::Packet;
use dv3000_wire::START_BYTE;
use dv3000_wire::build_ambe;
use dv3000_wire::build_ambe_lost_frame;
use dv3000_wire::build_audio;
use dv3000_wire::build_gain;
use dv3000_wire::build_prodid;
use dv3000_wire::build_ratep_custom;
use dv3000_wire::build_ratep_dmr;
use dv3000_wire::build_reset;
use dv3000_wire::is_control;
use dv3000_wire::is_gain_ack;
use dv3000_wire::is_ratep_ack;
use dv3000_wire::is_ready;
use dv3000_wire::is_reply_to;
use dv3000_wire::parse;

const DEFAULT_BAUD: u32 = 460_800;
const REQUIRED_LATENCY_MS: u32 = 1;

/// Reply deadline for control requests (RESET, RATEP, GAIN, PRODID).
/// Init / reconfigure only, so generous: chip reset is slow relative
/// to a voice frame, and failing startup on it gains nothing.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(2);

/// Reply deadline for per-frame voice requests (encode / decode).
/// Worst case round trip is ~40 ms: a 329-byte audio packet takes
/// ~14 ms at 230400 baud (7 ms at the 460800 default) plus up to a
/// frame time of chip processing.  100 ms keeps >2x margin while
/// failing a stalled chip within ~2 bursts instead of seconds.
const VOICE_TIMEOUT: Duration = Duration::from_millis(100);

/// sysfs `latency_timer` for serial device `path`.  Resolves symlinks
/// first so `/dev/serial/by-id/...` maps to its `ttyUSBn`.
#[cfg(target_os = "linux")]
fn latency_timer_path(path: &str) -> std::io::Result<PathBuf> {
    let device = std::fs::canonicalize(path)?;
    let dev_name = device.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} has no file name", device.display()),
        )
    })?;
    Ok(Path::new("/sys/bus/usb-serial/devices")
        .join(dev_name)
        .join("latency_timer"))
}

/// Check that the FTDI latency_timer is configured for low latency.
/// Since kernel 4.4.52 the default is 16ms, too slow for ThumbDV.
/// We only detect and reject; setting it requires elevated privileges.
/// If the check can't run (non-FTDI device, no sysfs) it warns and
/// passes; opening the port reports a bad path.
#[cfg(target_os = "linux")]
fn check_latency_timer(path: &str) -> Result<(), VocoderError> {
    let sysfs = match latency_timer_path(path) {
        Ok(sysfs) => sysfs,
        Err(e) => {
            warn!("{path}: cannot resolve device, skipping FTDI latency_timer check: {e}");
            return Ok(());
        }
    };
    let content = match std::fs::read_to_string(&sysfs) {
        Ok(s) => s,
        Err(e) => {
            warn!(
                "{path}: cannot read {}, skipping FTDI latency_timer check \
                 (expected for non-FTDI devices): {e}",
                sysfs.display()
            );
            return Ok(());
        }
    };
    let latency: u32 = content.trim().parse().map_err(|e| {
        // Refuse to silently pass: an unparseable latency_timer means
        // the sysfs file is wrong, not that the device is fast.
        VocoderError::Init(format!(
            "{path}: cannot parse {} contents {:?}: {e}",
            sysfs.display(),
            content.trim(),
        ))
    })?;
    if latency > REQUIRED_LATENCY_MS {
        return Err(VocoderError::Init(format!(
            "{path}: FTDI latency_timer is {latency}ms (need {REQUIRED_LATENCY_MS}ms). \
             Fix with: echo {REQUIRED_LATENCY_MS} | sudo tee {}",
            sysfs.display()
        )));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn check_latency_timer(_path: &str) -> Result<(), VocoderError> {
    Ok(())
}

/// Serial port operations [`SerialDvTransport`] needs; a trait so
/// tests can drive the transport with an in-memory fake device.
trait SerialIo: Read + Write {
    fn set_read_timeout(&mut self, timeout: Duration) -> io::Result<()>;

    /// Discard bytes received but not yet read.
    fn discard_input(&mut self) -> io::Result<()>;
}

impl SerialIo for Box<dyn serialport::SerialPort> {
    fn set_read_timeout(&mut self, timeout: Duration) -> io::Result<()> {
        Ok(self.set_timeout(timeout)?)
    }

    fn discard_input(&mut self) -> io::Result<()> {
        Ok(self.clear(serialport::ClearBuffer::Input)?)
    }
}

/// Request / reply transport for DV3000 packets over a serial stream.
/// Shared by [`ThumbDv`] and [`ThumbDvClient`].
///
/// The stream has no framing beyond `START_BYTE` and no sequence
/// numbers, so each request first discards unread input (e.g. a late
/// reply to a timed-out request, which would otherwise pair with
/// this request and skew every later frame by one), then reads until
/// a packet that answers it (`is_reply_to`) arrives or the deadline
/// passes.  Garbage and false starts are skipped byte by byte, so a
/// misaligned stream resyncs on the next real packet.
struct SerialDvTransport<P> {
    port: P,
    /// Bytes read from the port but not yet consumed as a packet.
    pending: Vec<u8>,
}

impl SerialDvTransport<Box<dyn serialport::SerialPort>> {
    fn open(path: &str, baud: Option<u32>) -> Result<Self, VocoderError> {
        let baud = baud.unwrap_or(DEFAULT_BAUD);
        let port = serialport::new(path, baud)
            .timeout(CONTROL_TIMEOUT)
            .open()
            .map_err(|e| VocoderError::Init(format!("opening {path} at {baud} baud: {e}")))?;
        Ok(Self::new(port))
    }
}

impl<P: SerialIo> SerialDvTransport<P> {
    fn new(port: P) -> Self {
        Self {
            port,
            pending: Vec::with_capacity(2 * MAX_PACKET),
        }
    }

    /// Send `request` and return the first packet that answers it, or
    /// `VocoderError::Timeout` if none arrives within the request's
    /// deadline (`CONTROL_TIMEOUT` / `VOICE_TIMEOUT`).
    fn send_recv(&mut self, request: &[u8]) -> Result<Packet, VocoderError> {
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
            let packet = match self.take_packet() {
                Some(packet) => packet,
                None => {
                    self.fill(deadline, timeout)?;
                    continue;
                }
            };
            if is_reply_to(request, &packet) {
                return Ok(packet);
            }
            warn!("ThumbDV: discarding unexpected packet {packet:?}");
        }
    }

    /// Pop one well-formed packet off the front of `pending`, dropping
    /// garbage before it; `None` if more bytes are needed.  A
    /// `START_BYTE` whose header or packet is invalid is a false start:
    /// drop that one byte and rescan.
    fn take_packet(&mut self) -> Option<Packet> {
        loop {
            let start = self
                .pending
                .iter()
                .position(|&b| b == START_BYTE)
                .unwrap_or(self.pending.len());
            if start > 0 {
                debug!("ThumbDV: skipping {start} bytes before start byte");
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
                    Ok((packet, consumed)) => {
                        self.pending.drain(..consumed);
                        return Some(packet);
                    }
                    Err(e) => debug!("ThumbDV: false start: {e}"),
                }
            }
            self.pending.drain(..1);
        }
    }

    /// Append whatever the port has to `pending`, waiting no later
    /// than `deadline`.
    fn fill(&mut self, deadline: Instant, timeout: Duration) -> Result<(), VocoderError> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(VocoderError::Timeout(timeout));
        }
        self.port.set_read_timeout(remaining)?;
        let mut chunk = [0u8; MAX_PACKET];
        match self.port.read(&mut chunk) {
            Ok(0) => Err(io::Error::from(ErrorKind::UnexpectedEof).into()),
            Ok(len) => {
                self.pending.extend_from_slice(&chunk[..len]);
                Ok(())
            }
            Err(e) if e.kind() == ErrorKind::TimedOut => Err(VocoderError::Timeout(timeout)),
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(()),
            Err(e) => Err(e.into()),
        }
    }
}

/// ThumbDV serial vocoder.
pub(crate) struct ThumbDv {
    transport: SerialDvTransport<Box<dyn serialport::SerialPort>>,
    /// Last-set encoder input gain; the chip's GAIN packet carries
    /// both directions, so each side's `set_gain` resends both.
    in_db: dsp::dB,
    /// Last-set decoder output gain.
    out_db: dsp::dB,
}

impl ThumbDv {
    /// Open the serial device and initialize for DMR (AMBE+2).
    ///
    /// Checks that the FTDI latency_timer is set to 1 (low latency).
    /// Since kernel 4.4.52 the default is 16ms, which is too slow for
    /// the ThumbDV packet flow.  Fix with:
    ///   echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
    /// Reference: https://github.com/f4exb/serialDV
    pub(crate) fn open(path: &str, baud: Option<u32>) -> Result<Self, VocoderError> {
        check_latency_timer(path)?;
        let mut dv = Self {
            transport: SerialDvTransport::open(path, baud)?,
            in_db: dsp::dB::UNITY,
            out_db: dsp::dB::UNITY,
        };

        dv.init()?;
        Ok(dv)
    }

    fn init(&mut self) -> Result<(), VocoderError> {
        let response = self.transport.send_recv(&build_reset())?;
        if !is_ready(&response) {
            return Err(VocoderError::Init(format!(
                "expected READY after reset, got {response:?}"
            )));
        }
        info!("ThumbDV reset OK");

        let response = self.transport.send_recv(&build_prodid())?;
        if let Packet::Control { data, .. } = &response {
            let id = String::from_utf8_lossy(data);
            info!("ThumbDV product: {id}");
        }

        let response = self.transport.send_recv(&build_ratep_dmr())?;
        if !is_ratep_ack(&response) {
            return Err(VocoderError::Init(format!(
                "expected RATEP ack, got {response:?}"
            )));
        }
        info!("ThumbDV configured for DMR");

        Ok(())
    }

    fn send_gain(&mut self) -> Result<(), VocoderError> {
        let in_byte = self.in_db.to_chip_byte();
        let out_byte = self.out_db.to_chip_byte();
        let response = self.transport.send_recv(&build_gain(in_byte, out_byte))?;
        if !is_gain_ack(&response) {
            return Err(VocoderError::Init(format!(
                "expected GAIN ack, got {response:?}"
            )));
        }
        info!("ThumbDV gain set: in={} dB, out={} dB", in_byte, out_byte);
        Ok(())
    }
}

// [TODO] @charlieh0tel: send chip RESET if field testing shows
// audible inter-stream artifacts; replay RATEP+gain after.  Until
// then the traits' default no-op reset is correct.

impl Encoder for ThumbDv {
    fn encode(&mut self, pcm: &PcmFrame) -> Result<AmbeFrame, VocoderError> {
        match self.transport.send_recv(&build_audio(pcm))? {
            Packet::Ambe(frame) => Ok(frame),
            other => Err(VocoderError::Encode(format!(
                "expected AMBE response, got {other:?}"
            ))),
        }
    }

    fn set_gain(&mut self, in_db: dsp::dB) -> Result<(), VocoderError> {
        self.in_db = in_db;
        self.send_gain()
    }
}

impl Decoder for ThumbDv {
    fn decode(&mut self, ambe: Option<&AmbeFrame>) -> Result<PcmFrame, VocoderError> {
        // None -> CMODE LOST_FRAME packet so the chip ignores the
        // (placeholder) channel data and emits a predictor frame-
        // repeat (AMBE-3000R Users Manual sec. 6.9, bit 2 = LOST_FRAME).
        let pkt = match ambe {
            Some(ambe) => build_ambe(ambe),
            None => build_ambe_lost_frame(),
        };
        match self.transport.send_recv(&pkt)? {
            Packet::Audio(samples) => Ok(*samples),
            other => Err(VocoderError::Decode(format!(
                "expected audio response, got {other:?}"
            ))),
        }
    }

    fn set_gain(&mut self, out_db: dsp::dB) -> Result<(), VocoderError> {
        self.out_db = out_db;
        self.send_gain()
    }
}

// ---------------------------------------------------------------- ChipClient

/// Direct serial client to a ThumbDV / DV3000 chip.  Caller has
/// exclusive access to the serial device.
pub(crate) struct ThumbDvClient {
    transport: SerialDvTransport<Box<dyn serialport::SerialPort>>,
}

impl ThumbDvClient {
    /// Open the serial device, reset the chip, and wait for the
    /// READY response.  No RATEP / GAIN is set; caller configures
    /// before encoding.
    pub(crate) fn open(path: &str, baud: Option<u32>) -> Result<Self, VocoderError> {
        let mut client = Self {
            transport: SerialDvTransport::open(path, baud)?,
        };
        client.reset()?;
        Ok(client)
    }
}

impl ChipClient for ThumbDvClient {
    fn reset(&mut self) -> Result<(), VocoderError> {
        let r = self.transport.send_recv(&build_reset())?;
        if !is_ready(&r) {
            return Err(VocoderError::Protocol(format!(
                "expected READY after reset, got {r:?}"
            )));
        }
        Ok(())
    }

    fn set_ratep(&mut self, rcws: &[u8; 12]) -> Result<(), VocoderError> {
        let r = self.transport.send_recv(&build_ratep_custom(rcws))?;
        if !is_ratep_ack(&r) {
            return Err(VocoderError::Protocol(format!(
                "expected RATEP ack, got {r:?}"
            )));
        }
        Ok(())
    }

    fn set_gain(&mut self, in_db: i8, out_db: i8) -> Result<(), VocoderError> {
        let r = self.transport.send_recv(&build_gain(in_db, out_db))?;
        if !is_gain_ack(&r) {
            return Err(VocoderError::Protocol(format!(
                "expected GAIN ack, got {r:?}"
            )));
        }
        Ok(())
    }

    fn encode_raw(&mut self, pcm: &PcmFrame) -> Result<(u8, Vec<u8>), VocoderError> {
        match self.transport.send_recv(&build_audio(pcm))? {
            Packet::Ambe(frame) => Ok((72, frame.to_vec())),
            Packet::AmbeBits { bits, data } => Ok((bits, data)),
            other => Err(VocoderError::Encode(format!(
                "expected AMBE response, got {other:?}"
            ))),
        }
    }

    fn decode_raw(&mut self, bits: u8, data: &[u8]) -> Result<PcmFrame, VocoderError> {
        match self.transport.send_recv(&build_ambe_for_bits(bits, data))? {
            Packet::Audio(samples) => Ok(*samples),
            other => Err(VocoderError::Decode(format!(
                "expected audio response, got {other:?}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use dmr_types::AMBE_FRAME_SIZE;
    use dmr_types::PCM_SAMPLES;
    use dv3000_wire::build_ready;

    use super::*;

    /// Most bytes one fake `read` returns, so packets arrive split
    /// across reads like they do from a real UART.
    const READ_CHUNK: usize = 7;

    const SILENT_PCM: PcmFrame = [0; PCM_SAMPLES];

    /// In-memory serial device: each write releases the next scripted
    /// reply into the input buffer.
    struct FakePort {
        /// Bytes "received" from the device, not yet read.
        input: VecDeque<u8>,
        /// Device output per request, in order; one entry is
        /// released into `input` per write.
        replies: VecDeque<Vec<u8>>,
        /// Last read timeout the transport set.
        read_timeout: Option<Duration>,
    }

    impl FakePort {
        fn new(stale: &[u8], replies: Vec<Vec<u8>>) -> Self {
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

    fn frame(fill: u8) -> AmbeFrame {
        [fill; AMBE_FRAME_SIZE]
    }

    fn encode(transport: &mut SerialDvTransport<FakePort>) -> Result<AmbeFrame, VocoderError> {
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
        let mut transport = SerialDvTransport::new(FakePort::new(&[], vec![reply]));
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
            SerialDvTransport::new(FakePort::new(&build_ambe(&frame(4)), vec![reply]));
        assert_eq!(encode(&mut transport).unwrap(), frame(5));
    }

    #[test]
    fn late_reply_does_not_skew_next_request() {
        let mut transport = SerialDvTransport::new(FakePort::new(
            &[],
            vec![vec![], build_ambe(&frame(2)), build_ambe(&frame(3))],
        ));
        assert!(matches!(
            encode(&mut transport),
            Err(VocoderError::Timeout(VOICE_TIMEOUT))
        ));
        // Reply to the timed-out request arrives before the next one.
        transport.port.input.extend(build_ambe(&frame(1)));
        assert_eq!(encode(&mut transport).unwrap(), frame(2));
        assert_eq!(encode(&mut transport).unwrap(), frame(3));
    }

    #[test]
    fn timeouts_follow_request_kind() {
        let mut transport = SerialDvTransport::new(FakePort::new(&[], vec![]));
        assert!(matches!(
            encode(&mut transport),
            Err(VocoderError::Timeout(VOICE_TIMEOUT))
        ));
        assert!(transport.port.read_timeout.unwrap() <= VOICE_TIMEOUT);
        assert!(matches!(
            transport.send_recv(&build_reset()),
            Err(VocoderError::Timeout(CONTROL_TIMEOUT))
        ));
        assert!(transport.port.read_timeout.unwrap() > VOICE_TIMEOUT);
    }

    #[test]
    fn reset_gets_ready() {
        let mut transport = SerialDvTransport::new(FakePort::new(&[], vec![build_ready()]));
        assert!(is_ready(&transport.send_recv(&build_reset()).unwrap()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn latency_timer_path_resolves_symlinks() {
        let dir = std::env::temp_dir().join(format!("thumbdv-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let device = dir.join("ttyUSB7");
        std::fs::write(&device, b"").unwrap();
        let link = dir.join("usb-NWDR_ThumbDV-if00-port0");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&device, &link).unwrap();
        let sysfs = latency_timer_path(link.to_str().unwrap()).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            sysfs,
            Path::new("/sys/bus/usb-serial/devices/ttyUSB7/latency_timer")
        );
    }
}
