//! UDP transport for DV3000 packets.  Shared by `AmbeServer` (the
//! `Encoder` + `Decoder` impl) and `AmbeServerClient` (the lower-level
//! `ChipClient` impl) so both consumers share one bind / send /
//! recv / parse path.
//!
//! AMBEserver is the only DV3000 transport that uses UDP; serial
//! ThumbDV runs through a different code path entirely (see
//! `crate::thumbdv`).
//!
//! The protocol has no sequence numbers, so a reply that arrives
//! after its request timed out would otherwise be taken as the reply
//! to the next request, skewing every later frame by one.  Each
//! request therefore first drains datagrams already queued, and
//! replies of the wrong kind for the request (`is_reply_to`) are
//! discarded until the deadline.

use std::io::ErrorKind;
use std::net::SocketAddr;
use std::net::UdpSocket;
use std::time::Duration;
use std::time::Instant;

use dv3000_wire::MAX_PACKET;
use dv3000_wire::Packet;
use dv3000_wire::is_control;
use dv3000_wire::is_reply_to;
use dv3000_wire::parse;
use tracing::debug;
use tracing::warn;

use crate::VocoderError;

/// Reply deadline for control requests (RESET, RATEP, GAIN).  Init /
/// reconfigure only, so generous: a chip reset behind the server can
/// be slow, and failing startup on it gains nothing.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(2);

/// Reply deadline for per-frame voice requests (encode / decode).
/// The server's serial hop costs up to ~40 ms (a 329-byte audio
/// packet at 230400 baud plus chip processing), and the 3 frames of
/// a 60 ms burst go out sequentially, so a link that keeps up at all
/// has round trips far below this; the bound only has to catch a
/// lost or stalled reply.  The codec runs on its own thread, so a
/// longer bound costs only on failure; 500 ms covers WAN jitter
/// spikes and soft backends on slow hardware while still capping a
/// stall well under a second.
const VOICE_TIMEOUT: Duration = Duration::from_millis(500);

pub(crate) struct UdpDvTransport {
    socket: UdpSocket,
    buf: Vec<u8>,
}

impl UdpDvTransport {
    pub(crate) fn connect(addr: SocketAddr) -> Result<Self, VocoderError> {
        let bind_addr = match addr {
            SocketAddr::V4(_) => "0.0.0.0:0",
            SocketAddr::V6(_) => "[::]:0",
        };
        let socket = UdpSocket::bind(bind_addr)?;
        socket.connect(addr)?;
        Ok(Self {
            socket,
            buf: vec![0u8; MAX_PACKET],
        })
    }

    /// Send `request` and return the first reply that matches it, or
    /// `VocoderError::Timeout` if none arrives within the request's
    /// deadline (`CONTROL_TIMEOUT` / `VOICE_TIMEOUT`).
    pub(crate) fn send_recv(&mut self, request: &[u8]) -> Result<Packet, VocoderError> {
        self.drain()?;
        self.socket.send(request)?;
        let timeout = if is_control(request) {
            CONTROL_TIMEOUT
        } else {
            VOICE_TIMEOUT
        };
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(VocoderError::Timeout(timeout));
            }
            self.socket.set_read_timeout(Some(remaining))?;
            let len = match self.socket.recv(&mut self.buf) {
                Ok(len) => len,
                // Unix reports a read timeout as WouldBlock, Windows
                // as TimedOut.
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Err(VocoderError::Timeout(timeout));
                }
                Err(e) => return Err(e.into()),
            };
            match parse(&self.buf[..len]) {
                Ok((packet, _)) if is_reply_to(request, &packet) => return Ok(packet),
                Ok((packet, _)) => warn!("AMBEserver: discarding unexpected reply {packet:?}"),
                Err(e) => warn!("AMBEserver: discarding unparseable datagram: {e}"),
            }
        }
    }

    /// Discard datagrams already queued (e.g. a late reply to a
    /// timed-out request) so they can't pair with the next request.
    fn drain(&mut self) -> Result<(), VocoderError> {
        self.socket.set_nonblocking(true)?;
        let result = loop {
            match self.socket.recv(&mut self.buf) {
                Ok(len) => debug!("AMBEserver: discarding stale {len}-byte datagram"),
                Err(e) if e.kind() == ErrorKind::WouldBlock => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        self.socket.set_nonblocking(false)?;
        Ok(result?)
    }
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;
    use std::thread;
    use std::thread::JoinHandle;

    use dmr_types::AMBE_FRAME_SIZE;
    use dmr_types::AmbeFrame;
    use dmr_types::PCM_SAMPLES;
    use dv3000_wire::build_ambe;
    use dv3000_wire::build_audio;

    use super::*;

    /// Extra wall-clock allowance for timing assertions on a loaded
    /// test machine.
    const SLACK: Duration = Duration::from_millis(250);

    const SILENT_PCM: [i16; PCM_SAMPLES] = [0; PCM_SAMPLES];

    fn frame(fill: u8) -> AmbeFrame {
        [fill; AMBE_FRAME_SIZE]
    }

    /// One scripted server reaction to a request: wait `delay`, then
    /// send each datagram in `replies`.
    struct Step {
        delay: Duration,
        replies: Vec<Vec<u8>>,
    }

    /// Spawn a fake AMBEserver that answers one request per `Step`
    /// and return a transport connected to it.
    fn fake_server(steps: Vec<Step>) -> (UdpDvTransport, JoinHandle<()>) {
        let server = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = server.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let mut buf = [0u8; MAX_PACKET];
            for step in steps {
                let (_, peer) = server.recv_from(&mut buf).unwrap();
                thread::sleep(step.delay);
                for reply in step.replies {
                    server.send_to(&reply, peer).unwrap();
                }
            }
        });
        (UdpDvTransport::connect(addr).unwrap(), handle)
    }

    fn expect_ambe(packet: Packet) -> AmbeFrame {
        match packet {
            Packet::Ambe(frame) => frame,
            other => panic!("expected AMBE, got {other:?}"),
        }
    }

    #[test]
    fn wrong_kind_and_garbage_replies_are_skipped() {
        let (mut transport, server) = fake_server(vec![Step {
            delay: Duration::ZERO,
            replies: vec![
                build_audio(&SILENT_PCM),
                vec![0xde, 0xad],
                build_ambe(&frame(7)),
            ],
        }]);
        let reply = transport.send_recv(&build_audio(&SILENT_PCM)).unwrap();
        assert_eq!(expect_ambe(reply), frame(7));
        server.join().unwrap();
    }

    #[test]
    fn late_reply_does_not_skew_next_request() {
        let late = VOICE_TIMEOUT + SLACK;
        let (mut transport, server) = fake_server(vec![
            Step {
                delay: late,
                replies: vec![build_ambe(&frame(1))],
            },
            Step {
                delay: Duration::ZERO,
                replies: vec![build_ambe(&frame(2))],
            },
        ]);
        let request = build_audio(&SILENT_PCM);
        assert!(matches!(
            transport.send_recv(&request),
            Err(VocoderError::Timeout(VOICE_TIMEOUT))
        ));
        // Let the late reply land in the socket queue before the next
        // request, the case that used to pair it with that request.
        thread::sleep(late);
        let reply = transport.send_recv(&request).unwrap();
        assert_eq!(expect_ambe(reply), frame(2));
        server.join().unwrap();
    }

    #[test]
    fn voice_timeout_is_prompt() {
        let (mut transport, server) = fake_server(vec![Step {
            delay: Duration::ZERO,
            replies: vec![],
        }]);
        let start = Instant::now();
        let result = transport.send_recv(&build_audio(&SILENT_PCM));
        let elapsed = start.elapsed();
        assert!(matches!(result, Err(VocoderError::Timeout(VOICE_TIMEOUT))));
        assert!(elapsed >= VOICE_TIMEOUT, "{elapsed:?}");
        assert!(elapsed < VOICE_TIMEOUT + SLACK, "{elapsed:?}");
        server.join().unwrap();
    }
}
