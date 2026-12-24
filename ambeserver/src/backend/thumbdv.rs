//! Serial relay to a real DVSI AMBE-3000R chip.  Requests are
//! forwarded byte for byte and the chip's reply returned byte for
//! byte; the chip is the source of truth for protocol semantics.
//! Replies are framed and matched to the request by the shared
//! [`SerialTransport`], so line garbage or a late reply to an earlier
//! request is skipped instead of desyncing the relay.  A request
//! with no reply by the transport's deadline is logged and not
//! answered; the UDP client times out as it would on packet loss.

use anyhow::Result;
use dv3000_wire::serial::SerialIo;
use dv3000_wire::serial::SerialTransport;

use super::Backend;

pub(crate) struct ThumbDvBackend<P> {
    transport: SerialTransport<P>,
}

impl ThumbDvBackend<Box<dyn serialport::SerialPort>> {
    pub(crate) fn open(path: &str, baud: u32) -> Result<Self> {
        let port = serialport::new(path, baud)
            .open()
            .map_err(|e| anyhow::anyhow!("open {path} at {baud} baud: {e}"))?;
        port.clear(serialport::ClearBuffer::All)?;
        Ok(Self {
            transport: SerialTransport::new(port),
        })
    }
}

impl<P: SerialIo> Backend for ThumbDvBackend<P> {
    fn handle(&mut self, request: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(Some(self.transport.send_recv_raw(request)?))
    }
}

#[cfg(test)]
mod tests {
    use dmr_types::AMBE_FRAME_SIZE;
    use dmr_types::PCM_SAMPLES;
    use dv3000_wire::START_BYTE;
    use dv3000_wire::build_ambe;
    use dv3000_wire::build_audio;
    use dv3000_wire::build_ready;
    use dv3000_wire::serial::TransportError;
    use dv3000_wire::serial::VOICE_TIMEOUT;
    use dv3000_wire::serial::fake::FakePort;

    use super::*;

    fn backend(stale: &[u8], replies: Vec<Vec<u8>>) -> ThumbDvBackend<FakePort> {
        ThumbDvBackend {
            transport: SerialTransport::new(FakePort::new(stale, replies)),
        }
    }

    #[test]
    fn relay_resyncs_past_garbage_and_stale_replies() {
        let request = build_audio(&[0; PCM_SAMPLES]);
        let reply = build_ambe(&[7; AMBE_FRAME_SIZE]);
        let noisy = [&[0x00, START_BYTE, 0xff, 0xff][..], &build_ready(), &reply].concat();
        let mut backend = backend(&build_ambe(&[1; AMBE_FRAME_SIZE]), vec![noisy]);
        assert_eq!(backend.handle(&request).unwrap(), Some(reply));
    }

    #[test]
    fn relay_timeout_is_an_error() {
        let mut backend = backend(&[], vec![]);
        let err = backend.handle(&build_audio(&[0; PCM_SAMPLES])).unwrap_err();
        assert!(matches!(
            err.downcast_ref::<TransportError>(),
            Some(TransportError::Timeout(VOICE_TIMEOUT))
        ));
    }
}
