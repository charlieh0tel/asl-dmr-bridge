//! ThumbDV serial backend.
//!
//! Communicates directly with a DVSI AMBE-3000 device (ThumbDV, DV3000,
//! etc.) over USB-serial using the DV3000 packet protocol.

#[cfg(target_os = "linux")]
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;

use tracing::info;
use tracing::warn;

use crate::Decoder;
use crate::Encoder;
use crate::VocoderError;
use crate::chip::ChipClient;
use crate::chip::build_ambe_for_bits;
use dmr_types::AmbeFrame;
use dmr_types::PcmFrame;
use dv3000_wire::Packet;
use dv3000_wire::build_ambe;
use dv3000_wire::build_ambe_lost_frame;
use dv3000_wire::build_audio;
use dv3000_wire::build_gain;
use dv3000_wire::build_prodid;
use dv3000_wire::build_ratep_custom;
use dv3000_wire::build_ratep_dmr;
use dv3000_wire::build_reset;
use dv3000_wire::is_gain_ack;
use dv3000_wire::is_ratep_ack;
use dv3000_wire::is_ready;
use dv3000_wire::serial::CONTROL_TIMEOUT;
use dv3000_wire::serial::SerialTransport;

const DEFAULT_BAUD: u32 = 460_800;
const REQUIRED_LATENCY_MS: u32 = 1;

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

/// DV3000 transport over a real serial port; resyncs on garbage and
/// discards stale replies (see [`dv3000_wire::serial`]).
type Transport = SerialTransport<Box<dyn serialport::SerialPort>>;

fn open_transport(path: &str, baud: Option<u32>) -> Result<Transport, VocoderError> {
    let baud = baud.unwrap_or(DEFAULT_BAUD);
    let port = serialport::new(path, baud)
        .timeout(CONTROL_TIMEOUT)
        .open()
        .map_err(|e| VocoderError::Init(format!("opening {path} at {baud} baud: {e}")))?;
    Ok(SerialTransport::new(port))
}

/// ThumbDV serial vocoder.
pub(crate) struct ThumbDv {
    transport: Transport,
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
            transport: open_transport(path, baud)?,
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
    transport: Transport,
}

impl ThumbDvClient {
    /// Open the serial device, reset the chip, and wait for the
    /// READY response.  No RATEP / GAIN is set; caller configures
    /// before encoding.
    pub(crate) fn open(path: &str, baud: Option<u32>) -> Result<Self, VocoderError> {
        let mut client = Self {
            transport: open_transport(path, baud)?,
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
    use super::*;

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
