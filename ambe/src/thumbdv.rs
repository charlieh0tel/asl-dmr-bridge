//! ThumbDV serial backend.
//!
//! Communicates directly with a DVSI AMBE-3000 device (ThumbDV, DV3000,
//! etc.) over USB-serial using the DV3000 packet protocol.

use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use tracing::info;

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
use dv3000_wire::is_gain_ack;
use dv3000_wire::is_ratep_ack;
use dv3000_wire::is_ready;
use dv3000_wire::parse;

const DEFAULT_BAUD: u32 = 460_800;
const SERIAL_TIMEOUT: Duration = Duration::from_secs(2);
const REQUIRED_LATENCY_MS: u32 = 1;

/// Check that the FTDI latency_timer is configured for low latency.
/// Since kernel 4.4.52 the default is 16ms, too slow for ThumbDV.
/// We only detect and reject; setting it requires elevated privileges.
#[cfg(target_os = "linux")]
fn check_latency_timer(path: &str) -> Result<(), VocoderError> {
    let dev_name = Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let sysfs = format!("/sys/bus/usb-serial/devices/{dev_name}/latency_timer");
    let content = match std::fs::read_to_string(&sysfs) {
        Ok(s) => s,
        Err(_) => return Ok(()), // not an FTDI device or sysfs not available
    };
    let latency: u32 = content.trim().parse().map_err(|e| {
        // Refuse to silently pass: an unparseable latency_timer means
        // the sysfs file is wrong, not that the device is fast.
        VocoderError::Init(format!(
            "{path}: cannot parse {sysfs} contents {:?}: {e}",
            content.trim(),
        ))
    })?;
    if latency > REQUIRED_LATENCY_MS {
        return Err(VocoderError::Init(format!(
            "{path}: FTDI latency_timer is {latency}ms (need {REQUIRED_LATENCY_MS}ms). \
             Fix with: echo {REQUIRED_LATENCY_MS} | sudo tee {sysfs}"
        )));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn check_latency_timer(_path: &str) -> Result<(), VocoderError> {
    Ok(())
}

/// ThumbDV serial vocoder.
pub(crate) struct ThumbDv {
    port: Box<dyn serialport::SerialPort>,
    buf: Vec<u8>,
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
        let baud = baud.unwrap_or(DEFAULT_BAUD);
        let port = serialport::new(path, baud)
            .timeout(SERIAL_TIMEOUT)
            .open()
            .map_err(|e| VocoderError::Init(format!("opening {path} at {baud} baud: {e}")))?;

        let mut dv = Self {
            port,
            buf: vec![0u8; MAX_PACKET],
            in_db: dsp::dB::UNITY,
            out_db: dsp::dB::UNITY,
        };

        dv.init()?;
        Ok(dv)
    }

    fn init(&mut self) -> Result<(), VocoderError> {
        self.send_raw(&build_reset())?;
        let response = self.recv()?;
        if !is_ready(&response) {
            return Err(VocoderError::Init(format!(
                "expected READY after reset, got {response:?}"
            )));
        }
        info!("ThumbDV reset OK");

        self.send_raw(&build_prodid())?;
        let response = self.recv()?;
        if let Packet::Control { data, .. } = &response {
            let id = String::from_utf8_lossy(data);
            info!("ThumbDV product: {id}");
        }

        self.send_raw(&build_ratep_dmr())?;
        let response = self.recv()?;
        if !is_ratep_ack(&response) {
            return Err(VocoderError::Init(format!(
                "expected RATEP ack, got {response:?}"
            )));
        }
        info!("ThumbDV configured for DMR");

        Ok(())
    }

    fn send_raw(&mut self, data: &[u8]) -> Result<(), VocoderError> {
        self.port.write_all(data)?;
        self.port.flush()?;
        Ok(())
    }

    fn recv(&mut self) -> Result<Packet, VocoderError> {
        let mut header = [0u8; HEADER_SIZE];
        self.port.read_exact(&mut header)?;
        if header[0] != START_BYTE {
            return Err(VocoderError::Protocol(format!(
                "bad start byte: 0x{:02x}",
                header[0]
            )));
        }

        let payload_len = u16::from_be_bytes([header[1], header[2]]) as usize;
        if payload_len + HEADER_SIZE > self.buf.len() {
            return Err(VocoderError::Protocol(format!(
                "payload too large: {payload_len}"
            )));
        }

        self.buf[..4].copy_from_slice(&header);
        self.port.read_exact(&mut self.buf[4..4 + payload_len])?;

        let (packet, _) = parse(&self.buf[..4 + payload_len])?;
        Ok(packet)
    }

    fn send_gain(&mut self) -> Result<(), VocoderError> {
        let in_byte = self.in_db.to_chip_byte();
        let out_byte = self.out_db.to_chip_byte();
        self.send_raw(&build_gain(in_byte, out_byte))?;
        let response = self.recv()?;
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
        self.send_raw(&build_audio(pcm))?;
        match self.recv()? {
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
        self.send_raw(&pkt)?;
        match self.recv()? {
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
    port: Box<dyn serialport::SerialPort>,
    buf: Vec<u8>,
}

impl ThumbDvClient {
    /// Open the serial device, reset the chip, and wait for the
    /// READY response.  No RATEP / GAIN is set; caller configures
    /// before encoding.
    pub(crate) fn open(path: &str, baud: Option<u32>) -> Result<Self, VocoderError> {
        let baud = baud.unwrap_or(DEFAULT_BAUD);
        let port = serialport::new(path, baud)
            .timeout(SERIAL_TIMEOUT)
            .open()
            .map_err(|e| VocoderError::Init(format!("opening {path} at {baud} baud: {e}")))?;
        port.clear(serialport::ClearBuffer::All)
            .map_err(|e| VocoderError::Init(format!("clear serial buffers: {e}")))?;
        let mut client = Self {
            port,
            buf: vec![0u8; MAX_PACKET],
        };
        client.client_send_raw(&build_reset())?;
        let r = client.client_recv()?;
        if !is_ready(&r) {
            return Err(VocoderError::Init(format!(
                "expected READY after reset, got {r:?}"
            )));
        }
        Ok(client)
    }

    fn client_send_raw(&mut self, packet: &[u8]) -> Result<(), VocoderError> {
        self.port.write_all(packet)?;
        self.port.flush()?;
        Ok(())
    }

    fn client_recv(&mut self) -> Result<Packet, VocoderError> {
        let mut header = [0u8; HEADER_SIZE];
        self.port.read_exact(&mut header)?;
        if header[0] != START_BYTE {
            return Err(VocoderError::Protocol(format!(
                "bad start byte: 0x{:02x}",
                header[0]
            )));
        }
        let payload_len = u16::from_be_bytes([header[1], header[2]]) as usize;
        if payload_len + HEADER_SIZE > self.buf.len() {
            return Err(VocoderError::Protocol(format!(
                "payload too large: {payload_len}"
            )));
        }
        self.buf[..HEADER_SIZE].copy_from_slice(&header);
        self.port
            .read_exact(&mut self.buf[HEADER_SIZE..HEADER_SIZE + payload_len])?;
        let (packet, _) = parse(&self.buf[..HEADER_SIZE + payload_len])?;
        Ok(packet)
    }

    fn client_send_recv(&mut self, packet: &[u8]) -> Result<Packet, VocoderError> {
        self.client_send_raw(packet)?;
        self.client_recv()
    }
}

impl ChipClient for ThumbDvClient {
    fn reset(&mut self) -> Result<(), VocoderError> {
        let r = self.client_send_recv(&build_reset())?;
        if !is_ready(&r) {
            return Err(VocoderError::Protocol(format!(
                "expected READY after reset, got {r:?}"
            )));
        }
        Ok(())
    }

    fn set_ratep(&mut self, rcws: &[u8; 12]) -> Result<(), VocoderError> {
        let r = self.client_send_recv(&build_ratep_custom(rcws))?;
        if !is_ratep_ack(&r) {
            return Err(VocoderError::Protocol(format!(
                "expected RATEP ack, got {r:?}"
            )));
        }
        Ok(())
    }

    fn set_gain(&mut self, in_db: i8, out_db: i8) -> Result<(), VocoderError> {
        let r = self.client_send_recv(&build_gain(in_db, out_db))?;
        if !is_gain_ack(&r) {
            return Err(VocoderError::Protocol(format!(
                "expected GAIN ack, got {r:?}"
            )));
        }
        Ok(())
    }

    fn encode_raw(&mut self, pcm: &PcmFrame) -> Result<(u8, Vec<u8>), VocoderError> {
        match self.client_send_recv(&build_audio(pcm))? {
            Packet::Ambe(frame) => Ok((72, frame.to_vec())),
            Packet::AmbeBits { bits, data } => Ok((bits, data)),
            other => Err(VocoderError::Encode(format!(
                "expected AMBE response, got {other:?}"
            ))),
        }
    }

    fn decode_raw(&mut self, bits: u8, data: &[u8]) -> Result<PcmFrame, VocoderError> {
        match self.client_send_recv(&build_ambe_for_bits(bits, data))? {
            Packet::Audio(samples) => Ok(*samples),
            other => Err(VocoderError::Decode(format!(
                "expected audio response, got {other:?}"
            ))),
        }
    }
}
