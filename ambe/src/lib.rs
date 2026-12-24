pub(crate) mod ambeserver;
pub mod chip;
pub mod cli;
#[cfg(feature = "dynarmic")]
pub(crate) mod dynarmic;
#[cfg(feature = "neural")]
pub(crate) mod gru;
#[cfg(feature = "neural")]
pub(crate) mod neural;
#[cfg(feature = "thumbdv")]
pub(crate) mod thumbdv;
pub(crate) mod udp_dv;
pub mod voice_channel;

// `test_harness` + `test_vectors` exist only to feed the goldens'
// integration tests + `gen_golden`; gated behind a dedicated
// `testing` feature so the crate's public API stays minimal.
#[cfg(any(feature = "testing", test))]
pub mod test_harness;
#[cfg(any(feature = "testing", test))]
pub mod test_vectors;

use dmr_types::AmbeFrame;
use dmr_types::PcmFrame;
use dv3000_wire::serial::TransportError;

/// Channel-coded AMBE+2 silence frame (`b0=124`, others 0): a valid
/// silent frame for warm-up / hang padding.  (b0 120-123 are erasure
/// codes, 124-125 silence, 126-127 tone.)
pub static SILENCE_FRAME: std::sync::LazyLock<AmbeFrame> = std::sync::LazyLock::new(|| {
    // 124 = 0b1111100, MSB-first into b0 positions [0,1,2,3,37,38,39].
    let mut ambe_d = [0u8; 49];
    for &p in &[0usize, 1, 2, 3, 37] {
        ambe_d[p] = 1;
    }
    voice_channel::encode_from_ambe_d(&ambe_d)
});

#[derive(Debug, thiserror::Error)]
pub enum VocoderError {
    #[error("encode failed: {0}")]
    Encode(String),
    #[error("decode failed: {0}")]
    Decode(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("DV3000 parse error: {0}")]
    Parse(#[from] dv3000_wire::ParseError),
    #[error("device init failed: {0}")]
    Init(String),
    /// No matching reply arrived from the device within the
    /// transport's deadline.
    #[error("no reply from device within {0:?}")]
    Timeout(std::time::Duration),
    /// The caller's shutdown token fired; the operation was skipped
    /// or its result discarded.
    #[error("cancelled")]
    Cancelled,
}

impl From<TransportError> for VocoderError {
    fn from(e: TransportError) -> Self {
        match e {
            TransportError::Io(e) => Self::Io(e),
            TransportError::Timeout(timeout) => Self::Timeout(timeout),
        }
    }
}

/// PCM -> AMBE+2 half of a codec.
pub trait Encoder: Send {
    fn encode(&mut self, pcm: &PcmFrame) -> Result<AmbeFrame, VocoderError>;

    /// End of stream: return the AMBE frames still held in encoder
    /// lookahead, in order.  Backends that emit one frame per
    /// `encode` with no internal delay return nothing (the default).
    /// Call before `reset`; `reset` discards what `flush` would
    /// have returned.
    fn flush(&mut self) -> Result<Vec<AmbeFrame>, VocoderError> {
        Ok(Vec::new())
    }

    /// Reset transient per-stream state (lookahead buffers, priors)
    /// so a new stream does not inherit prior history.  Construction-
    /// time calibration (chip RATEP / gain, model weights) is
    /// preserved.
    ///
    /// Called at every PTT-up boundary, so impls must be non-blocking
    /// (no I/O, no chip round-trips).  Output is only required to be
    /// logically reset, not bit-equal to a freshly-constructed
    /// instance.  A no-op is valid when the backend exposes no
    /// per-stream state.
    fn reset(&mut self) {}

    /// Pre-warm CPU caches (and any JIT) so the first real frame does
    /// not pay the cold-start penalty.  Called once at startup and on
    /// RX call start.
    fn warm_cache(&mut self) {}

    /// Set static input gain.  Last call wins; `dB::UNITY` is a no-op.
    fn set_gain(&mut self, in_db: dsp::dB) -> Result<(), VocoderError>;
}

/// AMBE+2 -> PCM half of a codec.
pub trait Decoder: Send {
    /// Decode one AMBE frame to PCM.  `Some(&ambe)` is a real
    /// received frame; `None` is a known-missing slot in the stream
    /// (packet drop / erasure).  The chip backends send a
    /// `LOST_FRAME` packet so the chip does a predictor frame
    /// repeat; dynarmic feeds `SILENCE_FRAME` and the emulated
    /// firmware repeats about 3 frames, then mutes.  The
    /// neural decoders conceal a `None`, a FEC-uncorrectable frame,
    /// or an erasure code the same way: repeat the last good frame
    /// at falling gain for up to 3 frames, then mute; gain changes
    /// and silence / tone frames ramp over 5 ms instead of
    /// switching hard.  Per-stream decoder state advances either way
    /// so the next real frame isn't decoded against stale history.
    ///
    /// Backends with lookahead return silence for the first frames
    /// of a stream and thereafter lag the input; `flush` drains the
    /// lag at end of stream.
    fn decode(&mut self, ambe: Option<&AmbeFrame>) -> Result<PcmFrame, VocoderError>;

    /// End of stream: return the PCM for frames still held in
    /// decoder lookahead, in order.  Default: nothing.  Call before
    /// `reset`; `reset` discards what `flush` would have returned.
    fn flush(&mut self) -> Result<Vec<PcmFrame>, VocoderError> {
        Ok(Vec::new())
    }

    /// Reset transient per-stream state (predictor / smoother
    /// history, lookahead).  Same contract as `Encoder::reset`.
    fn reset(&mut self) {}

    /// Same contract as `Encoder::warm_cache`.
    fn warm_cache(&mut self) {}

    /// Set static output gain.  Last call wins; `dB::UNITY` is a no-op.
    fn set_gain(&mut self, out_db: dsp::dB) -> Result<(), VocoderError>;

    /// Per-frame cost breakdown, for backends that measure it.
    fn timing(&self) -> Option<DecoderTimingUs> {
        None
    }
}

/// Per-frame timing breakdown for the neural decoders.
#[derive(Debug, Clone, Copy)]
pub struct DecoderTimingUs {
    /// Number of frames timed.
    pub frames: u64,
    /// Average frame model cost per frame (us).
    pub frame_model_us: u64,
    /// Average combined step cost per frame (us).
    pub step_model_us: u64,
    /// Samples produced per step call (1, 16, ...).
    pub step_stride: usize,
}

/// One encoder plus one decoder: what the bridge, ambeserver and the
/// tools hold.
///
/// Callers own this concrete struct (not a `dyn` trait object) and
/// reach each half via `encoder()` / `decoder()`.  Every method takes
/// `&mut self`, so a single owner -- a task or a dedicated thread --
/// drives both directions without locking.  Backends that only do one
/// direction implement only that trait; backends whose single device
/// or session serves both implement both and are held as one object
/// (`Codec::joint`).
pub struct Codec(Halves);

/// Storage behind `Codec`.
enum Halves {
    /// One backend serves both directions (chip, AMBEserver session,
    /// emulated firmware): its device / connection can't be split.
    Joint(Box<dyn Duplex>),
    /// Independent backends per direction.
    Split {
        encoder: Box<dyn Encoder>,
        decoder: Box<dyn Decoder>,
    },
}

/// `Encoder + Decoder` as one object type, so `Halves::Joint` can
/// upcast to either half.
trait Duplex: Encoder + Decoder {}

impl<T: Encoder + Decoder> Duplex for T {}

impl Codec {
    /// One backend for both directions.
    pub fn joint(backend: impl Encoder + Decoder + 'static) -> Self {
        Self(Halves::Joint(Box::new(backend)))
    }

    /// Separate backends per direction.
    #[must_use]
    pub fn split(encoder: Box<dyn Encoder>, decoder: Box<dyn Decoder>) -> Self {
        Self(Halves::Split { encoder, decoder })
    }

    pub fn encoder(&mut self) -> &mut dyn Encoder {
        match &mut self.0 {
            Halves::Joint(backend) => backend.as_mut(),
            Halves::Split { encoder, .. } => encoder.as_mut(),
        }
    }

    pub fn decoder(&mut self) -> &mut dyn Decoder {
        match &mut self.0 {
            Halves::Joint(backend) => backend.as_mut(),
            Halves::Split { decoder, .. } => decoder.as_mut(),
        }
    }

    /// Keep only the encode half (e.g. to pair it with a different
    /// decoder via `Codec::split`).
    #[must_use]
    pub fn into_encoder(self) -> Box<dyn Encoder> {
        match self.0 {
            Halves::Joint(backend) => backend,
            Halves::Split { encoder, .. } => encoder,
        }
    }

    /// Keep only the decode half.
    #[must_use]
    pub fn into_decoder(self) -> Box<dyn Decoder> {
        match self.0 {
            Halves::Joint(backend) => backend,
            Halves::Split { decoder, .. } => decoder,
        }
    }

    pub fn encode(&mut self, pcm: &PcmFrame) -> Result<AmbeFrame, VocoderError> {
        self.encoder().encode(pcm)
    }

    pub fn decode(&mut self, ambe: Option<&AmbeFrame>) -> Result<PcmFrame, VocoderError> {
        self.decoder().decode(ambe)
    }

    /// Reset both halves; see `Encoder::reset`.
    pub fn reset(&mut self) {
        self.encoder().reset();
        self.decoder().reset();
    }

    /// Warm both halves; see `Encoder::warm_cache`.
    pub fn warm_cache(&mut self) {
        self.encoder().warm_cache();
        self.decoder().warm_cache();
    }

    /// Set encoder input and decoder output gain.
    pub fn set_gain(&mut self, in_db: dsp::dB, out_db: dsp::dB) -> Result<(), VocoderError> {
        self.encoder().set_gain(in_db)?;
        self.decoder().set_gain(out_db)
    }
}

// Factory functions are the only way to construct a backend.  The
// concrete backend types stay `pub(crate)` so the crate's public
// surface is just the traits + `Codec` + factories + supporting
// types -- no re-exports of internal structs.

/// Construct an AMBEserver UDP-proxy backend connected to `addr`.
/// Use `Codec::set_gain` to apply non-default gain.
pub fn open_ambeserver(addr: std::net::SocketAddr) -> Result<Codec, VocoderError> {
    Ok(Codec::joint(ambeserver::AmbeServer::connect(addr)?))
}

/// Construct a ThumbDV (DVSI AMBE-3000R over FTDI serial) backend.
/// `baud` defaults to 460800 if `None`.  Use `Codec::set_gain` to
/// apply non-default gain.
#[cfg(feature = "thumbdv")]
pub fn open_thumbdv(port: &str, baud: Option<u32>) -> Result<Codec, VocoderError> {
    Ok(Codec::joint(thumbdv::ThumbDv::open(port, baud)?))
}

/// Construct a dynarmic (software, JIT-emulated MD380 firmware)
/// backend.
#[cfg(feature = "dynarmic")]
#[must_use]
pub fn open_dynarmic() -> Codec {
    Codec::joint(dynarmic::DynarmicVocoder::new())
}

/// Construct a neural encoder from an ONNX model file.
#[cfg(feature = "neural")]
pub fn open_neural_encoder(model_path: &std::path::Path) -> Result<Box<dyn Encoder>, VocoderError> {
    Ok(Box::new(neural::NeuralEncoder::open(model_path)?))
}

/// Neural encoder from an ONNX model file, dynarmic decoder.
#[cfg(all(feature = "neural", feature = "dynarmic"))]
pub fn open_neural(model_path: &std::path::Path) -> Result<Codec, VocoderError> {
    Ok(Codec::split(
        open_neural_encoder(model_path)?,
        open_dynarmic().into_decoder(),
    ))
}

/// Construct a neural decoder from split frame+step ONNX models.
/// `frame_model_path` produces the per-frame conditioning vector;
/// `step_model_path` runs 160x per frame for sample synthesis.
#[cfg(feature = "neural")]
pub fn open_neural_decoder(
    frame_model_path: &std::path::Path,
    step_model_path: &std::path::Path,
    sample_temperature: f32,
) -> Result<Box<dyn Decoder>, VocoderError> {
    Ok(Box::new(neural::NeuralDecoder::open(
        frame_model_path,
        step_model_path,
        sample_temperature,
    )?))
}

/// Construct a native-Rust GRU decoder.  The tract frame-conditioning
/// model (`frame_model_path`) is loaded from ONNX; all 160-sample-per-
/// frame GRU steps run in native Rust from binary weight files in
/// `weights_dir`.
#[cfg(feature = "neural")]
pub fn open_native_gru_decoder(
    frame_model_path: &std::path::Path,
    weights_dir: &std::path::Path,
    sample_temperature: f32,
) -> Result<Box<dyn Decoder>, VocoderError> {
    Ok(Box::new(gru::NativeGruDecoder::open(
        frame_model_path,
        weights_dir,
        sample_temperature,
    )?))
}

/// Like `open_neural_decoder`, but derives the two model paths from a
/// directory that contains `decoder_frame.onnx` and `decoder_step.onnx`.
#[cfg(feature = "neural")]
pub fn open_neural_decoder_from_dir(
    dir: &std::path::Path,
    sample_temperature: f32,
) -> Result<Box<dyn Decoder>, VocoderError> {
    open_neural_decoder(
        &dir.join("decoder_frame.onnx"),
        &dir.join("decoder_step.onnx"),
        sample_temperature,
    )
}

/// Like `open_native_gru_decoder`, but derives the frame model path from
/// `model_dir` (expecting `decoder_frame.onnx` there).
#[cfg(feature = "neural")]
pub fn open_native_gru_decoder_from_dirs(
    model_dir: &std::path::Path,
    weights_dir: &std::path::Path,
    sample_temperature: f32,
) -> Result<Box<dyn Decoder>, VocoderError> {
    open_native_gru_decoder(
        &model_dir.join("decoder_frame.onnx"),
        weights_dir,
        sample_temperature,
    )
}

/// One AMBE+2 frame as its 9 VQ field indices, `b0..b8` in
/// `FIELDS_DMR_3600X2450` order.  Shared by the neural encoder
/// (argmax per logit head) and decoders (model input).
#[cfg(feature = "neural")]
pub type VqRow = [u16; 9];

/// Extract the 9 VQ field indices from a channel-coded AMBE+2 frame.
/// Inverts the scatter/channel-encode step so any encoder's wire output
/// can be compared against neural logit heads.
#[cfg(feature = "neural")]
#[must_use]
pub fn ambe_to_vq(frame: &dmr_types::AmbeFrame) -> VqRow {
    neural::frame_to_vq(frame)
}

/// Diagnostic handle around the neural encoder that exposes the
/// raw VQ row instead of channel-coded bytes.  Used by parity
/// harnesses comparing tract output against a PT-canonical reference.
#[cfg(feature = "neural")]
pub struct NeuralVqEncoder(neural::NeuralEncoder);

#[cfg(feature = "neural")]
impl NeuralVqEncoder {
    pub fn open(model_path: &std::path::Path) -> Result<Self, VocoderError> {
        Ok(Self(neural::NeuralEncoder::open(model_path)?))
    }

    /// `Ok(None)` until the warm-up window fills; then `Ok(Some(vq))`
    /// per frame, where `vq[i]` is the argmax of the `i`-th logit head.
    pub fn encode_vq(&mut self, pcm: &PcmFrame) -> Result<Option<VqRow>, VocoderError> {
        self.0.encode_vq(pcm)
    }

    /// Snapshot of the current model-input slice (the oldest
    /// `pcm_input_samples` of the streaming buffer).  Empty until
    /// the warm-up window fills.  For parity-debugging.
    pub fn current_input_slice(&self) -> Vec<i16> {
        self.0.current_input_slice()
    }
}
