//! Backend selection: which vocoder backend(s) to open and with what
//! settings, independent of where the choice came from (bridge
//! config, `ambe::cli` flags).  `CodecSpec::open` /
//! `EncoderSpec::open` / `DecoderSpec::open` are the one place a
//! selection turns into a backend.
//!
//! Every variant exists in every build; a variant whose cargo feature
//! is off fails `check_compiled` / `open` with
//! `VocoderError::NotCompiled`, so a config or command line parses
//! the same everywhere and an unavailable backend gets one clear
//! error.

use std::fmt;
use std::net::IpAddr;
use std::net::SocketAddr;
use std::net::ToSocketAddrs;
use std::path::PathBuf;
use std::str::FromStr;

use crate::Codec;
use crate::Decoder;
use crate::Encoder;
use crate::VocoderError;
use crate::chip::ChipClient;

/// AMBEserver host when none is given (CLI tools only; the bridge
/// config requires one).
pub const DEFAULT_AMBESERVER_HOST: &str = "127.0.0.1";
/// AMBEserver UDP port when none is given; also `ambeserver`'s
/// default listen port.
pub const DEFAULT_AMBESERVER_PORT: u16 = 2460;
/// ThumbDV serial device when none is given (CLI tools only).
pub const DEFAULT_SERIAL_PORT: &str = "/dev/ttyUSB0";
/// ThumbDV serial baud rate when none is given.
pub const DEFAULT_THUMBDV_BAUD: u32 = 460_800;
/// Neural decoder softmax sampling temperature when none is given
/// (0.0 = argmax, which can produce whistle artifacts).
pub const DEFAULT_SAMPLE_TEMPERATURE: f32 = 0.7;

/// What a user can name as the backend for a codec or one of its
/// halves.  Input-side selector (config key / CLI flag value); the
/// settings for the chosen kind come with it into `ChipSpec` /
/// `EncoderSpec` / `DecoderSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum BackendKind {
    /// DVSI AMBE-3000R over serial.
    Thumbdv,
    /// DVSI chip behind an AMBEserver UDP proxy.
    Ambeserver,
    /// MD380 firmware vocoder JIT-emulated by dynarmic.
    Dynarmic,
    /// In-process neural encoder / decoder.
    Neural,
}

impl BackendKind {
    /// Lowercase name, as written in configs and on the command line.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Thumbdv => "thumbdv",
            Self::Ambeserver => "ambeserver",
            Self::Dynarmic => "dynarmic",
            Self::Neural => "neural",
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// ThumbDV serial connection (`[vocoder.thumbdv]` in the bridge
/// config).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct ThumbDvSpec {
    /// Serial device path.
    pub serial_port: String,
    /// Serial baud rate.
    #[cfg_attr(feature = "serde", serde(default = "default_thumbdv_baud"))]
    pub serial_baud: u32,
}

#[cfg(feature = "serde")]
fn default_thumbdv_baud() -> u32 {
    DEFAULT_THUMBDV_BAUD
}

/// AMBEserver UDP address (`[vocoder.ambeserver]` in the bridge
/// config).  `host` may be a name; it is resolved at open.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct AmbeserverSpec {
    /// Host name or IP address.
    pub host: String,
    /// UDP port.
    #[cfg_attr(feature = "serde", serde(default = "default_ambeserver_port"))]
    pub port: u16,
}

#[cfg(feature = "serde")]
fn default_ambeserver_port() -> u16 {
    DEFAULT_AMBESERVER_PORT
}

impl Default for AmbeserverSpec {
    fn default() -> Self {
        Self {
            host: DEFAULT_AMBESERVER_HOST.to_string(),
            port: DEFAULT_AMBESERVER_PORT,
        }
    }
}

impl AmbeserverSpec {
    /// Resolve `host:port` to the first address (blocking DNS).
    pub fn resolve(&self) -> Result<SocketAddr, VocoderError> {
        let target = format!("{self}");
        (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| VocoderError::Init(format!("resolving {target}: {e}")))?
            .next()
            .ok_or_else(|| VocoderError::Init(format!("no addresses resolved for {target}")))
    }
}

/// `host`, `host:port`, `[v6]:port` or a bare IPv6 address; the port
/// defaults to `DEFAULT_AMBESERVER_PORT`.
impl FromStr for AmbeserverSpec {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Ok(addr) = s.parse::<SocketAddr>() {
            return Ok(Self {
                host: addr.ip().to_string(),
                port: addr.port(),
            });
        }
        if s.parse::<IpAddr>().is_ok() {
            return Ok(Self {
                host: s.to_string(),
                port: DEFAULT_AMBESERVER_PORT,
            });
        }
        let (host, port) = match s.rsplit_once(':') {
            Some((host, port)) => (
                host,
                port.parse()
                    .map_err(|e| format!("bad port in {s:?}: {e}"))?,
            ),
            None => (s, DEFAULT_AMBESERVER_PORT),
        };
        if host.is_empty() {
            return Err(format!("missing host in {s:?}"));
        }
        Ok(Self {
            host: host.to_string(),
            port,
        })
    }
}

impl fmt::Display for AmbeserverSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.host.contains(':') {
            write!(f, "[{}]:{}", self.host, self.port)
        } else {
            write!(f, "{}:{}", self.host, self.port)
        }
    }
}

/// A backend whose one device / session / emulator serves both
/// directions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChipSpec {
    ThumbDv(ThumbDvSpec),
    Ambeserver(AmbeserverSpec),
    Dynarmic,
}

impl ChipSpec {
    #[must_use]
    pub fn kind(&self) -> BackendKind {
        match self {
            Self::ThumbDv(_) => BackendKind::Thumbdv,
            Self::Ambeserver(_) => BackendKind::Ambeserver,
            Self::Dynarmic => BackendKind::Dynarmic,
        }
    }

    /// `Err(NotCompiled)` if this build lacks the backend's feature.
    pub fn check_compiled(&self) -> Result<(), VocoderError> {
        match self {
            Self::ThumbDv(_) => require_feature(cfg!(feature = "thumbdv"), "thumbdv"),
            Self::Ambeserver(_) => Ok(()),
            Self::Dynarmic => require_feature(cfg!(feature = "dynarmic"), "dynarmic"),
        }
    }

    pub fn open(&self) -> Result<Codec, VocoderError> {
        match self {
            Self::ThumbDv(spec) => open_thumbdv(spec),
            Self::Ambeserver(spec) => crate::open_ambeserver(spec.resolve()?),
            Self::Dynarmic => open_dynarmic(),
        }
    }

    /// Open as a low-level `ChipClient` (rate / gain control).  Only
    /// the real chip backends have one.
    pub fn open_client(&self) -> Result<Box<dyn ChipClient>, VocoderError> {
        match self {
            Self::ThumbDv(spec) => open_thumbdv_client(spec),
            Self::Ambeserver(spec) => Ok(Box::new(crate::ambeserver::AmbeServerClient::connect(
                spec.resolve()?,
            )?)),
            Self::Dynarmic => Err(VocoderError::Init(
                "dynarmic has no chip-control client".into(),
            )),
        }
    }
}

/// Neural decoder step kernel, as named in configs / on the command
/// line.  Input-side selector for `NeuralStepSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum NeuralStep {
    /// Native Rust GRU kernel; needs GRU weight files.
    #[default]
    NativeGru,
    /// ONNX step model (`decoder_step.onnx`) via tract.
    Onnx,
}

/// Neural decoder step kernel with the files it needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NeuralStepSpec {
    /// Native Rust GRU kernel, flat-binary weights from `weights_dir`.
    NativeGru { weights_dir: PathBuf },
    /// ONNX step model from the decoder's `model_dir`.
    Onnx,
}

/// Neural decoder: tract frame-conditioning model plus a step kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct NeuralDecoderSpec {
    /// Directory with `decoder_frame.onnx` (and `decoder_step.onnx`
    /// for the ONNX step).
    pub model_dir: PathBuf,
    pub step: NeuralStepSpec,
    /// Softmax sampling temperature (0.0 = argmax).
    pub sample_temperature: f32,
}

impl NeuralDecoderSpec {
    /// Build from the input-side fields.  `None` if `step` is
    /// native GRU and `weights_dir` is missing; the caller words the
    /// error for its own surface (config key / flag).
    #[must_use]
    pub fn new(
        model_dir: PathBuf,
        step: NeuralStep,
        weights_dir: Option<PathBuf>,
        sample_temperature: Option<f32>,
    ) -> Option<Self> {
        let step = match step {
            NeuralStep::NativeGru => NeuralStepSpec::NativeGru {
                weights_dir: weights_dir?,
            },
            NeuralStep::Onnx => NeuralStepSpec::Onnx,
        };
        Some(Self {
            model_dir,
            step,
            sample_temperature: sample_temperature.unwrap_or(DEFAULT_SAMPLE_TEMPERATURE),
        })
    }
}

/// Encode half of a codec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncoderSpec {
    /// Encode half of a joint backend.
    Chip(ChipSpec),
    /// Neural encoder from one ONNX model file.
    Neural { model_path: PathBuf },
}

impl EncoderSpec {
    #[must_use]
    pub fn kind(&self) -> BackendKind {
        match self {
            Self::Chip(chip) => chip.kind(),
            Self::Neural { .. } => BackendKind::Neural,
        }
    }

    pub fn check_compiled(&self) -> Result<(), VocoderError> {
        match self {
            Self::Chip(chip) => chip.check_compiled(),
            Self::Neural { .. } => require_feature(cfg!(feature = "neural"), "neural"),
        }
    }

    pub fn open(&self) -> Result<Box<dyn Encoder>, VocoderError> {
        match self {
            Self::Chip(chip) => Ok(chip.open()?.into_encoder()),
            Self::Neural { model_path } => open_neural_encoder(model_path),
        }
    }
}

/// Decode half of a codec.
#[derive(Clone, Debug, PartialEq)]
pub enum DecoderSpec {
    /// Decode half of a joint backend.
    Chip(ChipSpec),
    Neural(NeuralDecoderSpec),
}

impl DecoderSpec {
    #[must_use]
    pub fn kind(&self) -> BackendKind {
        match self {
            Self::Chip(chip) => chip.kind(),
            Self::Neural(_) => BackendKind::Neural,
        }
    }

    pub fn check_compiled(&self) -> Result<(), VocoderError> {
        match self {
            Self::Chip(chip) => chip.check_compiled(),
            Self::Neural(_) => require_feature(cfg!(feature = "neural"), "neural"),
        }
    }

    pub fn open(&self) -> Result<Box<dyn Decoder>, VocoderError> {
        match self {
            Self::Chip(chip) => Ok(chip.open()?.into_decoder()),
            Self::Neural(spec) => open_neural_decoder(spec),
        }
    }
}

/// A whole codec: one joint backend, or independent halves.
#[derive(Clone, Debug, PartialEq)]
pub enum CodecSpec {
    Joint(ChipSpec),
    Split {
        encoder: EncoderSpec,
        decoder: DecoderSpec,
    },
}

impl CodecSpec {
    /// `Err(NotCompiled)` naming the first backend this build lacks.
    pub fn check_compiled(&self) -> Result<(), VocoderError> {
        match self {
            Self::Joint(chip) => chip.check_compiled(),
            Self::Split { encoder, decoder } => {
                encoder.check_compiled()?;
                decoder.check_compiled()
            }
        }
    }

    /// Open the backend(s); fails before opening anything if a
    /// backend isn't compiled in.
    pub fn open(&self) -> Result<Codec, VocoderError> {
        self.check_compiled()?;
        match self {
            Self::Joint(chip) => chip.open(),
            Self::Split { encoder, decoder } => Ok(Codec::split(encoder.open()?, decoder.open()?)),
        }
    }
}

fn require_feature(compiled: bool, feature: &'static str) -> Result<(), VocoderError> {
    if compiled {
        Ok(())
    } else {
        Err(VocoderError::NotCompiled(feature))
    }
}

// Per-feature openers; the feature-off stubs keep every `ChipSpec` /
// `EncoderSpec` / `DecoderSpec` variant openable in every build.

#[cfg(feature = "thumbdv")]
fn open_thumbdv(spec: &ThumbDvSpec) -> Result<Codec, VocoderError> {
    crate::open_thumbdv(&spec.serial_port, spec.serial_baud)
}

#[cfg(not(feature = "thumbdv"))]
fn open_thumbdv(_spec: &ThumbDvSpec) -> Result<Codec, VocoderError> {
    Err(VocoderError::NotCompiled("thumbdv"))
}

#[cfg(feature = "thumbdv")]
fn open_thumbdv_client(spec: &ThumbDvSpec) -> Result<Box<dyn ChipClient>, VocoderError> {
    Ok(Box::new(crate::thumbdv::ThumbDvClient::open(
        &spec.serial_port,
        spec.serial_baud,
    )?))
}

#[cfg(not(feature = "thumbdv"))]
fn open_thumbdv_client(_spec: &ThumbDvSpec) -> Result<Box<dyn ChipClient>, VocoderError> {
    Err(VocoderError::NotCompiled("thumbdv"))
}

#[cfg(feature = "dynarmic")]
fn open_dynarmic() -> Result<Codec, VocoderError> {
    Ok(crate::open_dynarmic())
}

#[cfg(not(feature = "dynarmic"))]
fn open_dynarmic() -> Result<Codec, VocoderError> {
    Err(VocoderError::NotCompiled("dynarmic"))
}

#[cfg(feature = "neural")]
fn open_neural_encoder(model_path: &std::path::Path) -> Result<Box<dyn Encoder>, VocoderError> {
    crate::open_neural_encoder(model_path)
}

#[cfg(not(feature = "neural"))]
fn open_neural_encoder(_model_path: &std::path::Path) -> Result<Box<dyn Encoder>, VocoderError> {
    Err(VocoderError::NotCompiled("neural"))
}

#[cfg(feature = "neural")]
fn open_neural_decoder(spec: &NeuralDecoderSpec) -> Result<Box<dyn Decoder>, VocoderError> {
    match &spec.step {
        NeuralStepSpec::NativeGru { weights_dir } => crate::open_native_gru_decoder(
            &spec.model_dir.join(crate::DECODER_FRAME_MODEL),
            weights_dir,
            spec.sample_temperature,
        ),
        NeuralStepSpec::Onnx => {
            crate::open_neural_decoder_from_dir(&spec.model_dir, spec.sample_temperature)
        }
    }
}

#[cfg(not(feature = "neural"))]
fn open_neural_decoder(_spec: &NeuralDecoderSpec) -> Result<Box<dyn Decoder>, VocoderError> {
    Err(VocoderError::NotCompiled("neural"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ambeserver(host: &str, port: u16) -> AmbeserverSpec {
        AmbeserverSpec {
            host: host.to_string(),
            port,
        }
    }

    #[test]
    fn ambeserver_parse_forms() {
        let cases = [
            ("127.0.0.1:2461", ambeserver("127.0.0.1", 2461)),
            (
                "127.0.0.1",
                ambeserver("127.0.0.1", DEFAULT_AMBESERVER_PORT),
            ),
            ("example.invalid:9", ambeserver("example.invalid", 9)),
            (
                "example.invalid",
                ambeserver("example.invalid", DEFAULT_AMBESERVER_PORT),
            ),
            ("[::1]:2461", ambeserver("::1", 2461)),
            ("::1", ambeserver("::1", DEFAULT_AMBESERVER_PORT)),
        ];
        for (text, want) in cases {
            assert_eq!(text.parse::<AmbeserverSpec>(), Ok(want), "{text}");
        }
        assert!("host:notaport".parse::<AmbeserverSpec>().is_err());
        assert!(":2460".parse::<AmbeserverSpec>().is_err());
    }

    /// `Display` round-trips through `FromStr` (clap prints the
    /// default with `Display` and parses it back).
    #[test]
    fn ambeserver_display_round_trips() {
        for spec in [AmbeserverSpec::default(), ambeserver("::1", 7)] {
            assert_eq!(spec.to_string().parse::<AmbeserverSpec>(), Ok(spec));
        }
        assert_eq!(AmbeserverSpec::default().to_string(), "127.0.0.1:2460");
    }

    #[test]
    fn neural_decoder_spec_defaults() {
        let spec = NeuralDecoderSpec::new(
            PathBuf::from("m"),
            NeuralStep::default(),
            Some(PathBuf::from("w")),
            None,
        )
        .expect("weights given");
        assert_eq!(
            spec.step,
            NeuralStepSpec::NativeGru {
                weights_dir: PathBuf::from("w")
            }
        );
        assert_eq!(spec.sample_temperature, DEFAULT_SAMPLE_TEMPERATURE);
    }

    #[test]
    fn native_gru_needs_weights_dir() {
        assert!(
            NeuralDecoderSpec::new(PathBuf::from("m"), NeuralStep::NativeGru, None, None).is_none()
        );
        let onnx = NeuralDecoderSpec::new(PathBuf::from("m"), NeuralStep::Onnx, None, Some(0.0))
            .expect("onnx needs no weights");
        assert_eq!(onnx.step, NeuralStepSpec::Onnx);
        assert_eq!(onnx.sample_temperature, 0.0);
    }

    #[test]
    fn missing_feature_is_not_compiled() {
        let dynarmic = CodecSpec::Joint(ChipSpec::Dynarmic).check_compiled();
        assert_eq!(dynarmic.is_ok(), cfg!(feature = "dynarmic"));
        if !cfg!(feature = "neural") {
            let encoder = EncoderSpec::Neural {
                model_path: PathBuf::from("m"),
            };
            assert!(matches!(
                encoder.open(),
                Err(VocoderError::NotCompiled("neural"))
            ));
        }
    }
}
