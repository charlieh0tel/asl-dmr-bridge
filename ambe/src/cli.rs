//! Shared `clap` args that map onto `crate::spec`, so every tool
//! spells backend selection the same way.  Flatten the pieces a tool
//! needs:
//!
//! - `ChipArgs`: `--serial / --baud / --ambeserver` connection
//!   settings for the chip backends.
//! - `NeuralEncoderArgs`: `--encoder-model`.
//! - `NeuralDecoderArgs`: `--decoder-step / --decoder-model-dir /
//!   --decoder-weights-dir / --sample-temperature`.
//! - `ChipClientArgs`: `--backend` + `ChipArgs` + gain, for tools that
//!   drive a chip through `ChipClient` (rate / gain control).
//!
//! Defaults come from the `crate::spec` constants.

use std::path::PathBuf;

use clap::Args;

use crate::VocoderError;
use crate::chip::ChipClient;
use crate::spec::AmbeserverSpec;
use crate::spec::BackendKind;
use crate::spec::ChipSpec;
use crate::spec::DEFAULT_SAMPLE_TEMPERATURE;
use crate::spec::DEFAULT_SERIAL_PORT;
use crate::spec::DEFAULT_THUMBDV_BAUD;
use crate::spec::DecoderSpec;
use crate::spec::EncoderSpec;
use crate::spec::NeuralDecoderSpec;
use crate::spec::NeuralStep;
use crate::spec::ThumbDvSpec;

/// Connection settings for the chip backends; each applies only when
/// that backend is selected.
#[derive(Args, Clone, Debug)]
pub struct ChipArgs {
    /// ThumbDV serial device path.
    #[arg(long, default_value = DEFAULT_SERIAL_PORT)]
    pub serial: String,
    /// ThumbDV serial baud rate.
    #[arg(long, default_value_t = DEFAULT_THUMBDV_BAUD)]
    pub baud: u32,
    /// AMBEserver address, host[:port].
    #[arg(long, default_value_t = AmbeserverSpec::default())]
    pub ambeserver: AmbeserverSpec,
}

impl ChipArgs {
    /// `Err` for `BackendKind::Neural`, which isn't a chip backend.
    pub fn chip_spec(&self, kind: BackendKind) -> Result<ChipSpec, VocoderError> {
        match kind {
            BackendKind::Thumbdv => Ok(ChipSpec::ThumbDv(ThumbDvSpec {
                serial_port: self.serial.clone(),
                serial_baud: self.baud,
            })),
            BackendKind::Ambeserver => Ok(ChipSpec::Ambeserver(self.ambeserver.clone())),
            BackendKind::Dynarmic => Ok(ChipSpec::Dynarmic),
            BackendKind::Neural => Err(VocoderError::Init(
                "neural is not a joint (chip) backend".into(),
            )),
        }
    }
}

/// Neural encoder settings.
#[derive(Args, Clone, Debug)]
pub struct NeuralEncoderArgs {
    /// ONNX model file for the neural encoder.
    #[arg(long)]
    pub encoder_model: Option<PathBuf>,
}

impl NeuralEncoderArgs {
    pub fn encoder_spec(
        &self,
        kind: BackendKind,
        chip: &ChipArgs,
    ) -> Result<EncoderSpec, VocoderError> {
        match kind {
            BackendKind::Neural => {
                let model_path = self.encoder_model.clone().ok_or_else(|| {
                    VocoderError::Init("--encoder-model required for the neural encoder".into())
                })?;
                Ok(EncoderSpec::Neural { model_path })
            }
            chip_kind => Ok(EncoderSpec::Chip(chip.chip_spec(chip_kind)?)),
        }
    }
}

/// Neural decoder settings.
#[derive(Args, Clone, Debug)]
pub struct NeuralDecoderArgs {
    /// Neural decoder step kernel.
    #[arg(long, value_enum, default_value_t)]
    pub decoder_step: NeuralStep,
    /// Directory with decoder_frame.onnx (and decoder_step.onnx for
    /// the onnx step).
    #[arg(long, alias = "decoder-model")]
    pub decoder_model_dir: Option<PathBuf>,
    /// Directory with the flat-binary GRU weight files (native-gru
    /// step); defaults to --decoder-model-dir (the bundled decoder
    /// directories hold both).
    #[arg(long)]
    pub decoder_weights_dir: Option<PathBuf>,
    /// Neural decoder sampling temperature (0.0 = argmax).
    #[arg(long, default_value_t = DEFAULT_SAMPLE_TEMPERATURE)]
    pub sample_temperature: f32,
}

impl NeuralDecoderArgs {
    pub fn decoder_spec(
        &self,
        kind: BackendKind,
        chip: &ChipArgs,
    ) -> Result<DecoderSpec, VocoderError> {
        match kind {
            BackendKind::Neural => {
                let model_dir = self.decoder_model_dir.clone().ok_or_else(|| {
                    VocoderError::Init("--decoder-model-dir required for the neural decoder".into())
                })?;
                let weights_dir = self
                    .decoder_weights_dir
                    .clone()
                    .unwrap_or_else(|| model_dir.clone());
                let spec = NeuralDecoderSpec::new(
                    model_dir,
                    self.decoder_step,
                    Some(weights_dir),
                    Some(self.sample_temperature),
                )
                .expect("weights dir always given");
                Ok(DecoderSpec::Neural(spec))
            }
            chip_kind => Ok(DecoderSpec::Chip(chip.chip_spec(chip_kind)?)),
        }
    }
}

/// Chip selection plus gain, for `ChipClient` tools.
#[derive(Args, Clone, Debug)]
pub struct ChipClientArgs {
    /// Chip backend (thumbdv or ambeserver).
    #[arg(long, value_enum, default_value_t = BackendKind::Ambeserver)]
    pub backend: BackendKind,
    #[command(flatten)]
    pub chip: ChipArgs,
    /// Encoder input gain in dB; clamped to chip range.
    #[arg(long, allow_hyphen_values = true)]
    pub gain_in: Option<i8>,
    /// Decoder output gain in dB; clamped to chip range.
    #[arg(long, allow_hyphen_values = true)]
    pub gain_out: Option<i8>,
}

impl ChipClientArgs {
    /// Returns `Some((in, out))` when the user passed at least one of
    /// `--gain-in` / `--gain-out`; the unspecified side defaults to 0.
    #[must_use]
    pub fn gain(&self) -> Option<(i8, i8)> {
        match (self.gain_in, self.gain_out) {
            (None, None) => None,
            (i, o) => Some((i.unwrap_or(0), o.unwrap_or(0))),
        }
    }

    /// Open as a low-level `ChipClient`.  Gain is *not* auto-applied:
    /// the caller likely calls `reset()` mid-session, which wipes
    /// gain.  Use `apply_gain` after each reset instead.
    pub fn open_chip_client(&self) -> Result<Box<dyn ChipClient>, VocoderError> {
        self.chip.chip_spec(self.backend)?.open_client()
    }

    /// Apply configured gain to a `ChipClient`.  No-op when neither
    /// `--gain-in` nor `--gain-out` was given.  Call after each
    /// `reset()` since reset clears gain.
    pub fn apply_gain(&self, client: &mut dyn ChipClient) -> Result<(), VocoderError> {
        if let Some((i, o)) = self.gain() {
            client.set_gain(i, o)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct TestCli {
        #[arg(long, value_enum)]
        encoder: BackendKind,
        #[arg(long, value_enum)]
        decoder: BackendKind,
        #[command(flatten)]
        chip: ChipArgs,
        #[command(flatten)]
        neural_encoder: NeuralEncoderArgs,
        #[command(flatten)]
        neural_decoder: NeuralDecoderArgs,
    }

    fn parse(args: &[&str]) -> TestCli {
        TestCli::try_parse_from(std::iter::once("test").chain(args.iter().copied())).expect("parse")
    }

    fn specs(
        cli: &TestCli,
    ) -> (
        Result<EncoderSpec, VocoderError>,
        Result<DecoderSpec, VocoderError>,
    ) {
        (
            cli.neural_encoder.encoder_spec(cli.encoder, &cli.chip),
            cli.neural_decoder.decoder_spec(cli.decoder, &cli.chip),
        )
    }

    #[test]
    fn chip_defaults() {
        let cli = parse(&["--encoder", "thumbdv", "--decoder", "ambeserver"]);
        let (encoder, decoder) = specs(&cli);
        assert_eq!(
            encoder.expect("thumbdv"),
            EncoderSpec::Chip(ChipSpec::ThumbDv(ThumbDvSpec {
                serial_port: DEFAULT_SERIAL_PORT.to_string(),
                serial_baud: DEFAULT_THUMBDV_BAUD,
            }))
        );
        assert_eq!(
            decoder.expect("ambeserver"),
            DecoderSpec::Chip(ChipSpec::Ambeserver(AmbeserverSpec::default()))
        );
    }

    #[test]
    fn baud_and_ambeserver_are_honored() {
        let cli = parse(&[
            "--encoder",
            "thumbdv",
            "--decoder",
            "ambeserver",
            "--baud",
            "230400",
            "--ambeserver",
            "10.0.0.1:2461",
        ]);
        let (encoder, decoder) = specs(&cli);
        let EncoderSpec::Chip(ChipSpec::ThumbDv(thumbdv)) = encoder.expect("thumbdv") else {
            panic!("not thumbdv");
        };
        assert_eq!(thumbdv.serial_baud, 230_400);
        let DecoderSpec::Chip(ChipSpec::Ambeserver(ambeserver)) = decoder.expect("ambeserver")
        else {
            panic!("not ambeserver");
        };
        assert_eq!(ambeserver.to_string(), "10.0.0.1:2461");
    }

    #[test]
    fn neural_decoder_defaults_to_native_gru_with_separate_dirs() {
        let cli = parse(&[
            "--encoder",
            "neural",
            "--decoder",
            "neural",
            "--encoder-model",
            "enc.onnx",
            "--decoder-model-dir",
            "models",
            "--decoder-weights-dir",
            "weights",
        ]);
        let (encoder, decoder) = specs(&cli);
        assert_eq!(
            encoder.expect("neural encoder"),
            EncoderSpec::Neural {
                model_path: PathBuf::from("enc.onnx")
            }
        );
        assert_eq!(
            decoder.expect("neural decoder"),
            DecoderSpec::Neural(NeuralDecoderSpec {
                model_dir: PathBuf::from("models"),
                step: crate::spec::NeuralStepSpec::NativeGru {
                    weights_dir: PathBuf::from("weights")
                },
                sample_temperature: DEFAULT_SAMPLE_TEMPERATURE,
            })
        );
    }

    #[test]
    fn neural_requires_paths() {
        let cli = parse(&["--encoder", "neural", "--decoder", "neural"]);
        let (encoder, decoder) = specs(&cli);
        assert!(encoder.is_err());
        assert!(decoder.is_err());
        // native-gru (the default) reads weights from the model dir
        // when no weights dir is given.
        let cli = parse(&[
            "--encoder",
            "dynarmic",
            "--decoder",
            "neural",
            "--decoder-model",
            "models",
        ]);
        let DecoderSpec::Neural(decoder) = specs(&cli).1.expect("neural decoder") else {
            panic!("not neural");
        };
        assert_eq!(
            decoder.step,
            crate::spec::NeuralStepSpec::NativeGru {
                weights_dir: PathBuf::from("models")
            }
        );
        let cli = parse(&[
            "--encoder",
            "dynarmic",
            "--decoder",
            "neural",
            "--decoder-model-dir",
            "models",
            "--decoder-step",
            "onnx",
        ]);
        assert!(specs(&cli).1.is_ok());
    }
}
