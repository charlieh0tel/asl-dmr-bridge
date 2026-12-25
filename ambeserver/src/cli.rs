use ambe::spec::AmbeserverSpec;
use ambe::spec::DEFAULT_THUMBDV_BAUD;
use clap::Parser;
use clap::ValueEnum;
use clap::builder::NonEmptyStringValueParser;

/// What this server fronts.  Not `ambe::spec::BackendKind`: `thumbdv`
/// here is a byte relay to the chip, not an `ambe` codec, and an
/// AMBEserver can't front another one.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum Backend {
    /// Relay to a ThumbDV (or any DVSI AMBE-3000R) over serial.
    #[value(alias = "thumb-dv")]
    Thumbdv,
    /// In-process software vocoder via the dynarmic-emulated MD380
    /// firmware.
    Dynarmic,
    /// In-process neural encoder; decode delegates to dynarmic.
    Neural,
}

#[derive(Parser)]
#[command(
    name = "ambeserver",
    about = "UDP <-> AMBE-3000R proxy with one-holder exclusivity (ThumbDV or software vocoder)",
    version
)]
pub(crate) struct Args {
    /// Vocoder backend.
    #[arg(long, value_enum, default_value_t = Backend::Thumbdv)]
    pub(crate) backend: Backend,
    /// Serial device path (e.g. /dev/ttyUSB0).  Required when
    /// `--backend thumbdv`.  Empty is a usage error (exit 2) so an
    /// unset `SERIAL` in the systemd unit isn't retried.
    #[arg(
        long,
        required_if_eq("backend", "thumbdv"),
        value_parser = NonEmptyStringValueParser::new()
    )]
    pub(crate) serial: Option<String>,
    /// Baud rate (thumbdv backend only).
    #[arg(long, default_value_t = DEFAULT_THUMBDV_BAUD)]
    pub(crate) baud: u32,
    /// ONNX model file.  Required when `--backend neural`.
    #[arg(long, required_if_eq("backend", "neural"))]
    pub(crate) model_path: Option<std::path::PathBuf>,
    /// UDP listen address.
    #[arg(long, default_value_t = AmbeserverSpec::default().to_string())]
    pub(crate) listen: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_serial_is_usage_error() {
        let err = Args::try_parse_from(["ambeserver", "--serial", ""])
            .err()
            .expect("empty --serial must be rejected");
        assert_eq!(err.exit_code(), 2);
    }

    /// `--backend thumbdv` is the documented spelling and must make
    /// `--serial` required; `thumb-dv` (the old clap-derived name)
    /// still parses.
    #[test]
    fn thumbdv_backend_requires_serial() {
        let err = Args::try_parse_from(["ambeserver", "--backend", "thumbdv"])
            .err()
            .expect("--serial required");
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
        let args = Args::try_parse_from(["ambeserver", "--backend", "thumb-dv", "--serial", "x"])
            .expect("alias parses");
        assert!(matches!(args.backend, Backend::Thumbdv));
    }

    #[test]
    fn defaults_from_ambe_spec() {
        let args = Args::try_parse_from(["ambeserver", "--serial", "x"]).expect("parse");
        assert_eq!(args.baud, DEFAULT_THUMBDV_BAUD);
        assert_eq!(args.listen, "127.0.0.1:2460");
    }
}
