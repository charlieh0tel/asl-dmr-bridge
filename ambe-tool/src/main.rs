//! AMBE+2 encode / decode / roundtrip utility.
//!
//! Each 20 ms vocoder frame encodes 160 i16 PCM samples to 9 AMBE bytes.
//!
//! Frame formats (--in-format / --out-format):
//! - `ambe` (default): raw 9-byte channel-coded AMBE+2 frames (FEC intact)
//! - `bin`: bridge diagnostic format -- 49 source bits per frame packed
//!   MSB-first into 7 bytes in mbelib `ambe_d[]` order (FEC stripped)

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ambe::cli::ChipArgs;
use ambe::cli::NeuralDecoderArgs;
use ambe::cli::NeuralEncoderArgs;
use ambe::spec::AmbeserverSpec;
use ambe::spec::BackendKind;
use ambe::voice_channel::{RAW_BYTES, channel_encode, permute_mbelib_to_chip, to_source_bits};
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use dmr_types::{AMBE_FRAME_SIZE, AmbeFrame, PCM_SAMPLES};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use tracing::info;

#[derive(Parser)]
#[command(name = "ambe-tool")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Encode an 8 kHz mono i16 WAV to AMBE frames.
    Encode(EncodeArgs),
    /// Decode AMBE frames to an 8 kHz mono i16 WAV.
    Decode(DecodeArgs),
    /// Encode then decode; encoder closes before decoder opens.
    Roundtrip(RoundtripArgs),
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum FrameFormat {
    /// Raw 9-byte channel-coded AMBE+2 frames (FEC intact).
    #[default]
    Ambe,
    /// Bridge diagnostic format: 49 source bits packed MSB-first into 7 bytes,
    /// mbelib ambe_d[] order (FEC stripped).
    Bin,
}

// ---------------------------------------------------------------------------
// Subcommand args

#[derive(clap::Args)]
struct EncodeArgs {
    #[arg(long, value_enum)]
    encoder: BackendKind,
    #[command(flatten)]
    chip: ChipArgs,
    #[command(flatten)]
    neural: NeuralEncoderArgs,
    /// Output file format (ambe = 9-byte channel-coded; bin = 7-byte 49-bit source bits).
    #[arg(long, value_enum, default_value_t)]
    out_format: FrameFormat,
    #[arg(long = "in")]
    input: PathBuf,
    #[arg(long = "out")]
    output: PathBuf,
}

#[derive(clap::Args)]
struct DecodeArgs {
    #[arg(long, value_enum)]
    decoder: BackendKind,
    #[command(flatten)]
    chip: ChipArgs,
    #[command(flatten)]
    neural: NeuralDecoderArgs,
    /// Input file format (ambe = 9-byte channel-coded; bin = 7-byte 49-bit source bits).
    #[arg(long, value_enum, default_value_t)]
    in_format: FrameFormat,
    #[arg(long = "in")]
    input: PathBuf,
    #[arg(long = "out")]
    output: PathBuf,
}

#[derive(clap::Args)]
struct RoundtripArgs {
    #[arg(long, value_enum)]
    encoder: BackendKind,
    #[arg(long, value_enum)]
    decoder: BackendKind,
    /// Connection settings for both sides; --encoder-serial /
    /// --encoder-ambeserver / --decoder-serial / --decoder-ambeserver
    /// override per side.
    #[command(flatten)]
    chip: ChipArgs,
    /// Serial port for thumbdv encoder (overrides --serial).
    #[arg(long)]
    encoder_serial: Option<String>,
    /// AMBEserver address for encoder (overrides --ambeserver).
    #[arg(long)]
    encoder_ambeserver: Option<AmbeserverSpec>,
    /// Serial port for thumbdv decoder (overrides --serial).
    #[arg(long)]
    decoder_serial: Option<String>,
    /// AMBEserver address for decoder (overrides --ambeserver).
    #[arg(long)]
    decoder_ambeserver: Option<AmbeserverSpec>,
    #[command(flatten)]
    neural_encoder: NeuralEncoderArgs,
    #[command(flatten)]
    neural_decoder: NeuralDecoderArgs,
    #[arg(long = "in")]
    input: PathBuf,
    #[arg(long = "out")]
    output: PathBuf,
}

/// `chip` with one side's `--*-serial` / `--*-ambeserver` overrides.
fn side_chip(
    chip: &ChipArgs,
    serial: Option<&String>,
    ambeserver: Option<&AmbeserverSpec>,
) -> ChipArgs {
    ChipArgs {
        serial: serial.unwrap_or(&chip.serial).clone(),
        baud: chip.baud,
        ambeserver: ambeserver.unwrap_or(&chip.ambeserver).clone(),
    }
}

// ---------------------------------------------------------------------------
// Encode / decode

/// Encode every whole frame, then flush the encoder's lookahead tail.
fn encode_all(encoder: &mut dyn ambe::Encoder, samples: &[i16]) -> Result<Vec<AmbeFrame>> {
    let frames = samples.len() / PCM_SAMPLES;
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        let mut pcm = [0i16; PCM_SAMPLES];
        pcm.copy_from_slice(&samples[i * PCM_SAMPLES..(i + 1) * PCM_SAMPLES]);
        out.push(encoder.encode(&pcm).context("encode frame")?);
    }
    out.extend(encoder.flush().context("flush encoder")?);
    Ok(out)
}

/// Decode every frame, then flush the decoder's lookahead tail.
fn decode_all(decoder: &mut dyn ambe::Decoder, frames: &[AmbeFrame]) -> Result<Vec<i16>> {
    let mut out = Vec::with_capacity(frames.len() * PCM_SAMPLES);
    for frame in frames {
        out.extend_from_slice(&decoder.decode(Some(frame)).context("decode frame")?);
    }
    for pcm in decoder.flush().context("flush decoder")? {
        out.extend_from_slice(&pcm);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Frame I/O

fn read_ambe(path: &Path) -> Result<Vec<AmbeFrame>> {
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        data.len() % AMBE_FRAME_SIZE == 0,
        "{}: size {} is not a multiple of {AMBE_FRAME_SIZE}",
        path.display(),
        data.len()
    );
    Ok(data.as_chunks::<AMBE_FRAME_SIZE>().0.to_vec())
}

fn write_ambe(path: &Path, frames: &[AmbeFrame]) -> Result<()> {
    let mut f =
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    for frame in frames {
        f.write_all(frame)?;
    }
    Ok(())
}

fn read_bin(path: &Path) -> Result<Vec<AmbeFrame>> {
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        data.len() % RAW_BYTES == 0,
        "{}: size {} is not a multiple of {RAW_BYTES}",
        path.display(),
        data.len()
    );
    Ok(data
        .as_chunks::<RAW_BYTES>()
        .0
        .iter()
        .map(|mbelib| channel_encode(&permute_mbelib_to_chip(mbelib)))
        .collect())
}

fn write_bin(path: &Path, frames: &[AmbeFrame]) -> Result<()> {
    let mut f =
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    for frame in frames {
        f.write_all(&to_source_bits(frame))?;
    }
    Ok(())
}

fn read_frames(path: &Path, fmt: FrameFormat) -> Result<Vec<AmbeFrame>> {
    match fmt {
        FrameFormat::Ambe => read_ambe(path),
        FrameFormat::Bin => read_bin(path),
    }
}

fn write_frames(path: &Path, frames: &[AmbeFrame], fmt: FrameFormat) -> Result<()> {
    match fmt {
        FrameFormat::Ambe => write_ambe(path, frames),
        FrameFormat::Bin => write_bin(path, frames),
    }
}

// ---------------------------------------------------------------------------
// WAV I/O

fn read_wav(path: &Path) -> Result<Vec<i16>> {
    let mut reader = WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1
            && spec.sample_rate == 8000
            && spec.bits_per_sample == 16
            && spec.sample_format == SampleFormat::Int,
        "{}: expected 8 kHz mono i16 PCM, got {spec:?}",
        path.display()
    );
    Ok(reader.samples::<i16>().collect::<Result<Vec<_>, _>>()?)
}

fn write_wav(path: &Path, samples: &[i16]) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: 8000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer =
        WavWriter::create(path, spec).with_context(|| format!("create {}", path.display()))?;
    for &s in samples {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Run

fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Encode(a) => {
            let mut enc = a.neural.encoder_spec(a.encoder, &a.chip)?.open()?;
            let samples = read_wav(&a.input)?;
            info!(frames = samples.len() / PCM_SAMPLES, path = %a.input.display(), "encoding");
            let frames = encode_all(enc.as_mut(), &samples)?;
            write_frames(&a.output, &frames, a.out_format)?;
            info!(frames = frames.len(), path = %a.output.display(), "encoded");
        }
        Cmd::Decode(a) => {
            let mut dec = a.neural.decoder_spec(a.decoder, &a.chip)?.open()?;
            let frames = read_frames(&a.input, a.in_format)?;
            info!(frames = frames.len(), path = %a.input.display(), "decoding");
            let samples = decode_all(dec.as_mut(), &frames)?;
            write_wav(&a.output, &samples)?;
            info!(samples = samples.len(), path = %a.output.display(), "decoded");
        }
        Cmd::Roundtrip(a) => {
            let encoder_chip = side_chip(
                &a.chip,
                a.encoder_serial.as_ref(),
                a.encoder_ambeserver.as_ref(),
            );
            let decoder_chip = side_chip(
                &a.chip,
                a.decoder_serial.as_ref(),
                a.decoder_ambeserver.as_ref(),
            );
            let encoder = a.neural_encoder.encoder_spec(a.encoder, &encoder_chip)?;
            let decoder = a.neural_decoder.decoder_spec(a.decoder, &decoder_chip)?;
            // Encode and drop before opening decoder so thumbdv->thumbdv
            // doesn't double-open the serial port.
            let frames = {
                let mut enc = encoder.open()?;
                let samples = read_wav(&a.input)?;
                info!(
                    frames = samples.len() / PCM_SAMPLES,
                    path = %a.input.display(),
                    "encoding"
                );
                encode_all(enc.as_mut(), &samples)?
            };
            let samples = {
                let mut dec = decoder.open()?;
                info!(frames = frames.len(), "decoding");
                decode_all(dec.as_mut(), &frames)?
            };
            write_wav(&a.output, &samples)?;
            info!(samples = samples.len(), path = %a.output.display(), "done");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    tracing_subscriber::fmt::init();
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use ambe::spec::ChipSpec;
    use ambe::spec::DEFAULT_SERIAL_PORT;
    use ambe::spec::DecoderSpec;
    use ambe::spec::EncoderSpec;

    use super::*;

    #[test]
    fn roundtrip_per_side_overrides() {
        let cli = Cli::try_parse_from([
            "ambe-tool",
            "roundtrip",
            "--encoder",
            "thumbdv",
            "--decoder",
            "ambeserver",
            "--encoder-serial",
            "/dev/ttyUSB1",
            "--decoder-ambeserver",
            "10.0.0.2",
            "--baud",
            "230400",
            "--in",
            "in.wav",
            "--out",
            "out.wav",
        ])
        .expect("parse");
        let Cmd::Roundtrip(a) = cli.cmd else {
            panic!("not roundtrip");
        };
        let encoder_chip = side_chip(&a.chip, a.encoder_serial.as_ref(), None);
        let decoder_chip = side_chip(&a.chip, None, a.decoder_ambeserver.as_ref());
        let EncoderSpec::Chip(ChipSpec::ThumbDv(thumbdv)) = a
            .neural_encoder
            .encoder_spec(a.encoder, &encoder_chip)
            .expect("encoder")
        else {
            panic!("not thumbdv");
        };
        assert_eq!(thumbdv.serial_port, "/dev/ttyUSB1");
        assert_eq!(thumbdv.serial_baud, 230_400);
        assert_eq!(decoder_chip.serial, DEFAULT_SERIAL_PORT);
        let DecoderSpec::Chip(ChipSpec::Ambeserver(ambeserver)) = a
            .neural_decoder
            .decoder_spec(a.decoder, &decoder_chip)
            .expect("decoder")
        else {
            panic!("not ambeserver");
        };
        assert_eq!(ambeserver.to_string(), "10.0.0.2:2460");
    }
}
