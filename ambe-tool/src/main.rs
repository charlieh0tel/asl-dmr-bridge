//! AMBE+2 encode / decode / roundtrip utility.
//!
//! Each 20 ms vocoder frame encodes 160 i16 PCM samples to 9 AMBE bytes.
//!
//! Frame formats (--in-format / --out-format):
//! - `ambe` (default): raw 9-byte channel-coded AMBE+2 frames (FEC intact)
//! - `bin`: bridge diagnostic format -- 49 source bits per frame packed
//!   MSB-first into 7 bytes in mbelib `ambe_d[]` order (FEC stripped)

use std::io::Write as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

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

#[derive(Clone, Copy, Debug, ValueEnum)]
enum EncoderBackend {
    Thumbdv,
    Ambeserver,
    Dynarmic,
    Neural,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DecoderBackend {
    Thumbdv,
    Ambeserver,
    Dynarmic,
    Neural,
}

// ---------------------------------------------------------------------------
// Subcommand args

#[derive(clap::Args)]
struct EncodeArgs {
    #[arg(long, value_enum)]
    encoder: EncoderBackend,
    /// Serial port for thumbdv encoder.
    #[arg(long, default_value = "/dev/ttyUSB0")]
    serial: String,
    /// AMBEserver UDP address.
    #[arg(long, default_value = "127.0.0.1:2460")]
    ambeserver: String,
    /// ONNX model path for neural encoder.
    #[arg(long)]
    encoder_model: Option<PathBuf>,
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
    decoder: DecoderBackend,
    /// Serial port for thumbdv decoder.
    #[arg(long, default_value = "/dev/ttyUSB0")]
    serial: String,
    /// AMBEserver UDP address.
    #[arg(long, default_value = "127.0.0.1:2460")]
    ambeserver: String,
    /// Directory with decoder_frame.onnx and GRU weight files for neural decoder.
    #[arg(long)]
    decoder_model: Option<PathBuf>,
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
    encoder: EncoderBackend,
    #[arg(long, value_enum)]
    decoder: DecoderBackend,
    /// Serial port for both thumbdv sides; overridden per-side by --encoder-serial/--decoder-serial.
    #[arg(long, default_value = "/dev/ttyUSB0")]
    serial: String,
    /// AMBEserver address for both sides; overridden per-side by --encoder-ambeserver/--decoder-ambeserver.
    #[arg(long, default_value = "127.0.0.1:2460")]
    ambeserver: String,
    /// Serial port for thumbdv encoder (overrides --serial).
    #[arg(long)]
    encoder_serial: Option<String>,
    /// AMBEserver address for encoder (overrides --ambeserver).
    #[arg(long)]
    encoder_ambeserver: Option<String>,
    /// ONNX model path for neural encoder.
    #[arg(long)]
    encoder_model: Option<PathBuf>,
    /// Serial port for thumbdv decoder (overrides --serial).
    #[arg(long)]
    decoder_serial: Option<String>,
    /// AMBEserver address for decoder (overrides --ambeserver).
    #[arg(long)]
    decoder_ambeserver: Option<String>,
    /// Directory with decoder_frame.onnx and GRU weight files for neural decoder.
    #[arg(long)]
    decoder_model: Option<PathBuf>,
    #[arg(long = "in")]
    input: PathBuf,
    #[arg(long = "out")]
    output: PathBuf,
}

// ---------------------------------------------------------------------------
// Backend factories

fn open_encoder(
    backend: EncoderBackend,
    serial: &str,
    ambeserver: &str,
    model: Option<&Path>,
) -> Result<Box<dyn ambe::Encoder>> {
    match backend {
        EncoderBackend::Thumbdv => {
            #[cfg(feature = "thumbdv")]
            {
                Ok(ambe::open_thumbdv(serial, None)?.into_encoder())
            }
            #[cfg(not(feature = "thumbdv"))]
            anyhow::bail!("thumbdv not compiled; rebuild with --features thumbdv")
        }
        EncoderBackend::Ambeserver => {
            let addr: SocketAddr = ambeserver
                .parse()
                .with_context(|| format!("parse --ambeserver {ambeserver}"))?;
            Ok(ambe::open_ambeserver(addr)?.into_encoder())
        }
        EncoderBackend::Dynarmic => {
            #[cfg(feature = "dynarmic")]
            {
                Ok(ambe::open_dynarmic().into_encoder())
            }
            #[cfg(not(feature = "dynarmic"))]
            anyhow::bail!("dynarmic not compiled; rebuild with --features dynarmic")
        }
        EncoderBackend::Neural => {
            #[cfg(feature = "neural")]
            {
                let path = model.context("--encoder-model required for neural encoder")?;
                return Ok(ambe::open_neural_encoder(path)?);
            }
            #[cfg(not(feature = "neural"))]
            {
                let _ = model;
                anyhow::bail!("neural not compiled; rebuild with --features neural")
            }
        }
    }
}

fn open_decoder(
    backend: DecoderBackend,
    serial: &str,
    ambeserver: &str,
    decoder_dir: Option<&Path>,
) -> Result<Box<dyn ambe::Decoder>> {
    match backend {
        DecoderBackend::Thumbdv => {
            #[cfg(feature = "thumbdv")]
            {
                Ok(ambe::open_thumbdv(serial, None)?.into_decoder())
            }
            #[cfg(not(feature = "thumbdv"))]
            anyhow::bail!("thumbdv not compiled; rebuild with --features thumbdv")
        }
        DecoderBackend::Ambeserver => {
            let addr: SocketAddr = ambeserver
                .parse()
                .with_context(|| format!("parse --ambeserver {ambeserver}"))?;
            Ok(ambe::open_ambeserver(addr)?.into_decoder())
        }
        DecoderBackend::Dynarmic => {
            #[cfg(feature = "dynarmic")]
            {
                Ok(ambe::open_dynarmic().into_decoder())
            }
            #[cfg(not(feature = "dynarmic"))]
            anyhow::bail!("dynarmic not compiled; rebuild with --features dynarmic")
        }
        DecoderBackend::Neural => {
            #[cfg(feature = "neural")]
            {
                // native_gru step: both model and weights in the same directory.
                let dir = decoder_dir.context("--decoder-model required for neural decoder")?;
                return Ok(ambe::open_native_gru_decoder_from_dirs(dir, dir, 0.7)?);
            }
            #[cfg(not(feature = "neural"))]
            {
                let _ = decoder_dir;
                anyhow::bail!("neural not compiled; rebuild with --features neural")
            }
        }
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
            let mut enc = open_encoder(
                a.encoder,
                &a.serial,
                &a.ambeserver,
                a.encoder_model.as_deref(),
            )?;
            let samples = read_wav(&a.input)?;
            info!(frames = samples.len() / PCM_SAMPLES, path = %a.input.display(), "encoding");
            let frames = encode_all(enc.as_mut(), &samples)?;
            write_frames(&a.output, &frames, a.out_format)?;
            info!(frames = frames.len(), path = %a.output.display(), "encoded");
        }
        Cmd::Decode(a) => {
            let mut dec = open_decoder(
                a.decoder,
                &a.serial,
                &a.ambeserver,
                a.decoder_model.as_deref(),
            )?;
            let frames = read_frames(&a.input, a.in_format)?;
            info!(frames = frames.len(), path = %a.input.display(), "decoding");
            let samples = decode_all(dec.as_mut(), &frames)?;
            write_wav(&a.output, &samples)?;
            info!(samples = samples.len(), path = %a.output.display(), "decoded");
        }
        Cmd::Roundtrip(a) => {
            let enc_serial = a.encoder_serial.as_deref().unwrap_or(&a.serial);
            let dec_serial = a.decoder_serial.as_deref().unwrap_or(&a.serial);
            let enc_ambeserver = a.encoder_ambeserver.as_deref().unwrap_or(&a.ambeserver);
            let dec_ambeserver = a.decoder_ambeserver.as_deref().unwrap_or(&a.ambeserver);
            // Encode and drop before opening decoder so thumbdv->thumbdv
            // doesn't double-open the serial port.
            let frames = {
                let mut enc = open_encoder(
                    a.encoder,
                    enc_serial,
                    enc_ambeserver,
                    a.encoder_model.as_deref(),
                )?;
                let samples = read_wav(&a.input)?;
                info!(
                    frames = samples.len() / PCM_SAMPLES,
                    path = %a.input.display(),
                    "encoding"
                );
                encode_all(enc.as_mut(), &samples)?
            };
            let samples = {
                let mut dec = open_decoder(
                    a.decoder,
                    dec_serial,
                    dec_ambeserver,
                    a.decoder_model.as_deref(),
                )?;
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
