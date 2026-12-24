use std::path::PathBuf;

use anyhow::Context;
use clap::Parser;

#[derive(Parser)]
#[command(about = "Benchmark NativeGruDecoder: decode N frames and print timing")]
struct Args {
    /// Directory containing the binary GRU weight files (and meta.json).
    #[arg(long)]
    weights_dir: PathBuf,
    /// Directory containing decoder_frame.onnx.  Defaults to --weights-dir.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Number of frames to decode.
    #[arg(long, default_value_t = 500)]
    frames: usize,
    /// Sampling temperature (0 = greedy argmax).
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let model_dir = args.model_dir.as_deref().unwrap_or(&args.weights_dir);
    let frame_model = model_dir.join("decoder_frame.onnx");

    let mut decoder =
        ambe::open_native_gru_decoder(&frame_model, &args.weights_dir, args.temperature)
            .context("open native GRU decoder")?;

    // All-zero source bits, channel-coded so FEC accepts the frame:
    // b0=0 is speech, so the full GRU step loop runs.
    let dummy_frame = ambe::voice_channel::channel_encode(&[0; ambe::voice_channel::RAW_BYTES]);

    for _ in 0..args.frames {
        decoder.decode(Some(&dummy_frame)).context("decode")?;
    }

    let t = decoder
        .timing()
        .context("native GRU decoder reports timing")?;
    eprintln!("frames:         {:6}", t.frames);
    eprintln!("frame_model:    {:6} us/frame", t.frame_model_us);
    eprintln!("gru_step x160:  {:6} us/frame", t.step_model_us);
    eprintln!(
        "total:          {:6} us/frame",
        t.frame_model_us + t.step_model_us
    );
    Ok(())
}
