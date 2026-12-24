//! Native Rust GRU decoder: weights, one-step math, and the
//! `NativeGruDecoder` vocoder that replaces the ONNX step model with
//! this kernel while keeping the tract frame-conditioning model.
//!
//! Weight layout (all f32 LE, row-major on disk).  Dimensions that
//! vary with the model variant are written as `H` (gru_hidden from
//! meta.json); fixed dimensions are literal:
//!   sample_embed  [256,  8]
//!   W_ir/iz/in    [H, 136]  GRU input weights; split at load time into
//!                            embed-half [H, 8] and cond-half [H, 128]
//!                            for per-frame cond precomputation.
//!   W_hr/hz/hn    [H,   H]  GRU hidden weights (r, z, n gates)
//!   b_ir/iz/in    [H]       GRU input biases
//!   b_hr/hz/hn    [H]       GRU hidden biases
//!   fc1_weight    [FC,  H]  dual-FC layer 1 weight (FC = dual_fc_hidden)
//!   fc1_bias      [FC]
//!   fc2_weight    [256, FC] dual-FC layer 2 weight (output always 256)
//!   fc2_bias      [256]

use std::ops::RangeInclusive;
use std::path::Path;
use std::time::Instant;

use faer::Accum;
use faer::Mat;
use faer::MatMut;
use faer::MatRef;
use faer::Par;
use tracing::info;
use tracing::warn;
use tract_onnx::prelude::Framework;
use tract_onnx::prelude::InferenceModelExt;
use tract_onnx::prelude::IntoTensor;
use tract_onnx::prelude::TypedModel;
use tract_onnx::prelude::TypedRunnableModel;
use tract_onnx::prelude::tract_ndarray;
use tract_onnx::prelude::tvec;

use crate::Decoder;
use crate::DecoderTimingUs;
use crate::VocoderError;
use crate::neural::ContextWindow;
use crate::neural::GainEnvelope;
use crate::neural::SILENCE_PCM;
use crate::neural::Target;
use crate::neural::Window;
use crate::neural::received_row;
use crate::neural::window_tensor;
use dmr_types::AmbeFrame;
use dmr_types::PCM_SAMPLES;
use dmr_types::PcmFrame;

// Fixed dimensions shared by all model variants.
const INPUT: usize = 136; // EMBED_DIM(8) + COND_DIM(128)
const MU_CHANNELS: usize = 256;
const EMBED_DIM: usize = 8;
pub(crate) const COND_DIM: usize = 128;
pub(crate) const MU_SILENCE: u8 = 128;
// AMBE+2 b0 values >= 120 are special frames (mbelib
// `mbe_decodeAmbe2450Parms`): erasure 120-123, silence 124-125, tone
// 126-127.  Erasures are concealed like lost frames; silence and tone
// render as (ramped) silence -- the decoders do not synthesize tones.
pub(crate) const B0_SPECIAL_MIN: u16 = 120;
pub(crate) const B0_ERASURE: RangeInclusive<u16> = B0_SPECIAL_MIN..=123;
pub(crate) const B0_SILENCE: u16 = 124;
// `voiced_flag` input for v8+ frame models.  Only speech targets
// (b0 < B0_SPECIAL_MIN) reach synthesis, so this is the only value
// fed.  TODO: confirm against nambe training whether the flag means
// "not a special frame" (as here) or per-frame voicing; if the
// latter, derive it from the target row instead.
pub(crate) const SPEECH_VOICED_FLAG: i64 = 1;
// Log frame+step split when total exceeds this threshold (one 8 kHz frame = 20 ms).
const DECODE_SLOW_THRESHOLD_US: u128 = 20_000;

/// Xorshift64 PRNG for multinomial sampling; no cryptographic requirement.
/// Seeded once from the system RNG at construction.
#[cfg(feature = "neural")]
pub(crate) struct Rng(u64);

#[cfg(feature = "neural")]
impl Rng {
    pub(crate) fn new() -> Self {
        let mut buf = [0u8; 8];
        getrandom::fill(&mut buf).expect("getrandom");
        let s = u64::from_le_bytes(buf);
        Self(if s == 0 { 1 } else { s })
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        // 24 random bits mapped to [0, 1).
        (x >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }
}

/// Sample one index from `logits` with temperature `t` via stable softmax + CDF.
/// Two passes over `logits`; no heap allocation.
#[cfg(feature = "neural")]
pub(crate) fn sample_logits(logits: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    let inv_t = 1.0 / temperature;
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = logits.iter().map(|&v| ((v - max) * inv_t).exp()).sum();
    let threshold = rng.next_f32() * z;
    let mut cdf = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        cdf += ((v - max) * inv_t).exp();
        if cdf >= threshold {
            return i;
        }
    }
    logits.len() - 1
}

/// All GRU weight matrices and bias vectors, loaded from a flat-binary
/// weight directory.  `hidden` is read from `meta.json` and may be
/// 256, 128, or 96 depending on the model variant.
///
/// Weight matrices are stored as column-major `faer::Mat<f32>` (re-laid-out
/// from row-major on-disk; shape is unchanged); SIMD dispatch is handled by faer.
pub(crate) struct GruWeights {
    /// GRU hidden dimension for this model variant.
    pub(crate) hidden: usize,
    /// Dual-FC hidden dimension (may differ from `hidden`).
    pub(crate) dual_fc_hidden: usize,
    /// [256, 8] µ-law embedding lookup table.
    sample_embed: Box<[[f32; EMBED_DIM]; MU_CHANNELS]>,
    /// [H, 8] embed-half of GRU input weights for r, z, n gates.
    w_ir_e: Mat<f32>,
    w_iz_e: Mat<f32>,
    w_in_e: Mat<f32>,
    /// [H, 128] cond-half of GRU input weights for r, z, n gates.
    w_ir_c: Mat<f32>,
    w_iz_c: Mat<f32>,
    w_in_c: Mat<f32>,
    /// [H, H] GRU hidden weights for r, z, n gates.
    w_hr: Mat<f32>,
    w_hz: Mat<f32>,
    w_hn: Mat<f32>,
    /// [H] GRU biases: input and hidden, for r, z, n.
    b_ir: Box<[f32]>,
    b_iz: Box<[f32]>,
    b_in: Box<[f32]>,
    b_hr: Box<[f32]>,
    b_hz: Box<[f32]>,
    b_hn: Box<[f32]>,
    /// [FC, H] dual-FC layer 1; [256, FC] dual-FC layer 2.
    fc1_weight: Mat<f32>,
    fc1_bias: Box<[f32]>,
    /// fc2 output is always MU_CHANNELS=256 regardless of hidden size.
    fc2_weight: Mat<f32>,
    fc2_bias: Box<[f32]>,
}

impl GruWeights {
    pub(crate) fn load(dir: &Path) -> Result<Self, VocoderError> {
        let (hidden, dual_fc_hidden) = read_meta(dir)?;
        let (w_ir_e, w_ir_c) = load_input_matrix_split(dir, "W_ir.bin", hidden)?;
        let (w_iz_e, w_iz_c) = load_input_matrix_split(dir, "W_iz.bin", hidden)?;
        let (w_in_e, w_in_c) = load_input_matrix_split(dir, "W_in.bin", hidden)?;
        Ok(Self {
            hidden,
            dual_fc_hidden,
            sample_embed: load_embed(dir, "sample_embed.bin")?,
            w_ir_e,
            w_ir_c,
            w_iz_e,
            w_iz_c,
            w_in_e,
            w_in_c,
            w_hr: load_matrix_faer(dir, "W_hr.bin", hidden, hidden)?,
            w_hz: load_matrix_faer(dir, "W_hz.bin", hidden, hidden)?,
            w_hn: load_matrix_faer(dir, "W_hn.bin", hidden, hidden)?,
            b_ir: load_bias(dir, "b_ir.bin", hidden)?,
            b_iz: load_bias(dir, "b_iz.bin", hidden)?,
            b_in: load_bias(dir, "b_in.bin", hidden)?,
            b_hr: load_bias(dir, "b_hr.bin", hidden)?,
            b_hz: load_bias(dir, "b_hz.bin", hidden)?,
            b_hn: load_bias(dir, "b_hn.bin", hidden)?,
            fc1_weight: load_matrix_faer(dir, "fc1_weight.bin", dual_fc_hidden, hidden)?,
            fc1_bias: load_bias(dir, "fc1_bias.bin", dual_fc_hidden)?,
            fc2_weight: load_matrix_faer(dir, "fc2_weight.bin", MU_CHANNELS, dual_fc_hidden)?,
            fc2_bias: load_bias(dir, "fc2_bias.bin", MU_CHANNELS)?,
        })
    }
}

/// Pre-allocated scratch buffers for the GRU frame decode pipeline.
/// `precompute_cond` fills the `cond_w*` slots once per frame; `gru_step`
/// reuses the remaining slots for all 160 steps within the frame.
pub(crate) struct GruWorkspace {
    /// Precomputed W_i{r,z,n}_c @ cond for the current frame (H each).
    /// Filled by `precompute_cond`; valid for all 160 steps of the frame.
    cond_wr: Box<[f32]>,
    cond_wz: Box<[f32]>,
    cond_wn: Box<[f32]>,
    wr_x: Box<[f32]>,   // hidden
    whr_h: Box<[f32]>,  // hidden
    r: Box<[f32]>,      // hidden
    wz_x: Box<[f32]>,   // hidden
    whz_h: Box<[f32]>,  // hidden
    z: Box<[f32]>,      // hidden
    wn_x: Box<[f32]>,   // hidden
    whn_h: Box<[f32]>,  // hidden
    n: Box<[f32]>,      // hidden
    a: Box<[f32]>,      // dual_fc_hidden
    logits: Box<[f32]>, // MU_CHANNELS
}

impl GruWorkspace {
    fn new(hidden: usize, dual_fc_hidden: usize) -> Self {
        let h = || vec![0f32; hidden].into_boxed_slice();
        Self {
            cond_wr: h(),
            cond_wz: h(),
            cond_wn: h(),
            wr_x: h(),
            whr_h: h(),
            r: h(),
            wz_x: h(),
            whz_h: h(),
            z: h(),
            wn_x: h(),
            whn_h: h(),
            n: h(),
            a: vec![0f32; dual_fc_hidden].into_boxed_slice(),
            logits: vec![0f32; MU_CHANNELS].into_boxed_slice(),
        }
    }
}

/// Precompute the cond contributions to all three GRU input gates.
/// Must be called once per frame before the `gru_step` loop, whenever
/// `cond` changes.  Results are cached in `s.cond_wr/wz/wn`.
pub(crate) fn precompute_cond(cond: &[f32], w: &GruWeights, s: &mut GruWorkspace) {
    faer_gemv(&w.w_ir_c, cond, &mut s.cond_wr);
    faer_gemv(&w.w_iz_c, cond, &mut s.cond_wz);
    faer_gemv(&w.w_in_c, cond, &mut s.cond_wn);
}

/// GRU + FC step: given the previous µ-law code and hidden state,
/// produce the next µ-law code.  `h` is updated in-place; `s` is a
/// workspace buffer (no heap allocation).  Caller must have called
/// `precompute_cond` for the current frame before entering the loop.
///
/// PyTorch GRU convention:
///   r = sigmoid(W_ir @ x + b_ir + W_hr @ h + b_hr)
///   z = sigmoid(W_iz @ x + b_iz + W_hz @ h + b_hz)
///   n = tanh(W_in @ x + b_in + r * (W_hn @ h + b_hn))
///   h' = (1 - z) * n + z * h
///   a  = tanh(fc1 @ h' + fc1_bias)
///   next_mu = argmax(fc2 @ a + fc2_bias)
///
/// x = concat(embed[prev_mu], cond); the cond part is precomputed
/// by `precompute_cond`; only the 8-element embed part is computed here.
pub(crate) fn gru_step(prev_mu: u8, h: &mut [f32], w: &GruWeights, s: &mut GruWorkspace) -> u8 {
    let hidden = w.hidden;
    let embed = &w.sample_embed[usize::from(prev_mu)];

    // r gate: W_ir_e @ embed + cond_wr (precomputed) + b_ir + W_hr @ h + b_hr
    faer_gemv(&w.w_ir_e, embed, &mut s.wr_x);
    faer_gemv(&w.w_hr, h, &mut s.whr_h);
    for i in 0..hidden {
        s.r[i] = sigmoid(s.wr_x[i] + s.cond_wr[i] + w.b_ir[i] + s.whr_h[i] + w.b_hr[i]);
    }

    // z gate
    faer_gemv(&w.w_iz_e, embed, &mut s.wz_x);
    faer_gemv(&w.w_hz, h, &mut s.whz_h);
    for i in 0..hidden {
        s.z[i] = sigmoid(s.wz_x[i] + s.cond_wz[i] + w.b_iz[i] + s.whz_h[i] + w.b_hz[i]);
    }

    // n gate
    faer_gemv(&w.w_in_e, embed, &mut s.wn_x);
    faer_gemv(&w.w_hn, h, &mut s.whn_h);
    for i in 0..hidden {
        s.n[i] = (s.wn_x[i] + s.cond_wn[i] + w.b_in[i] + s.r[i] * (s.whn_h[i] + w.b_hn[i])).tanh();
    }

    // h' = (1 - z) * n + z * h  (written back into h in-place)
    for ((h_i, &z_i), &n_i) in h.iter_mut().zip(s.z.iter()).zip(s.n.iter()) {
        *h_i = (1.0 - z_i) * n_i + z_i * *h_i;
    }

    // dual FC: a = tanh(fc1 @ h' + fc1_bias)
    faer_gemv(&w.fc1_weight, h, &mut s.a);
    for (v, &b) in s.a.iter_mut().zip(w.fc1_bias.iter()) {
        *v = (*v + b).tanh();
    }

    // logits = fc2 @ a + fc2_bias
    faer_gemv(&w.fc2_weight, &s.a, &mut s.logits);
    for (v, &b) in s.logits.iter_mut().zip(w.fc2_bias.iter()) {
        *v += b;
    }

    // next_mu = argmax(logits)
    let mut best_i = usize::from(MU_SILENCE);
    let mut best_v = s.logits[best_i];
    for (i, &v) in s.logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u8
}

/// Matrix-vector product: out = W * x, written into `out`.
/// faer handles SIMD dispatch (AVX2+FMA on x86-64, NEON on aarch64)
/// via its pulp backend at runtime.
fn faer_gemv(w: &Mat<f32>, x: &[f32], out: &mut [f32]) {
    let nrows = w.nrows();
    let ncols = w.ncols();
    let x_ref = MatRef::<f32>::from_column_major_slice(x, ncols, 1);
    let out_mut = MatMut::<f32>::from_column_major_slice_mut(out, nrows, 1);
    faer::linalg::matmul::matmul(
        out_mut,
        Accum::Replace,
        w.as_ref(),
        x_ref,
        1.0_f32,
        Par::Seq,
    );
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Return a silence PCM frame with output gain applied.
pub(crate) fn silence_pcm(out_db: dsp::dB) -> PcmFrame {
    let mut out = [0i16; PCM_SAMPLES];
    out_db.apply(&mut out);
    out
}

/// µ-law decode: 8-bit code 0..=255 → f32 PCM in [-1, 1].
/// Then scale to i16 range.
pub(crate) fn ulaw_decode(mu: u8) -> i16 {
    const MU: f32 = 255.0;
    let x = f32::from(mu) * 2.0 / MU - 1.0;
    let linear = x.signum() * ((1.0 + MU).powf(x.abs()) - 1.0) / MU;
    (linear * 32768.0).clamp(-32768.0, 32767.0) as i16
}

/// Neural decoder using the tract frame-conditioning model and a native
/// Rust GRU step kernel.  Drop-in replacement for `NeuralDecoder`
/// on architectures where ONNX runtime is unavailable or slow.
///
/// Same `ContextWindow` as `NeuralDecoder`: first 2 `decode` calls
/// return silence while it fills; `flush` drains the rest.
pub(crate) struct NativeGruDecoder {
    /// Tract frame model: [1,5,9] i64 → [1,128] f32.  Called once/frame.
    /// v8+: also accepts voiced_flag [1] i64 as a second input.
    frame_plan: TypedRunnableModel<TypedModel>,
    weights: GruWeights,
    /// Cumulative wall-time in the frame model (ns).
    frame_ns: u64,
    /// Cumulative wall-time in GRU steps per frame (ns).
    step_ns: u64,
    /// Frames timed.
    frames_timed: u64,
    window: ContextWindow,
    envelope: GainEnvelope,
    prev_mu: u8,
    h: Box<[f32]>,
    scratch: GruWorkspace,
    out_db: dsp::dB,
    /// True when the frame model requires a `voiced_flag [1] i64` second input.
    requires_voiced_flag: bool,
    /// Sampling temperature (0.0 = argmax; 0.7 = recommended for whistle suppression).
    sample_temperature: f32,
    rng: Rng,
}

impl NativeGruDecoder {
    pub(crate) fn open(
        frame_model_path: &Path,
        weights_dir: &Path,
        sample_temperature: f32,
    ) -> Result<Self, VocoderError> {
        let onnx = tract_onnx::onnx();
        let frame_proto = onnx
            .proto_model_for_path(frame_model_path)
            .map_err(|e| init_err(format!("load {}: {e}", frame_model_path.display())))?;

        let mu_silence_i64: i64 = {
            use std::collections::HashMap;
            use std::str::FromStr;
            let props: HashMap<&str, &str> = frame_proto
                .metadata_props
                .iter()
                .map(|kv| (kv.key.as_str(), kv.value.as_str()))
                .collect();
            props
                .get("nambe.mu_silence")
                .and_then(|s| i64::from_str(s).ok())
                .unwrap_or(128)
        };
        if mu_silence_i64 != i64::from(MU_SILENCE) {
            return Err(init_err(format!(
                "nambe.mu_silence={mu_silence_i64}, expected {MU_SILENCE}"
            )));
        }

        let requires_voiced_flag = frame_proto
            .graph
            .as_ref()
            .map(|g| g.input.iter().any(|i| i.name == "voiced_flag"))
            .unwrap_or(false);

        let frame_plan = onnx
            .parse(&frame_proto, None)
            .map_err(|e| init_err(format!("parse {}: {e}", frame_model_path.display())))?
            .model
            .into_typed()
            .map_err(|e| init_err(format!("into_typed: {e}")))?
            .into_optimized()
            .map_err(|e| init_err(format!("optimize: {e}")))?
            .into_runnable()
            .map_err(|e| init_err(format!("runnable: {e}")))?;

        info!(
            path = %frame_model_path.display(),
            requires_voiced_flag,
            "native GRU decoder: frame model loaded"
        );

        let weights = GruWeights::load(weights_dir)?;
        let hidden = weights.hidden;
        let dual_fc_hidden = weights.dual_fc_hidden;
        info!(
            dir = %weights_dir.display(),
            hidden,
            dual_fc_hidden,
            sample_temperature,
            "native GRU decoder: weights loaded"
        );

        Ok(Self {
            frame_plan,
            scratch: GruWorkspace::new(hidden, dual_fc_hidden),
            weights,
            frame_ns: 0,
            step_ns: 0,
            frames_timed: 0,
            window: ContextWindow::default(),
            envelope: GainEnvelope::default(),
            prev_mu: MU_SILENCE,
            h: vec![0.0; hidden].into_boxed_slice(),
            out_db: dsp::dB::UNITY,
            requires_voiced_flag,
            sample_temperature,
            rng: Rng::new(),
        })
    }

    /// Render one decode target: synthesize at the envelope's gain,
    /// or emit silence once muted.  `h` is preserved across mutes so
    /// the model recovers on speech.
    fn render(&mut self, target: &Target) -> Result<PcmFrame, VocoderError> {
        let Some((window, ramp)) = self.envelope.plan(target) else {
            self.prev_mu = MU_SILENCE;
            return Ok(silence_pcm(self.out_db));
        };
        let mut pcm = self.synthesize(&window)?;
        ramp.apply(&mut pcm);
        Ok(pcm)
    }

    fn synthesize(&mut self, window: &Window) -> Result<PcmFrame, VocoderError> {
        // Frame model: [1,5,9] (+ optional voiced_flag [1]) → cond [1,128]
        let bits_tensor = window_tensor(window);

        let t_frame = Instant::now();
        let frame_out = if self.requires_voiced_flag {
            let vf_tensor = tract_ndarray::arr1(&[SPEECH_VOICED_FLAG]).into_tensor();
            self.frame_plan
                .run(tvec![bits_tensor.into(), vf_tensor.into()])
                .map_err(|e| VocoderError::Decode(format!("frame inference: {e}")))?
        } else {
            self.frame_plan
                .run(tvec![bits_tensor.into()])
                .map_err(|e| VocoderError::Decode(format!("frame inference: {e}")))?
        };
        let frame_elapsed = t_frame.elapsed();
        self.frame_ns += frame_elapsed.as_nanos() as u64; // u128->u64: frame times are <<2^64 ns

        let cond_slice = frame_out[0]
            .as_slice::<f32>()
            .map_err(|e| VocoderError::Decode(format!("cond output: {e}")))?;
        if cond_slice.len() != COND_DIM {
            return Err(VocoderError::Decode(format!(
                "cond dim {} != {COND_DIM}",
                cond_slice.len()
            )));
        }
        let mut cond = [0f32; COND_DIM];
        cond.copy_from_slice(cond_slice);

        // Native GRU: 160 steps.  cond is constant across the frame, so
        // precompute its gate contributions once before the step loop.
        let t_step = Instant::now();
        precompute_cond(&cond, &self.weights, &mut self.scratch);
        let mut out = [0i16; PCM_SAMPLES];
        let mut prev_mu = self.prev_mu;
        let use_sampling = self.sample_temperature > 0.0;
        for s in out.iter_mut() {
            let argmax_mu = gru_step(prev_mu, &mut self.h, &self.weights, &mut self.scratch);
            let next_mu = if use_sampling {
                sample_logits(&self.scratch.logits, self.sample_temperature, &mut self.rng) as u8
            } else {
                argmax_mu
            };
            *s = ulaw_decode(next_mu);
            prev_mu = next_mu;
        }
        let step_elapsed = t_step.elapsed();
        self.step_ns += step_elapsed.as_nanos() as u64; // u128->u64: same
        self.frames_timed += 1;
        let frame_us = frame_elapsed.as_micros();
        let step_us = step_elapsed.as_micros();
        if frame_us + step_us > DECODE_SLOW_THRESHOLD_US {
            warn!(
                frame_us = frame_us as u64,
                step_us = step_us as u64,
                "decode slow: frame+step above 15ms"
            );
        }
        self.prev_mu = prev_mu;
        self.out_db.apply(&mut out);
        Ok(out)
    }
}

impl Decoder for NativeGruDecoder {
    fn decode(&mut self, ambe: Option<&AmbeFrame>) -> Result<PcmFrame, VocoderError> {
        match self.window.push(ambe.and_then(received_row)) {
            Some(target) => self.render(&target),
            None => Ok(SILENCE_PCM),
        }
    }

    fn flush(&mut self) -> Result<Vec<PcmFrame>, VocoderError> {
        let targets = self.window.drain();
        targets.iter().map(|t| self.render(t)).collect()
    }

    fn reset(&mut self) {
        self.window.clear();
        self.envelope = GainEnvelope::default();
        self.prev_mu = MU_SILENCE;
        self.h.fill(0.0);
    }

    fn warm_cache(&mut self) {
        let _ = self.synthesize(&Window::default());
        self.reset();
    }

    fn set_gain(&mut self, out_db: dsp::dB) -> Result<(), VocoderError> {
        self.out_db = out_db;
        Ok(())
    }

    fn timing(&self) -> Option<DecoderTimingUs> {
        let f = self.frames_timed.max(1);
        Some(DecoderTimingUs {
            frames: self.frames_timed,
            frame_model_us: self.frame_ns / f / 1000,
            step_model_us: self.step_ns / f / 1000,
            step_stride: 1,
        })
    }
}

// -- Weight file loading helpers --

/// Decode 4 bytes as a little-endian f32.
fn le_f32(b: &[u8; 4]) -> f32 {
    f32::from_le_bytes(*b)
}

/// Load a [MU_CHANNELS × EMBED_DIM] lookup table from a raw f32 LE binary file.
fn load_embed(
    dir: &Path,
    name: &str,
) -> Result<Box<[[f32; EMBED_DIM]; MU_CHANNELS]>, VocoderError> {
    let path = dir.join(name);
    let bytes = std::fs::read(&path)
        .map_err(|e| VocoderError::Init(format!("read {}: {e}", path.display())))?;
    let expected = MU_CHANNELS * EMBED_DIM * 4;
    if bytes.len() != expected {
        return Err(VocoderError::Init(format!(
            "{}: expected {expected} bytes, got {}",
            name,
            bytes.len()
        )));
    }
    let mut mat = Box::new([[0f32; EMBED_DIM]; MU_CHANNELS]);
    for (row, row_bytes) in mat
        .iter_mut()
        .zip(bytes.as_chunks::<{ EMBED_DIM * 4 }>().0.iter())
    {
        for (v, chunk) in row.iter_mut().zip(row_bytes.as_chunks::<4>().0.iter()) {
            *v = le_f32(chunk);
        }
    }
    Ok(mat)
}

/// Read a [nrows × INPUT] weight file and split it into embed [nrows × EMBED_DIM]
/// and cond [nrows × COND_DIM] halves (columns 0..8 and 8..136 respectively).
/// Both halves are stored column-major for faer GEMV.
fn load_input_matrix_split(
    dir: &Path,
    name: &str,
    nrows: usize,
) -> Result<(Mat<f32>, Mat<f32>), VocoderError> {
    let path = dir.join(name);
    let bytes = std::fs::read(&path)
        .map_err(|e| VocoderError::Init(format!("read {}: {e}", path.display())))?;
    let expected = nrows * INPUT * 4;
    if bytes.len() != expected {
        return Err(VocoderError::Init(format!(
            "{}: expected {expected} bytes, got {}",
            name,
            bytes.len()
        )));
    }
    let floats: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(le_f32).collect();
    let embed = Mat::<f32>::from_fn(nrows, EMBED_DIM, |i, j| floats[i * INPUT + j]);
    let cond = Mat::<f32>::from_fn(nrows, COND_DIM, |i, j| floats[i * INPUT + EMBED_DIM + j]);
    Ok((embed, cond))
}

/// Load a [nrows × ncols] weight matrix from a row-major f32 LE binary file
/// into a column-major `faer::Mat<f32>`.  The layout conversion (not a
/// mathematical transpose) lets faer's GEMV kernel access columns contiguously.
fn load_matrix_faer(
    dir: &Path,
    name: &str,
    nrows: usize,
    ncols: usize,
) -> Result<Mat<f32>, VocoderError> {
    let path = dir.join(name);
    let bytes = std::fs::read(&path)
        .map_err(|e| VocoderError::Init(format!("read {}: {e}", path.display())))?;
    let expected = nrows * ncols * 4;
    if bytes.len() != expected {
        return Err(VocoderError::Init(format!(
            "{}: expected {expected} bytes, got {}",
            name,
            bytes.len()
        )));
    }
    let floats: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(le_f32).collect();
    let mat = Mat::<f32>::from_fn(nrows, ncols, |i, j| floats[i * ncols + j]);
    Ok(mat)
}

/// Load a bias vector of `len` f32 values from a raw f32 LE binary file.
fn load_bias(dir: &Path, name: &str, len: usize) -> Result<Box<[f32]>, VocoderError> {
    let path = dir.join(name);
    let bytes = std::fs::read(&path)
        .map_err(|e| VocoderError::Init(format!("read {}: {e}", path.display())))?;
    let expected = len * 4;
    if bytes.len() != expected {
        return Err(VocoderError::Init(format!(
            "{}: expected {expected} bytes, got {}",
            name,
            bytes.len()
        )));
    }
    let v: Box<[f32]> = bytes.as_chunks::<4>().0.iter().map(le_f32).collect();
    Ok(v)
}

/// Parse `meta.json` from the weights directory, validate fixed dimensions,
/// and return `(gru_hidden, dual_fc_hidden)` for runtime sizing.
pub(crate) fn read_meta(dir: &Path) -> Result<(usize, usize), VocoderError> {
    let path = dir.join("meta.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| VocoderError::Init(format!("read {}: {e}", path.display())))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| VocoderError::Init(format!("parse {}: {e}", path.display())))?;

    let read_usize = |key: &str| -> Result<usize, VocoderError> {
        v[key]
            .as_u64()
            .ok_or_else(|| VocoderError::Init(format!("meta.json: missing or non-integer '{key}'")))
            .map(|n| n as usize)
    };
    let check = |key: &str, expected: usize| -> Result<(), VocoderError> {
        let got = read_usize(key)?;
        if got != expected {
            return Err(VocoderError::Init(format!(
                "meta.json: {key}={got}, expected {expected}"
            )));
        }
        Ok(())
    };

    check("gru_input_size", INPUT)?;
    check("sample_embed_dim", EMBED_DIM)?;
    check("cond_dim", COND_DIM)?;
    check("mu_channels", MU_CHANNELS)?;
    check("mu_silence", usize::from(MU_SILENCE))?;
    check("samples_per_frame", PCM_SAMPLES)?;

    let hidden = read_usize("gru_hidden")?;
    let dual_fc_hidden = read_usize("dual_fc_hidden")?;

    Ok((hidden, dual_fc_hidden))
}

fn init_err(msg: String) -> VocoderError {
    VocoderError::Init(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ulaw_decode_silence_near_zero() {
        let s = ulaw_decode(MU_SILENCE);
        assert!(s.abs() < 10, "code {MU_SILENCE} decoded to {s}");
    }

    #[test]
    fn ulaw_decode_monotone() {
        // Higher codes should generally decode to more positive values.
        let samples: Vec<i16> = (0u8..=255).map(ulaw_decode).collect();
        for w in samples.windows(2) {
            assert!(w[1] >= w[0], "not monotone at {} -> {}", w[0], w[1]);
        }
    }

    /// Run `steps` GRU steps with constant `cond`, comparing native and ONNX
    /// outputs at each step.  Asserts native == ONNX; returns max hidden-state
    /// absolute error.
    fn run_step_loop(
        label: &str,
        step_plan: &TypedRunnableModel<TypedModel>,
        weights: &GruWeights,
        workspace: &mut GruWorkspace,
        cond: &[f32],
        steps: usize,
    ) -> f32 {
        let hidden = weights.hidden;
        let mut h_native = vec![0f32; hidden];
        let mut h_onnx = tract_ndarray::Array3::<f32>::zeros((1, 1, hidden));
        let mut prev_mu_native: u8 = MU_SILENCE;
        let mut prev_mu_onnx: i64 = i64::from(MU_SILENCE);
        let mut max_h_err = 0f32;

        precompute_cond(cond, weights, workspace);
        for step in 0..steps {
            let next_native = gru_step(prev_mu_native, &mut h_native, weights, workspace);

            let mu_t = tract_ndarray::arr1(&[prev_mu_onnx]).into_tensor();
            let cond_t = tract_ndarray::Array2::from_shape_vec((1, COND_DIM), cond.to_vec())
                .unwrap()
                .into_tensor();
            let h_t = h_onnx.clone().into_tensor();
            let out = step_plan
                .run(tvec![mu_t.into(), cond_t.into(), h_t.into()])
                .expect("onnx step");
            let mu_onnx_slice = out[0].as_slice::<i64>().expect("mu_out");
            let h_onnx_slice = out[1].as_slice::<f32>().expect("h_out");
            let next_onnx = mu_onnx_slice[0] as u8;
            h_onnx.as_slice_mut().unwrap().copy_from_slice(h_onnx_slice);

            assert_eq!(
                next_native, next_onnx,
                "{label} step {step}: native={next_native} onnx={next_onnx}"
            );

            let step_h_err = h_native
                .iter()
                .zip(h_onnx_slice.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0f32, f32::max);
            if step_h_err > max_h_err {
                max_h_err = step_h_err;
            }

            // Sync both paths to the same (h, prev_mu) before the next step so
            // floating-point h divergence doesn't compound across the AR chain.
            h_onnx.as_slice_mut().unwrap().copy_from_slice(&h_native);
            prev_mu_native = next_native;
            prev_mu_onnx = i64::from(next_native);
        }

        max_h_err
    }

    /// Run the zero-cond ONNX oracle against the native GRU for 500 steps.
    /// Returns false and prints a skip message if either path is absent.
    fn run_onnx_oracle(label: &str, step_model: &Path, weights_dir: &Path) -> bool {
        if !step_model.exists() || !weights_dir.exists() {
            eprintln!("{label}: fixtures absent; skipping");
            return false;
        }

        let weights = GruWeights::load(weights_dir).expect("load weights");
        let mut workspace = GruWorkspace::new(weights.hidden, weights.dual_fc_hidden);
        let step_plan = tract_onnx::onnx()
            .model_for_path(step_model)
            .expect("load step model")
            .into_optimized()
            .expect("optimize")
            .into_runnable()
            .expect("runnable");

        let cond = [0f32; COND_DIM];
        let max_h_err = run_step_loop(label, &step_plan, &weights, &mut workspace, &cond, 500);
        eprintln!("{label}: max h error over 500 steps: {max_h_err:.2e}");
        assert!(
            max_h_err < 1e-4,
            "{label}: max h error {max_h_err:.2e} exceeds 1e-4"
        );
        true
    }

    /// Parity oracle for h256 weights (nambe dev path; skips if absent).
    #[test]
    fn gru_step_matches_onnx_oracle_h256() {
        let nambe = std::path::Path::new("/home/ch/src/nambe/runs");
        run_onnx_oracle(
            "h256",
            &nambe.join("decoder-d4-split/decoder_step.onnx"),
            &nambe.join("decoder-d4-weights"),
        );
    }

    /// Decoder output lags input by the 2-frame lookahead; `flush`
    /// returns exactly the 2 frames still pending, then nothing.
    #[test]
    fn flush_returns_pending_lookahead_frames() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = manifest.join("../models/decoder-h128-v6-weights");
        let mut decoder =
            NativeGruDecoder::open(&dir.join("decoder_frame.onnx"), &dir, 0.0).expect("open");
        let decoded: Vec<PcmFrame> = crate::test_vectors::TEST_FRAMES[..5]
            .iter()
            .map(|f| decoder.decode(Some(f)).expect("decode"))
            .collect();
        assert!(decoded[..2].iter().all(|p| *p == SILENCE_PCM));
        assert_eq!(decoder.flush().expect("flush").len(), 2);
        assert!(decoder.flush().expect("second flush").is_empty());
    }

    /// Parity oracle for committed h128 weights (always runs).
    fn committed_onnx_oracle(bundle: &str) {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let weights_dir = manifest.join("../models").join(bundle);
        let step_model = weights_dir.join("decoder_step.onnx");
        assert!(
            run_onnx_oracle(bundle, &step_model, &weights_dir),
            "{bundle} oracle fixtures missing"
        );
    }

    #[test]
    fn gru_step_matches_onnx_oracle_h128() {
        committed_onnx_oracle("decoder-h128-v6-weights");
    }

    /// The shipped bundle.
    #[test]
    fn gru_step_matches_onnx_oracle_h128_v8() {
        committed_onnx_oracle("decoder-h128-v8-weights");
    }

    /// Long-run oracle with constant silence cond from the frame model.
    /// Reproduces the regime that causes triangle-wave output in roundtrip:
    /// bench120s.wav is all-silence so every frame uses the silence cond.
    /// Zero-cond oracle passes at 500 steps; this test catches limit cycles
    /// that emerge under constant non-zero cond over many frames (3200 steps
    /// = 20 frames * 160 steps/frame).
    #[test]
    fn gru_step_silence_cond_oracle_h128() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let weights_dir = manifest.join("../models/decoder-h128-v6-weights");
        let step_model = weights_dir.join("decoder_step.onnx");
        let frame_model_path = weights_dir.join("decoder_frame.onnx");
        if !step_model.exists() || !weights_dir.exists() || !frame_model_path.exists() {
            eprintln!("gru_step_silence_cond_oracle_h128: fixtures absent; skipping");
            return;
        }

        // Derive silence cond: run frame model with 5 silence VQ frames.
        let silence_vq: [i64; 9] = [124, 16, 1, 52, 4, 18, 14, 12, 1];
        let window: [[i64; 9]; 5] = [silence_vq; 5];
        let bits_tensor =
            tract_ndarray::Array3::from_shape_fn((1usize, 5, 9), |(_, i, j)| window[i][j])
                .into_tensor();
        let frame_plan = tract_onnx::onnx()
            .model_for_path(&frame_model_path)
            .expect("load frame model")
            .into_optimized()
            .expect("optimize")
            .into_runnable()
            .expect("runnable");
        let frame_out = frame_plan
            .run(tvec![bits_tensor.into()])
            .expect("frame inference");
        let cond_slice = frame_out[0].as_slice::<f32>().expect("cond output");
        assert_eq!(cond_slice.len(), COND_DIM);
        let mut silence_cond = [0f32; COND_DIM];
        silence_cond.copy_from_slice(cond_slice);
        eprintln!("silence_cond[:4] = {:?}", &silence_cond[..4]);

        let weights = GruWeights::load(&weights_dir).expect("load weights");
        let mut workspace = GruWorkspace::new(weights.hidden, weights.dual_fc_hidden);
        let step_plan = tract_onnx::onnx()
            .model_for_path(&step_model)
            .expect("load step model")
            .into_optimized()
            .expect("optimize")
            .into_runnable()
            .expect("runnable");

        let max_h_err = run_step_loop(
            "silence_cond h128",
            &step_plan,
            &weights,
            &mut workspace,
            &silence_cond,
            3200,
        );
        eprintln!("silence_cond oracle h128: max h error over 3200 steps: {max_h_err:.2e}");
        assert!(
            max_h_err < 1e-4,
            "silence_cond oracle h128: max h error {max_h_err:.2e} exceeds 1e-4"
        );
    }
}
