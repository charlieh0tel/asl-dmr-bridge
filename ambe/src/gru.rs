//! Native Rust GRU decoder: weights, one-step math, and the
//! `NativeGruDecoder` vocoder that replaces the ONNX step model with
//! this kernel while keeping the tract frame-conditioning model.
//!
//! Weight layout (all f32 LE, row-major on disk).  Dimensions that
//! vary with the model variant are written as `H` (gru_hidden from
//! meta.json); fixed dimensions are literal:
//!   sample_embed  [256,  8]
//!   W_ir/iz/in    [H, 136]  GRU input weights; split at load time into
//!                            embed-half [H, 8] (folded with sample_embed
//!                            into a per-code table) and cond-half
//!                            [H, 128] (applied once per frame).
//!   W_hr/hz/hn    [H,   H]  GRU hidden weights (r, z, n gates)
//!   b_ir/iz/in    [H]       GRU input biases
//!   b_hr/hz/hn    [H]       GRU hidden biases
//!   fc1_weight    [FC,  H]  dual-FC layer 1 weight (FC = dual_fc_hidden)
//!   fc1_bias      [FC]
//!   fc2_weight    [256, FC] dual-FC layer 2 weight (output always 256)
//!   fc2_bias      [256]

use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Arc;
use std::sync::LazyLock;
use std::time::Instant;

use pulp::Arch;
use pulp::Simd;
use pulp::WithSimd;

use tracing::info;
use tracing::warn;
use tract_onnx::prelude::Framework;
use tract_onnx::prelude::InferenceModelExt;
use tract_onnx::prelude::IntoRunnable;
use tract_onnx::prelude::IntoTensor;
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
// `voiced_flag` input for v8+ frame models.  nambe training defines it
// per target as `b0 < 120` (center frame not special;
// nambe/training/decoder_dataset.py), so speech targets -- the only
// ones that reach synthesis here -- always get 1.  In v8 the branch is
// inert anyway: `voiced_embed` and its `voiced_proj` columns are
// zero-initialized together (nambe/models/decoder.py) and never train.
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

/// Sample one index from `logits` (MU_CHANNELS long) with temperature
/// `t` via stable softmax + CDF.  One exp per logit, into a stack
/// buffer; no heap allocation.
#[cfg(feature = "neural")]
pub(crate) fn sample_logits(logits: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    debug_assert_eq!(logits.len(), MU_CHANNELS);
    let inv_t = 1.0 / temperature;
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut weights = [0f32; MU_CHANNELS];
    for (p, &v) in weights.iter_mut().zip(logits) {
        *p = exp((v - max) * inv_t);
    }
    let z: f32 = weights.iter().sum();
    let threshold = rng.next_f32() * z;
    let mut cdf = 0.0f32;
    for (i, &p) in weights.iter().enumerate() {
        cdf += p;
        if cdf >= threshold {
            return i;
        }
    }
    logits.len() - 1
}

/// GRU gates in PyTorch order; fused gate vectors and matrices stack
/// one `hidden`-sized block per gate in this order.
const GATES: usize = 3;

/// GRU and dual-FC weights, loaded from a flat-binary weight directory
/// and re-arranged for the step kernel.  `hidden` is read from
/// `meta.json` and may be 256, 128, or 96 depending on the model variant.
///
/// The three gates are fused: gate-stacked tensors hold r, z, n blocks
/// of `hidden` rows each, so one GEMV per step covers all gates.
pub(crate) struct GruWeights {
    /// GRU hidden dimension for this model variant.
    pub(crate) hidden: usize,
    /// Dual-FC hidden dimension (may differ from `hidden`).
    pub(crate) dual_fc_hidden: usize,
    /// [256, 3H] row-major: embed-half input weights applied to
    /// `sample_embed[mu]`, per µ-law code.  Replaces the per-step embed
    /// GEMVs with a row lookup.
    embed_proj: Box<[f32]>,
    /// [3H, 128] cond-half of the GRU input weights.
    w_ic: RowMajor,
    /// [3H] input biases with the r and z hidden biases folded in:
    /// b_ir + b_hr, b_iz + b_hz, b_in.  b_hn stays separate (it sits
    /// inside `r * (...)`).
    b_gate: Box<[f32]>,
    /// [3H, H] GRU hidden weights.
    w_h: RowMajor,
    /// [H] n-gate hidden bias.
    b_hn: Box<[f32]>,
    /// [FC, H] dual-FC layer 1; [256, FC] dual-FC layer 2.
    fc1_weight: RowMajor,
    fc1_bias: Box<[f32]>,
    /// fc2 output is always MU_CHANNELS=256 regardless of hidden size.
    fc2_weight: RowMajor,
    fc2_bias: Box<[f32]>,
}

impl GruWeights {
    pub(crate) fn load(dir: &Path) -> Result<Self, VocoderError> {
        let (hidden, dual_fc_hidden) = read_meta(dir)?;
        let w_i = ["W_ir.bin", "W_iz.bin", "W_in.bin"]
            .iter()
            .map(|name| load_f32s(dir, name, hidden * INPUT))
            .collect::<Result<Vec<_>, _>>()?;
        let w_h = ["W_hr.bin", "W_hz.bin", "W_hn.bin"]
            .iter()
            .map(|name| load_f32s(dir, name, hidden * hidden))
            .collect::<Result<Vec<_>, _>>()?;
        let b_i = ["b_ir.bin", "b_iz.bin", "b_in.bin"]
            .iter()
            .map(|name| load_f32s(dir, name, hidden))
            .collect::<Result<Vec<_>, _>>()?;
        let b_hr = load_f32s(dir, "b_hr.bin", hidden)?;
        let b_hz = load_f32s(dir, "b_hz.bin", hidden)?;
        let b_hn = load_f32s(dir, "b_hn.bin", hidden)?;
        let sample_embed = load_f32s(dir, "sample_embed.bin", MU_CHANNELS * EMBED_DIM)?;

        let gate_rows = GATES * hidden;
        // Element (row, col) of a gate-stacked row-major [3H, cols] source.
        let stacked = |m: &[Vec<f32>], cols: usize, row: usize, col: usize| {
            m[row / hidden][(row % hidden) * cols + col]
        };
        let embed_proj = sample_embed
            .as_chunks::<EMBED_DIM>()
            .0
            .iter()
            .flat_map(|e| {
                let w_i = &w_i;
                (0..gate_rows).map(move |row| {
                    e.iter()
                        .enumerate()
                        .map(|(j, &v)| stacked(w_i, INPUT, row, j) * v)
                        .sum::<f32>()
                })
            })
            .collect();
        let hidden_bias = [&b_hr[..], &b_hz[..]];
        let b_gate = (0..gate_rows)
            .map(|row| {
                let (gate, i) = (row / hidden, row % hidden);
                b_i[gate][i] + hidden_bias.get(gate).map_or(0.0, |b| b[i])
            })
            .collect();
        Ok(Self {
            hidden,
            dual_fc_hidden,
            embed_proj,
            w_ic: RowMajor::from_fn(gate_rows, COND_DIM, |row, j| {
                stacked(&w_i, INPUT, row, EMBED_DIM + j)
            })?,
            b_gate,
            w_h: RowMajor::from_fn(gate_rows, hidden, |row, j| stacked(&w_h, hidden, row, j))?,
            b_hn: b_hn.into_boxed_slice(),
            fc1_weight: load_matrix(dir, "fc1_weight.bin", dual_fc_hidden, hidden)?,
            fc1_bias: load_f32s(dir, "fc1_bias.bin", dual_fc_hidden)?.into_boxed_slice(),
            fc2_weight: load_matrix(dir, "fc2_weight.bin", MU_CHANNELS, dual_fc_hidden)?,
            fc2_bias: load_f32s(dir, "fc2_bias.bin", MU_CHANNELS)?.into_boxed_slice(),
        })
    }
}

/// Pre-allocated scratch buffers for the GRU frame decode pipeline.
/// `precompute_cond` fills `cond_gate` once per frame; `gru_step`
/// reuses the remaining slots for all 160 steps within the frame.
pub(crate) struct GruWorkspace {
    /// [3H] W_ic @ cond + b_gate for the current frame.
    cond_gate: Box<[f32]>,
    /// [3H] W_h @ h for the current step.
    hidden_gate: Box<[f32]>,
    /// [3H] gate pre-activations, then r and z activations in place.
    gate: Box<[f32]>,
    /// [FC] dual-FC layer 1 activations.
    a: Box<[f32]>,
    /// [256] output logits.
    logits: Box<[f32]>,
}

impl GruWorkspace {
    fn new(hidden: usize, dual_fc_hidden: usize) -> Self {
        let gates = || vec![0f32; GATES * hidden].into_boxed_slice();
        Self {
            cond_gate: gates(),
            hidden_gate: gates(),
            gate: gates(),
            a: vec![0f32; dual_fc_hidden].into_boxed_slice(),
            logits: vec![0f32; MU_CHANNELS].into_boxed_slice(),
        }
    }
}

/// Precompute the cond contributions (plus folded biases) to all three
/// GRU input gates.  Must be called once per frame before the
/// `gru_step` loop, whenever `cond` changes.
pub(crate) fn precompute_cond(cond: &[f32], w: &GruWeights, s: &mut GruWorkspace) {
    gemv(&w.w_ic, cond, &mut s.cond_gate);
    for (v, &b) in s.cond_gate.iter_mut().zip(w.b_gate.iter()) {
        *v += b;
    }
}

/// GRU + FC step: given the previous µ-law code and hidden state,
/// write the next code's logits to `s.logits` (pick with `argmax_mu`
/// or `sample_logits`).  `h` is updated in-place; `s` is a workspace
/// buffer (no heap allocation).  Caller must have called
/// `precompute_cond` for the current frame before entering the loop.
///
/// PyTorch GRU convention:
///   r = sigmoid(W_ir @ x + b_ir + W_hr @ h + b_hr)
///   z = sigmoid(W_iz @ x + b_iz + W_hz @ h + b_hz)
///   n = tanh(W_in @ x + b_in + r * (W_hn @ h + b_hn))
///   h' = (1 - z) * n + z * h
///   a  = tanh(fc1 @ h' + fc1_bias)
///   logits = fc2 @ a + fc2_bias
///
/// x = concat(embed[prev_mu], cond); the cond part (with biases) comes
/// from `precompute_cond`, the embed part from the `embed_proj` table.
pub(crate) fn gru_step(prev_mu: u8, h: &mut [f32], w: &GruWeights, s: &mut GruWorkspace) {
    let hidden = w.hidden;
    let gate_rows = GATES * hidden;
    let mu = usize::from(prev_mu);
    let embed_gate = &w.embed_proj[mu * gate_rows..(mu + 1) * gate_rows];

    gemv(&w.w_h, h, &mut s.hidden_gate);
    for ((g, &c), &e) in s.gate.iter_mut().zip(s.cond_gate.iter()).zip(embed_gate) {
        *g = c + e;
    }

    // r, z = sigmoid(x-part + h-part), in place.
    let (rz, n_x) = s.gate.split_at_mut(2 * hidden);
    let (rz_h, n_h) = s.hidden_gate.split_at(2 * hidden);
    for (g, &v) in rz.iter_mut().zip(rz_h) {
        *g = sigmoid(*g + v);
    }
    let (r, z) = rz.split_at(hidden);

    // n = tanh(x-part + r * (h-part + b_hn)); h' = (1 - z) * n + z * h
    let n_in = n_x.iter().zip(n_h).zip(r).zip(w.b_hn.iter());
    for ((h_i, &z_i), (((&x, &hn), &r_i), &b)) in h.iter_mut().zip(z).zip(n_in) {
        let n = tanh(x + r_i * (hn + b));
        *h_i = (1.0 - z_i) * n + z_i * *h_i;
    }

    // dual FC: a = tanh(fc1 @ h' + fc1_bias)
    gemv(&w.fc1_weight, h, &mut s.a);
    for (v, &b) in s.a.iter_mut().zip(w.fc1_bias.iter()) {
        *v = tanh(*v + b);
    }

    // logits = fc2 @ a + fc2_bias
    gemv(&w.fc2_weight, &s.a, &mut s.logits);
    for (v, &b) in s.logits.iter_mut().zip(w.fc2_bias.iter()) {
        *v += b;
    }
}

/// Greedy next µ-law code: the first maximal logit, ties going to
/// MU_SILENCE.
fn argmax_mu(logits: &[f32]) -> u8 {
    let mut best_i = usize::from(MU_SILENCE);
    let mut best_v = logits[best_i];
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u8
}

/// Rows `gemv` computes together, so each `x` chunk load feeds several
/// rows and the FMA chains are independent.
const ROW_BLOCK: usize = 8;

/// Row-major [rows, cols] weight matrix for `gemv`.  `rows` is a
/// multiple of `ROW_BLOCK` (checked at load).
struct RowMajor {
    cols: usize,
    data: Box<[f32]>,
}

impl RowMajor {
    fn from_fn(
        rows: usize,
        cols: usize,
        f: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, VocoderError> {
        if !rows.is_multiple_of(ROW_BLOCK) {
            return Err(VocoderError::Init(format!(
                "weight shape [{rows}, {cols}]: rows must be a multiple of {ROW_BLOCK}"
            )));
        }
        let data = (0..rows)
            .flat_map(|i| (0..cols).map(move |j| (i, j)))
            .map(|(i, j)| f(i, j))
            .collect();
        Ok(Self { cols, data })
    }
}

/// Matrix-vector product: out = W * x.  Hand-written on pulp (runtime
/// SIMD dispatch: AVX2+FMA on x86-64, NEON on aarch64); row blocking
/// beats a general matmul at these small sizes.
fn gemv(w: &RowMajor, x: &[f32], out: &mut [f32]) {
    Arch::new().dispatch(Gemv { w, x, out });
}

/// `gemv` arguments, as a `pulp` SIMD kernel.
struct Gemv<'a> {
    w: &'a RowMajor,
    x: &'a [f32],
    out: &'a mut [f32],
}

impl WithSimd for Gemv<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self { w, x, out } = self;
        debug_assert_eq!(x.len(), w.cols);
        let (x_head, x_tail) = S::as_simd_f32s(x);
        for (block, out) in w
            .data
            .chunks_exact(w.cols * ROW_BLOCK)
            .zip(out.as_chunks_mut::<ROW_BLOCK>().0)
        {
            let rows: [&[f32]; ROW_BLOCK] =
                std::array::from_fn(|r| &block[r * w.cols..(r + 1) * w.cols]);
            let heads = rows.map(|row| S::as_simd_f32s(row).0);
            let mut acc = [simd.splat_f32s(0.0); ROW_BLOCK];
            for (c, &xc) in x_head.iter().enumerate() {
                for (a, head) in acc.iter_mut().zip(&heads) {
                    *a = simd.mul_add_f32s(head[c], xc, *a);
                }
            }
            for ((o, a), row) in out.iter_mut().zip(acc).zip(rows) {
                let tail = &row[row.len() - x_tail.len()..];
                *o = simd.reduce_sum_f32s(a)
                    + tail
                        .iter()
                        .zip(x_tail)
                        .map(|(&wv, &xv)| wv * xv)
                        .sum::<f32>();
            }
        }
    }
}

// `exp` constants (Cephes `expf`): ln 2 split hi + lo for exact range
// reduction, and the input range whose result stays a normal f32.
const LN2_HI: f32 = 0.693_359_4;
const LN2_LO: f32 = -2.121_944_4e-4;
const EXP_MIN: f32 = -87.0;
const EXP_MAX: f32 = 88.0;
/// 1.5 * 2^23: adding then subtracting it rounds an f32 to the nearest
/// integer, and the sum's low mantissa bits hold that integer.
const ROUND_MAGIC: f32 = 12_582_912.0;
/// Cephes `expf` polynomial P, e^r ~= 1 + r + r^2 P(r) over
/// |r| <= ln2/2; highest degree first.
const EXP_POLY: [f32; 6] = [
    1.987_569_1e-4,
    1.398_199_9e-3,
    8.333_452e-3,
    4.166_579_6e-2,
    1.666_666_5e-1,
    0.5,
];
/// IEEE 754 single: exponent bias and mantissa width.
const F32_EXP_BIAS: u32 = 127;
const F32_MANTISSA_BITS: u32 = 23;

/// e^x within a few ulp (Cephes `expf`), for x clamped to
/// [EXP_MIN, EXP_MAX].  Branch-free and libm-free, so the step's
/// activation loops autovectorize (NEON on aarch64).
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(EXP_MIN, EXP_MAX);
    let t = x * std::f32::consts::LOG2_E + ROUND_MAGIC;
    let n = t - ROUND_MAGIC;
    let r = x - n * LN2_HI - n * LN2_LO;
    let p = EXP_POLY.iter().fold(0.0, |p, &c| p * r + c);
    // 2^n from n's bits in t; wrapping keeps negative n's low bits.
    let n_bits = t.to_bits().wrapping_sub(ROUND_MAGIC.to_bits());
    let pow2_n = f32::from_bits(n_bits.wrapping_add(F32_EXP_BIAS) << F32_MANTISSA_BITS);
    (p * r * r + r + 1.0) * pow2_n
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// tanh via `exp`; absolute error ~1e-7 (relative error grows near 0,
/// which the GRU's absolute tolerances don't see).
#[inline(always)]
fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (exp(2.0 * x) + 1.0)
}

/// Return a silence PCM frame with output gain applied.
pub(crate) fn silence_pcm(out_db: dsp::dB) -> PcmFrame {
    let mut out = [0i16; PCM_SAMPLES];
    out_db.apply(&mut out);
    out
}

/// µ-law decode: 8-bit code 0..=255 → i16 PCM, by table lookup.
pub(crate) fn ulaw_decode(mu: u8) -> i16 {
    ULAW_PCM[usize::from(mu)]
}

/// `ulaw_expand` for every µ-law code.
static ULAW_PCM: LazyLock<[i16; MU_CHANNELS]> =
    LazyLock::new(|| std::array::from_fn(|mu| ulaw_expand(mu as u8)));

/// µ-law expansion: 8-bit code 0..=255 → f32 PCM in [-1, 1], then
/// scaled to i16 range.
fn ulaw_expand(mu: u8) -> i16 {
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
    frame_plan: Arc<TypedRunnableModel>,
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
            .try_as_plain_ram()
            .and_then(|v| v.as_slice::<f32>())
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
            gru_step(prev_mu, &mut self.h, &self.weights, &mut self.scratch);
            let next_mu = if use_sampling {
                sample_logits(&self.scratch.logits, self.sample_temperature, &mut self.rng) as u8
            } else {
                argmax_mu(&self.scratch.logits)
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

/// Load `len` f32 values from a raw f32 LE binary file.
fn load_f32s(dir: &Path, name: &str, len: usize) -> Result<Vec<f32>, VocoderError> {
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
    Ok(bytes.as_chunks::<4>().0.iter().map(le_f32).collect())
}

/// Load a [nrows × ncols] row-major weight matrix.
fn load_matrix(
    dir: &Path,
    name: &str,
    nrows: usize,
    ncols: usize,
) -> Result<RowMajor, VocoderError> {
    let floats = load_f32s(dir, name, nrows * ncols)?;
    RowMajor::from_fn(nrows, ncols, |i, j| floats[i * ncols + j])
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

    /// Max abs error of `f` vs `reference` on a grid over [lo, hi],
    /// relative to max(1, |reference|).
    fn approx_err(f: fn(f32) -> f32, reference: fn(f32) -> f32, lo: f32, hi: f32) -> f32 {
        const POINTS: u16 = 20_000;
        (0..=POINTS)
            .map(|i| lo + (hi - lo) * f32::from(i) / f32::from(POINTS))
            .map(|x| (f(x) - reference(x)).abs() / reference(x).abs().max(1.0))
            .fold(0.0, f32::max)
    }

    #[test]
    fn activations_match_libm() {
        let exp_err = approx_err(exp, f32::exp, EXP_MIN, EXP_MAX);
        let sigmoid_err = approx_err(sigmoid, |x| 1.0 / (1.0 + (-x).exp()), -30.0, 30.0);
        let tanh_err = approx_err(tanh, f32::tanh, -20.0, 20.0);
        eprintln!("exp {exp_err:.1e} sigmoid {sigmoid_err:.1e} tanh {tanh_err:.1e}");
        assert!(exp_err < 1e-6, "exp error {exp_err:.1e}");
        assert!(sigmoid_err < 1e-6, "sigmoid error {sigmoid_err:.1e}");
        assert!(tanh_err < 1e-6, "tanh error {tanh_err:.1e}");
        assert_eq!(exp(-1000.0), exp(EXP_MIN));
        assert_eq!(tanh(1000.0), 1.0);
        assert_eq!(tanh(-1000.0), -1.0);
    }

    /// Run `steps` GRU steps with constant `cond`, comparing native and ONNX
    /// outputs at each step.  Asserts native == ONNX; returns max hidden-state
    /// absolute error.
    fn run_step_loop(
        label: &str,
        step_plan: &Arc<TypedRunnableModel>,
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
            gru_step(prev_mu_native, &mut h_native, weights, workspace);
            let next_native = argmax_mu(&workspace.logits);

            let mu_t = tract_ndarray::arr1(&[prev_mu_onnx]).into_tensor();
            let cond_t = tract_ndarray::Array2::from_shape_vec((1, COND_DIM), cond.to_vec())
                .unwrap()
                .into_tensor();
            let h_t = h_onnx.clone().into_tensor();
            let out = step_plan
                .run(tvec![mu_t.into(), cond_t.into(), h_t.into()])
                .expect("onnx step");
            let mu_onnx_slice = out[0]
                .try_as_plain_ram()
                .and_then(|v| v.as_slice::<i64>())
                .expect("mu_out");
            let h_onnx_slice = out[1]
                .try_as_plain_ram()
                .and_then(|v| v.as_slice::<f32>())
                .expect("h_out");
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
        let cond_slice = frame_out[0]
            .try_as_plain_ram()
            .and_then(|v| v.as_slice::<f32>())
            .expect("cond output");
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
