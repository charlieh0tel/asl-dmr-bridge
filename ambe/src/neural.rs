//! Neural-vocoder backend.  Encode runs PCM through a tract-loaded
//! ONNX model whose 9 categorical heads (`b0_logits`..`b8_logits`)
//! argmax to VQ indices; the harness scatters them into mbelib
//! `ambe_d[]` order, permutes to chip order, and channel-encodes
//! via `crate::voice_channel`.
//!
//! Also hosts the ONNX split frame+step neural decoder and the
//! context window it shares with `crate::gru::NativeGruDecoder`.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use tracing::debug;
use tracing::info;
use tract_onnx::pb;
use tract_onnx::prelude::Framework;
use tract_onnx::prelude::InferenceModelExt;
use tract_onnx::prelude::IntoRunnable;
use tract_onnx::prelude::IntoTensor;
use tract_onnx::prelude::TValue;
use tract_onnx::prelude::Tensor;
use tract_onnx::prelude::TypedRunnableModel;
use tract_onnx::prelude::TypedSimpleState;
use tract_onnx::prelude::tract_ndarray;
use tract_onnx::prelude::tvec;

use crate::Decoder;
use crate::DecoderTimingUs;
use crate::Encoder;
use crate::VocoderError;
use crate::VqRow;
use crate::gru::B0_ERASURE;
use crate::gru::B0_SILENCE;
use crate::gru::B0_SPECIAL_MIN;
use crate::gru::COND_DIM;
use crate::gru::SPEECH_VOICED_FLAG;
use crate::gru::read_meta;
use crate::gru::silence_pcm;
use crate::gru::ulaw_decode;
use crate::voice_channel::RAW_BYTES;
use dmr_types::AmbeFrame;
use dmr_types::PCM_SAMPLES;
use dmr_types::PcmFrame;

/// Field layout name carried in ONNX metadata (`nambe.layout`).
const LAYOUT_DMR_3600X2450: &str = "DMR_3600X2450";

/// One AMBE+2 categorical field as the model emits it: a single VQ
/// index (one of `vq_size` codes) that scatters into specific
/// `ambe_d[]` positions, MSB-first.
pub(crate) struct Field {
    pub(crate) name: &'static str,
    pub(crate) bits: u8,
    pub(crate) vq_size: u16,
    pub(crate) ambe_d: &'static [u8],
}

/// DMR / P25 half-rate field layout.  Source of truth:
/// `nambe/field_layout.py::FIELDS_DMR_3600X2450`.  Stable since
/// project inception.  Total bits across all nine fields = 49.
pub(crate) const FIELDS_DMR_3600X2450: &[Field] = &[
    Field {
        name: "b0",
        bits: 7,
        vq_size: 128,
        ambe_d: &[0, 1, 2, 3, 37, 38, 39],
    },
    Field {
        name: "b1",
        bits: 5,
        vq_size: 32,
        ambe_d: &[4, 5, 6, 7, 35],
    },
    Field {
        name: "b2",
        bits: 5,
        vq_size: 32,
        ambe_d: &[8, 9, 10, 11, 36],
    },
    Field {
        name: "b3",
        bits: 9,
        vq_size: 512,
        ambe_d: &[12, 13, 14, 15, 16, 17, 18, 19, 40],
    },
    Field {
        name: "b4",
        bits: 7,
        vq_size: 128,
        ambe_d: &[20, 21, 22, 23, 41, 42, 43],
    },
    Field {
        name: "b5",
        bits: 5,
        vq_size: 32,
        ambe_d: &[24, 25, 26, 27, 44],
    },
    Field {
        name: "b6",
        bits: 4,
        vq_size: 16,
        ambe_d: &[28, 29, 30, 45],
    },
    Field {
        name: "b7",
        bits: 4,
        vq_size: 16,
        ambe_d: &[31, 32, 33, 46],
    },
    Field {
        name: "b8",
        bits: 3,
        vq_size: 8,
        ambe_d: &[34, 47, 48],
    },
];

/// Metadata read from the ONNX file at load time -- never hardcoded
/// in Rust, so retraining / context-window changes / mel-parameter
/// changes are swap-the-onnx events.
pub(crate) struct NeuralMeta {
    pub(crate) layout: String,
    pub(crate) pcm_input_samples: usize,
    pub(crate) context_frames: usize,
    pub(crate) context_lookahead: usize,
    pub(crate) harness_lookback_samples: usize,
}

pub(crate) struct NeuralEncoder {
    plan: Arc<TypedRunnableModel>,
    meta: NeuralMeta,
    /// Buffer cap = warm-up threshold.  Once `samples` first
    /// fills to this length, every subsequent call produces real
    /// bits; the model's input slice is the oldest
    /// `pcm_input_samples` of `samples`.
    buffer_cap: usize,
    samples: VecDeque<i16>,
    /// Pre-allocated scratch for PCM -> f32 conversion.  Filled
    /// in-place each call; cloned into the tensor (tract takes
    /// ownership of the tensor allocation, so the clone is unavoidable
    /// in safe Rust).
    input_scratch: Box<[f32]>,
    /// Pre-encode gain applied to PCM before it lands in `samples`.
    in_db: dsp::dB,
    /// True when the loaded model requires a `prev_indices [1,9] int64`
    /// second input (temporal prior conditioning, aug-63+).
    requires_prev_indices: bool,
    /// Previous frame's VQ argmax, fed back as the prior.  Reset to zeros
    /// on stream discontinuity.  Unused when `requires_prev_indices` is false.
    prev_indices: VqRow,
}

impl NeuralEncoder {
    pub(crate) fn open(model_path: &Path) -> Result<Self, VocoderError> {
        let onnx = tract_onnx::onnx();
        let proto = onnx
            .proto_model_for_path(model_path)
            .map_err(|e| init_err(format!("load {}: {e}", model_path.display())))?;
        let meta = parse_metadata(&proto)?;

        let model = onnx
            .parse(&proto, None)
            .map_err(|e| init_err(format!("parse {}: {e}", model_path.display())))?
            .model;
        debug!(path = %model_path.display(), "into_typed");
        let typed = model
            .into_typed()
            .map_err(|e| init_err(format!("into_typed: {e}")))?;
        debug!(path = %model_path.display(), "into_optimized");
        let optimized = typed
            .into_optimized()
            .map_err(|e| init_err(format!("optimize: {e}")))?;
        debug!(path = %model_path.display(), "into_runnable");
        let plan = optimized
            .into_runnable()
            .map_err(|e| init_err(format!("into_runnable: {e}")))?;

        validate_output_names(&proto)?;
        let requires_prev_indices = proto
            .graph
            .as_ref()
            .map(|g| g.input.iter().any(|i| i.name == "prev_indices"))
            .unwrap_or(false);
        let buffer_cap = derive_buffer_cap(&meta);

        info!(
            path = %model_path.display(),
            layout = %meta.layout,
            pcm_input_samples = meta.pcm_input_samples,
            context_frames = meta.context_frames,
            context_lookahead = meta.context_lookahead,
            harness_lookback_samples = meta.harness_lookback_samples,
            buffer_cap,
            requires_prev_indices,
            "neural model loaded",
        );

        let pcm_input_samples = meta.pcm_input_samples;
        Ok(Self {
            plan,
            meta,
            buffer_cap,
            samples: VecDeque::with_capacity(buffer_cap),
            input_scratch: vec![0.0f32; pcm_input_samples].into_boxed_slice(),
            in_db: dsp::dB::UNITY,
            requires_prev_indices,
            prev_indices: VqRow::default(),
        })
    }

    /// Run inference on the current buffer slice and argmax each of
    /// the 9 logit heads.  Output order matches FIELDS_DMR_3600X2450
    /// (validated at load).
    fn run_inference(&mut self) -> Result<VqRow, VocoderError> {
        debug!("run_inference");
        let n = self.meta.pcm_input_samples;
        for (dst, &src) in self.input_scratch.iter_mut().zip(self.samples.iter()) {
            *dst = f32::from(src) / 32768.0;
        }
        // to_vec() is unavoidable: tract takes tensor ownership.
        let pcm_tensor = tract_ndarray::Array2::from_shape_vec((1, n), self.input_scratch.to_vec())
            .expect("input_scratch length matches pcm_input_samples by construction")
            .into_tensor();
        let outputs = if self.requires_prev_indices {
            let prior: Vec<i64> = self.prev_indices.iter().map(|&v| i64::from(v)).collect();
            let prior_tensor = tract_ndarray::Array2::from_shape_vec((1, prior.len()), prior)
                .expect("prior is one row by construction")
                .into_tensor();
            self.plan
                .run(tvec!(pcm_tensor.into(), prior_tensor.into()))
                .map_err(|e| VocoderError::Encode(format!("inference: {e}")))?
        } else {
            self.plan
                .run(tvec!(pcm_tensor.into()))
                .map_err(|e| VocoderError::Encode(format!("inference: {e}")))?
        };

        let mut vq = VqRow::default();
        for (field_idx, field) in FIELDS_DMR_3600X2450.iter().enumerate() {
            let logits = outputs[field_idx]
                .try_as_plain_ram()
                .and_then(|v| v.as_slice::<f32>())
                .map_err(|e| VocoderError::Encode(format!("{}: {e}", field.name)))?;
            if logits.len() != usize::from(field.vq_size) {
                return Err(VocoderError::Encode(format!(
                    "{}: logits len {} != vq_size {}",
                    field.name,
                    logits.len(),
                    field.vq_size,
                )));
            }
            vq[field_idx] = masked_argmax(logits, |idx| encoder_may_emit(field_idx, idx));
        }
        if self.requires_prev_indices {
            self.prev_indices = vq;
        }
        Ok(vq)
    }

    fn encode_real_frame(&mut self) -> Result<AmbeFrame, VocoderError> {
        let vq = self.run_inference()?;
        let mut ambe_d = [0u8; 49];
        for (field_idx, field) in FIELDS_DMR_3600X2450.iter().enumerate() {
            let value = vq[field_idx];
            for (i, &pos) in field.ambe_d.iter().enumerate() {
                let bit_pos = field.bits - 1 - i as u8;
                ambe_d[pos as usize] = ((value >> bit_pos) & 1) as u8;
            }
        }
        Ok(crate::voice_channel::encode_from_ambe_d(&ambe_d))
    }

    /// Snapshot of the model-input slice (oldest `pcm_input_samples`
    /// of the streaming buffer).  Empty until warm-up.
    pub(crate) fn current_input_slice(&self) -> Vec<i16> {
        if self.samples.len() < self.buffer_cap {
            return Vec::new();
        }
        self.samples
            .iter()
            .take(self.meta.pcm_input_samples)
            .copied()
            .collect()
    }

    /// Streaming-encoder wrapper that returns the per-frame VQ
    /// indices instead of channel-coded bytes.  `Ok(None)` until the
    /// warm-up window is filled, then `Ok(Some(vq))` per frame.
    pub(crate) fn encode_vq(&mut self, pcm: &PcmFrame) -> Result<Option<VqRow>, VocoderError> {
        self.samples.extend(pcm.iter().copied());
        while self.samples.len() > self.buffer_cap {
            self.samples.pop_front();
        }
        if self.samples.len() < self.buffer_cap {
            return Ok(None);
        }
        Ok(Some(self.run_inference()?))
    }
}

impl Encoder for NeuralEncoder {
    fn encode(&mut self, pcm: &PcmFrame) -> Result<AmbeFrame, VocoderError> {
        let mut scaled = *pcm;
        self.in_db.apply(&mut scaled);
        self.samples.extend(scaled.iter().copied());
        while self.samples.len() > self.buffer_cap {
            self.samples.pop_front();
        }
        if self.samples.len() < self.buffer_cap {
            return Ok(*crate::SILENCE_FRAME);
        }
        self.encode_real_frame()
    }

    /// Output lags input by `context_lookahead` frames; push that
    /// many silence frames through to emit the tail.
    fn flush(&mut self) -> Result<Vec<AmbeFrame>, VocoderError> {
        (0..self.meta.context_lookahead)
            .map(|_| self.encode(&SILENCE_PCM))
            .collect()
    }

    fn reset(&mut self) {
        // Pre-fill with silence instead of clearing so the first encode()
        // call produces real AMBE immediately.  An empty buffer causes 7
        // frames (~140 ms) of silence-sentinel output; when the downstream
        // decoder has stale state (dynarmic reset is a no-op), those sentinels
        // replay the previous call's audio.  Silence past-context is neutral
        // and the model adapts within a frame or two.
        self.samples.clear();
        self.samples
            .extend(std::iter::repeat_n(0i16, self.buffer_cap));
        self.prev_indices = VqRow::default();
    }

    fn set_gain(&mut self, in_db: dsp::dB) -> Result<(), VocoderError> {
        self.in_db = in_db;
        Ok(())
    }
}

pub(crate) const SILENCE_PCM: PcmFrame = [0i16; PCM_SAMPLES];

/// Index of the b0 (pitch / special-frame code) field.
const B0_FIELD: usize = 0;

/// Whether the encoder may emit VQ index `idx` for field `field_idx`.
/// Special b0 codes are masked -- receivers mute on erasure codes and
/// play tones on tone codes -- except `B0_SILENCE`, which the model
/// legitimately emits for silent input (124 appears in every
/// parity fixture's expected output; no other special code does).
fn encoder_may_emit(field_idx: usize, idx: u16) -> bool {
    field_idx != B0_FIELD || idx < B0_SPECIAL_MIN || idx == B0_SILENCE
}

/// Index of the largest of `logits` among the indices `allowed`
/// (first wins on ties); 0 if none is allowed.
fn masked_argmax(logits: &[f32], allowed: impl Fn(u16) -> bool) -> u16 {
    let mut best_idx: u16 = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        let idx = idx as u16;
        if v > best_val && allowed(idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

/// Convert one channel-coded AMBE frame to the 9 VQ field indices the
/// decoder model expects.  Inverts `encode_real_frame`'s scatter step.
/// Golay-corrected, but ignores the FEC verdict; see `received_row`.
pub(crate) fn frame_to_vq(frame: &AmbeFrame) -> VqRow {
    chip_bits_to_vq(&crate::voice_channel::channel_decode(frame))
}

/// `frame_to_vq` for a received frame: `None` when FEC flags it as
/// an erasure (too many bit errors to trust).
pub(crate) fn received_row(frame: &AmbeFrame) -> Option<VqRow> {
    let decoded = crate::voice_channel::channel_decode_checked(frame);
    (!decoded.is_erasure()).then(|| chip_bits_to_vq(&decoded.raw()))
}

/// Gather the 9 VQ field indices from 49 chip-order source bits.
fn chip_bits_to_vq(chip: &[u8; RAW_BYTES]) -> VqRow {
    let mbelib = crate::voice_channel::permute_chip_to_mbelib(chip);
    let ambe_d = crate::voice_channel::unpack_msb_first(&mbelib);
    let mut vq = VqRow::default();
    for (j, field) in FIELDS_DMR_3600X2450.iter().enumerate() {
        let mut v: u16 = 0;
        for (i, &pos) in field.ambe_d.iter().enumerate() {
            v |= u16::from(ambe_d[pos as usize]) << (field.bits - 1 - i as u8);
        }
        vq[j] = v;
    }
    vq
}

/// Frames of left and of right context around the decoder's target.
const CONTEXT_SIDE: usize = 2;

/// Consecutive lost frames concealed by repeating the last good row
/// before muting.  mbelib's limit: `mbe_processAmbe2450Dataf`
/// synthesizes while `repeat <= 3`, then outputs silence.
const MAX_REPEATS: u8 = 3;

/// Samples over which output gain moves to a new frame's gain (5 ms
/// at 8 kHz): long enough not to click, short enough to keep onsets.
const GAIN_RAMP_SAMPLES: usize = 40;

/// Full output gain: a received speech frame.
const UNITY_GAIN: f32 = 1.0;
/// No output: a special or muted frame.
const MUTE_GAIN: f32 = 0.0;

/// What `SILENCE_FRAME` decodes to: b0 = silence, other fields 0.
pub(crate) const SILENCE_ROW: VqRow = [B0_SILENCE, 0, 0, 0, 0, 0, 0, 0, 0];

/// Decoder model input: 2 past rows, the target, 2 future rows.
pub(crate) type Window = [VqRow; 2 * CONTEXT_SIDE + 1];

/// Output gain of the `n`-th consecutive repeat (1..=MAX_REPEATS):
/// steps down linearly toward the mute that follows.
fn repeat_gain(n: u8) -> f32 {
    UNITY_GAIN - f32::from(n) / f32::from(MAX_REPEATS + 1)
}

/// One queued row and the output gain to render it at.
#[derive(Debug, Clone, Copy)]
struct Slot {
    row: VqRow,
    gain: f32,
}

impl Slot {
    /// Special rows (silence, tone) always render muted.
    fn new(row: VqRow, gain: f32) -> Self {
        let gain = if row[0] >= B0_SPECIAL_MIN {
            MUTE_GAIN
        } else {
            gain
        };
        Self { row, gain }
    }
}

/// The next frame to decode: its model input window and output gain.
#[derive(Debug, PartialEq)]
pub(crate) struct Target {
    pub(crate) window: Window,
    pub(crate) gain: f32,
}

/// Sliding 5-frame symmetric context window shared by the neural
/// decoders, with frame-loss concealment.  Targets lag input by
/// `CONTEXT_SIDE` frames; the left edge of a stream replicates the
/// target.
#[derive(Default)]
pub(crate) struct ContextWindow {
    /// Received rows not yet decoded; the front is the next target.
    pending: VecDeque<Slot>,
    /// Up to `CONTEXT_SIDE` most recently decoded rows, oldest first.
    history: VecDeque<VqRow>,
    /// Last row received intact; repeated to conceal losses.
    last_good: Option<VqRow>,
    /// Consecutive lost rows so far.
    repeats: u8,
}

impl ContextWindow {
    /// Queue a received row (`None`: lost, or a FEC erasure); return
    /// the next target once its right context has arrived.
    pub(crate) fn push(&mut self, row: Option<VqRow>) -> Option<Target> {
        let slot = self.conceal(row);
        self.pending.push_back(slot);
        (self.pending.len() > CONTEXT_SIDE).then(|| self.advance())
    }

    /// End of stream: targets for every still-pending row, right
    /// context padded with silence.  Leaves the window empty.
    pub(crate) fn drain(&mut self) -> Vec<Target> {
        let targets = self.pending.len();
        self.pending.extend(std::iter::repeat_n(
            Slot::new(SILENCE_ROW, MUTE_GAIN),
            CONTEXT_SIDE,
        ));
        let drained = (0..targets).map(|_| self.advance()).collect();
        self.clear();
        drained
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Stand in for a lost row: repeat the last good row at falling
    /// gain for up to `MAX_REPEATS` frames, then mute with the
    /// silence row.  An explicit erasure code (b0 120-123) counts as
    /// lost.
    fn conceal(&mut self, row: Option<VqRow>) -> Slot {
        if let Some(row) = row.filter(|r| !B0_ERASURE.contains(&r[0])) {
            self.last_good = Some(row);
            self.repeats = 0;
            return Slot::new(row, UNITY_GAIN);
        }
        self.repeats = self.repeats.saturating_add(1);
        match self.last_good {
            Some(row) if self.repeats <= MAX_REPEATS => Slot::new(row, repeat_gain(self.repeats)),
            _ => Slot::new(SILENCE_ROW, MUTE_GAIN),
        }
    }

    fn advance(&mut self) -> Target {
        let target = self.pending.pop_front().expect("caller checked pending");
        let past_m2 = self.history.front().copied().unwrap_or(target.row);
        let past_m1 = self.history.back().copied().unwrap_or(target.row);
        let window = [
            past_m2,
            past_m1,
            target.row,
            self.pending[0].row,
            self.pending[1].row,
        ];
        self.history.push_back(target.row);
        if self.history.len() > CONTEXT_SIDE {
            self.history.pop_front();
        }
        Target {
            window,
            gain: target.gain,
        }
    }
}

/// Output gain across one frame: linear from `from` to `to` over the
/// first `GAIN_RAMP_SAMPLES`, then held at `to`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Ramp {
    from: f32,
    to: f32,
}

impl Ramp {
    pub(crate) fn apply(self, pcm: &mut PcmFrame) {
        if self.from == UNITY_GAIN && self.to == UNITY_GAIN {
            return;
        }
        for (i, s) in pcm.iter_mut().enumerate() {
            let t = ((i + 1) as f32 / GAIN_RAMP_SAMPLES as f32).min(1.0);
            let gain = self.from + (self.to - self.from) * t;
            *s = (f32::from(*s) * gain).round() as i16;
        }
    }
}

/// Output gain across frames, so concealment fades, mutes and
/// special frames ramp instead of switching hard (clicks).
#[derive(Default)]
pub(crate) struct GainEnvelope {
    /// Gain at the end of the last frame rendered; starts muted so a
    /// stream ramps in.
    gain: f32,
    /// Window of the last target synthesized; synthesized once more
    /// to fade out when a muted target follows sound.
    last_window: Option<Window>,
}

impl GainEnvelope {
    /// The window to synthesize for `target` and the ramp to apply to
    /// it, or `None` when the output is silent.
    pub(crate) fn plan(&mut self, target: &Target) -> Option<(Window, Ramp)> {
        let ramp = Ramp {
            from: self.gain,
            to: target.gain,
        };
        self.gain = target.gain;
        if target.gain > MUTE_GAIN {
            self.last_window = Some(target.window);
            return Some((target.window, ramp));
        }
        if ramp.from > MUTE_GAIN {
            return self.last_window.map(|window| (window, ramp));
        }
        None
    }
}

/// `window` as the frame model's `bits_window [1, 5, 9] int64` input.
pub(crate) fn window_tensor(window: &Window) -> Tensor {
    tract_ndarray::Array3::from_shape_fn((1, window.len(), window[0].len()), |(_, i, j)| {
        i64::from(window[i][j])
    })
    .into_tensor()
}

/// Run the step model once with silence inputs and return the number of
/// µ-law samples it produces per call (1 for step-1, 16 for step-16, etc.).
fn probe_step_stride(
    plan: &Arc<TypedRunnableModel>,
    mu_silence: i64,
    hidden: usize,
) -> Result<usize, VocoderError> {
    let mu = tract_ndarray::arr1(&[mu_silence]).into_tensor();
    let cond = tract_ndarray::Array2::<f32>::zeros((1, COND_DIM)).into_tensor();
    let h = tract_ndarray::Array3::<f32>::zeros((1, 1, hidden)).into_tensor();
    let out = plan
        .run(tvec![mu.into(), cond.into(), h.into()])
        .map_err(|e| init_err(format!("step model probe: {e}")))?;
    let stride = out[0]
        .try_as_plain_ram()
        .and_then(|v| v.as_slice::<i64>())
        .map_err(|e| init_err(format!("step model probe output: {e}")))?
        .len();
    if stride == 0 {
        return Err(init_err("step model probe returned empty mu output".into()));
    }
    Ok(stride)
}

fn parse_decoder_meta(proto: &pb::ModelProto) -> Result<i64, VocoderError> {
    let props: HashMap<&str, &str> = proto
        .metadata_props
        .iter()
        .map(|kv| (kv.key.as_str(), kv.value.as_str()))
        .collect();
    if let (Some(&ver), Some(&opset)) = (props.get("nambe.model_version"), props.get("nambe.opset"))
    {
        info!(
            model_version = ver,
            opset, "neural decoder model provenance"
        );
    }
    parse_kv(&props, "nambe.mu_silence")
}

/// Neural (ONNX) decoder using split frame+step models.
///
/// Uses a `ContextWindow` with 2-frame lookahead: the first 2 `decode`
/// calls return silence while it fills; `flush` drains the rest.
pub(crate) struct NeuralDecoder {
    /// Frame conditioning model.
    /// v6: inputs bits_window [1,5,9] int64; output cond [1,128] float32.
    /// v8+: also requires voiced_flag [1] int64 as a second input.
    frame_plan: Arc<TypedRunnableModel>,
    /// Per-sample autoregressive step model.
    /// Inputs: prev_mu [1] int64, cond [1,COND_DIM] float32, h_in [1,1,H] float32.
    /// v6 outputs: next_mu [step_stride] int64, h_out [1,1,H] float32.
    /// v8 outputs: next_mu [1] int64, h_out [1,1,H] float32, logits [1,256] float32.
    /// Held as one run state for the decoder's lifetime
    /// (`SimplePlan::run` builds a fresh one per call).  The model is
    /// stateless: the GRU state travels in h_in/h_out.
    step_state: TypedSimpleState,
    /// Samples produced per step model call (1 for step-1, 16 for step-16, etc.).
    step_stride: usize,
    /// Cumulative wall-time spent in the frame model (ns).
    frame_ns: u64,
    /// Cumulative wall-time spent in all step model calls per frame (ns).
    step_ns: u64,
    /// Number of frames that have been timed.
    frames_timed: u64,
    window: ContextWindow,
    envelope: GainEnvelope,
    prev_mu: i64,
    /// GRU hidden state [1, 1, H]; H read from meta.json at load time.
    h: tract_ndarray::Array3<f32>,
    mu_silence: i64,
    out_db: dsp::dB,
    /// True when the frame model requires a `voiced_flag [1] int64` second input.
    requires_voiced_flag: bool,
    /// True when the step model emits a third `logits [1,256] float32` output.
    step_has_logits: bool,
    /// Sampling temperature (0.0 = argmax; 0.7 = recommended for whistle suppression).
    sample_temperature: f32,
    rng: crate::gru::Rng,
}

impl NeuralDecoder {
    pub(crate) fn open(
        frame_model_path: &Path,
        step_model_path: &Path,
        sample_temperature: f32,
    ) -> Result<Self, VocoderError> {
        let onnx = tract_onnx::onnx();

        let frame_proto = onnx
            .proto_model_for_path(frame_model_path)
            .map_err(|e| init_err(format!("load {}: {e}", frame_model_path.display())))?;
        let mu_silence = parse_decoder_meta(&frame_proto)?;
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
            .map_err(|e| init_err(format!("into_typed {}: {e}", frame_model_path.display())))?
            .into_optimized()
            .map_err(|e| init_err(format!("optimize {}: {e}", frame_model_path.display())))?
            .into_runnable()
            .map_err(|e| init_err(format!("runnable {}: {e}", frame_model_path.display())))?;
        info!(
            path = %frame_model_path.display(),
            mu_silence,
            requires_voiced_flag,
            "neural decoder frame model loaded"
        );

        let weights_dir = step_model_path
            .parent()
            .ok_or_else(|| init_err("step model path has no parent directory".into()))?;
        let (hidden, _) = read_meta(weights_dir)?;

        let step_proto = onnx
            .proto_model_for_path(step_model_path)
            .map_err(|e| init_err(format!("load {}: {e}", step_model_path.display())))?;
        let step_has_logits = step_proto
            .graph
            .as_ref()
            .map(|g| g.output.len() >= 3)
            .unwrap_or(false);
        let step_plan = onnx
            .parse(&step_proto, None)
            .map_err(|e| init_err(format!("parse {}: {e}", step_model_path.display())))?
            .model
            .into_typed()
            .map_err(|e| init_err(format!("into_typed {}: {e}", step_model_path.display())))?
            .into_optimized()
            .map_err(|e| init_err(format!("optimize {}: {e}", step_model_path.display())))?
            .into_runnable()
            .map_err(|e| init_err(format!("runnable {}: {e}", step_model_path.display())))?;

        let step_stride = probe_step_stride(&step_plan, mu_silence, hidden)?;
        if !PCM_SAMPLES.is_multiple_of(step_stride) {
            return Err(init_err(format!(
                "step_stride {step_stride} does not divide PCM_SAMPLES {PCM_SAMPLES}"
            )));
        }
        info!(
            path = %step_model_path.display(),
            step_stride,
            hidden,
            step_has_logits,
            sample_temperature,
            "neural decoder step model loaded"
        );

        let step_state = step_plan
            .spawn()
            .map_err(|e| init_err(format!("step state: {e}")))?;

        Ok(Self {
            frame_plan,
            step_state,
            step_stride,
            frame_ns: 0,
            step_ns: 0,
            frames_timed: 0,
            window: ContextWindow::default(),
            envelope: GainEnvelope::default(),
            prev_mu: mu_silence,
            h: tract_ndarray::Array3::zeros((1, 1, hidden)),
            mu_silence,
            out_db: dsp::dB::UNITY,
            requires_voiced_flag,
            step_has_logits,
            sample_temperature,
            rng: crate::gru::Rng::new(),
        })
    }

    /// Render one decode target: synthesize at the envelope's gain,
    /// or emit silence once muted.  `h` is preserved across mutes so
    /// the model recovers on speech.
    fn render(&mut self, target: &Target) -> Result<PcmFrame, VocoderError> {
        let Some((window, ramp)) = self.envelope.plan(target) else {
            self.prev_mu = self.mu_silence;
            return Ok(silence_pcm(self.out_db));
        };
        let mut pcm = self.synthesize(&window)?;
        ramp.apply(&mut pcm);
        Ok(pcm)
    }

    fn synthesize(&mut self, window: &Window) -> Result<PcmFrame, VocoderError> {
        // Run frame model once to get conditioning vector.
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
        self.frame_ns += t_frame.elapsed().as_nanos() as u64;
        let cond_val = frame_out
            .into_iter()
            .next()
            .ok_or_else(|| VocoderError::Decode("frame model returned no outputs".into()))?;

        // Run step model PCM_SAMPLES/step_stride times to produce one PCM
        // frame.  h_out feeds the next step's h_in as-is; `self.h` is
        // synced once per frame.
        let mut prev_mu = self.prev_mu;
        let mut out = [0i16; PCM_SAMPLES];
        let t_step = Instant::now();
        let use_sampling = self.step_has_logits && self.sample_temperature > 0.0;
        let mut h_in: TValue = self.h.clone().into_tensor().into();
        for chunk in out.chunks_exact_mut(self.step_stride) {
            let mu_tensor = tract_ndarray::arr1(&[prev_mu]).into_tensor();
            let step_out = self
                .step_state
                .run(tvec![mu_tensor.into(), cond_val.clone(), h_in])
                .map_err(|e| VocoderError::Decode(format!("step inference: {e}")))?;

            let next_mu: i64 = if use_sampling {
                let logits = step_out[2]
                    .try_as_plain_ram()
                    .and_then(|v| v.as_slice::<f32>())
                    .map_err(|e| VocoderError::Decode(format!("logits: {e}")))?;
                crate::gru::sample_logits(logits, self.sample_temperature, &mut self.rng) as i64
            } else {
                let mu_slice = step_out[0]
                    .try_as_plain_ram()
                    .and_then(|v| v.as_slice::<i64>())
                    .map_err(|e| VocoderError::Decode(format!("mu_out: {e}")))?;
                *mu_slice.last().expect("mu_slice non-empty")
            };
            for s in chunk.iter_mut() {
                *s = ulaw_decode(next_mu as u8);
            }
            prev_mu = next_mu;
            h_in = step_out
                .into_iter()
                .nth(1)
                .ok_or_else(|| VocoderError::Decode("step model returned no h_out".into()))?;
        }
        let h_slice = h_in
            .try_as_plain_ram()
            .and_then(|v| v.as_slice::<f32>())
            .map_err(|e| VocoderError::Decode(format!("h_out: {e}")))?;
        let h = self.h.as_slice_mut().expect("h contiguous");
        if h_slice.len() != h.len() {
            return Err(VocoderError::Decode(format!(
                "h_out size mismatch: model {} vs expected {}",
                h_slice.len(),
                h.len(),
            )));
        }
        h.copy_from_slice(h_slice);
        self.step_ns += t_step.elapsed().as_nanos() as u64;
        self.frames_timed += 1;
        self.prev_mu = prev_mu;
        self.out_db.apply(&mut out);
        Ok(out)
    }
}

impl Decoder for NeuralDecoder {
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
        self.prev_mu = self.mu_silence;
        self.h.fill(0.0);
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
            step_stride: self.step_stride,
        })
    }
}

/// Smallest sample-buffer size that holds the model's input slice
/// for the first real-output frame.  Once `samples` first fills
/// to this length, every subsequent encode call produces real bits.
fn derive_buffer_cap(meta: &NeuralMeta) -> usize {
    let slice_end_offset = meta
        .pcm_input_samples
        .saturating_sub(meta.context_lookahead * PCM_SAMPLES)
        .saturating_sub(meta.harness_lookback_samples);
    let k_warmup = slice_end_offset.div_ceil(PCM_SAMPLES);
    (k_warmup + meta.context_lookahead) * PCM_SAMPLES + meta.harness_lookback_samples
}

/// Confirm the ONNX graph's outputs are `b0_logits`..`b8_logits`
/// in that order so encode can index them ordinally.
fn validate_output_names(proto: &pb::ModelProto) -> Result<(), VocoderError> {
    let graph = proto
        .graph
        .as_ref()
        .ok_or_else(|| init_err("ONNX has no graph".into()))?;
    if graph.output.len() != FIELDS_DMR_3600X2450.len() {
        return Err(init_err(format!(
            "ONNX has {} outputs, expected {}",
            graph.output.len(),
            FIELDS_DMR_3600X2450.len(),
        )));
    }
    for (i, field) in FIELDS_DMR_3600X2450.iter().enumerate() {
        let expected = format!("{}_logits", field.name);
        let got = graph.output[i].name.as_str();
        if got != expected {
            return Err(init_err(format!(
                "ONNX graph.output[{i}].name={got:?}, expected {expected:?}"
            )));
        }
    }
    Ok(())
}

fn init_err(msg: String) -> VocoderError {
    VocoderError::Init(msg)
}

/// Expected sample rate in Hz: PCM frames are 160 samples / 20 ms.
const EXPECTED_SAMPLE_RATE: u32 = 8000;
/// Expected PCM normalization mode (see `nambe/training/dataset.py:94`).
const EXPECTED_PCM_NORMALIZATION: &str = "i16_div_32768";

fn parse_metadata(proto: &pb::ModelProto) -> Result<NeuralMeta, VocoderError> {
    let props: HashMap<&str, &str> = proto
        .metadata_props
        .iter()
        .map(|kv| (kv.key.as_str(), kv.value.as_str()))
        .collect();

    let layout = require(&props, "nambe.layout")?.to_string();
    if layout != LAYOUT_DMR_3600X2450 {
        return Err(init_err(format!(
            "nambe.layout={layout:?}, expected {LAYOUT_DMR_3600X2450:?}"
        )));
    }
    expect_eq(
        &props,
        "nambe.sample_rate",
        &EXPECTED_SAMPLE_RATE.to_string(),
    )?;
    expect_eq(
        &props,
        "nambe.pcm_normalization",
        EXPECTED_PCM_NORMALIZATION,
    )?;
    let frame_hop_samples: usize = parse_kv(&props, "nambe.frame_hop_samples")?;
    if frame_hop_samples != PCM_SAMPLES {
        return Err(init_err(format!(
            "nambe.frame_hop_samples={frame_hop_samples}, expected {} \
             (matches PCM_SAMPLES; the bridge feeds the model one
             20 ms PCM frame per encode call)",
            PCM_SAMPLES,
        )));
    }
    let opset = require(&props, "nambe.opset")?;

    let pcm_input_samples = parse_kv(&props, "nambe.pcm_input_samples")?;
    let context_frames = parse_kv(&props, "nambe.context_frames")?;
    let context_lookahead = parse_kv(&props, "nambe.context_lookahead")?;
    let harness_lookback_samples = parse_kv(&props, "nambe.harness_lookback_samples")?;

    expect_eq(&props, "nambe.frontend", "graph")?;
    expect_eq(&props, "nambe.field_bit_order", "mbelib")?;

    let expected_field_names: String = FIELDS_DMR_3600X2450
        .iter()
        .map(|f| f.name)
        .collect::<Vec<_>>()
        .join(",");
    expect_eq(&props, "nambe.field_names", &expected_field_names)?;

    let vq_sizes_str = require(&props, "nambe.field_vq_sizes")?;
    let vq_sizes: Vec<u16> = vq_sizes_str
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<u16>()
                .map_err(|e| init_err(format!("nambe.field_vq_sizes: {e}")))
        })
        .collect::<Result<_, _>>()?;
    if vq_sizes.len() != FIELDS_DMR_3600X2450.len() {
        return Err(init_err(format!(
            "nambe.field_vq_sizes: expected {} entries, got {}",
            FIELDS_DMR_3600X2450.len(),
            vq_sizes.len(),
        )));
    }
    for (i, (declared, expected)) in vq_sizes
        .iter()
        .zip(FIELDS_DMR_3600X2450.iter().map(|f| f.vq_size))
        .enumerate()
    {
        if *declared != expected {
            return Err(init_err(format!(
                "nambe.field_vq_sizes[{i}]={declared}, expected {expected} \
                 (from FIELDS_DMR_3600X2450)"
            )));
        }
    }

    // Provenance: read + log; not stored.  Opset is also logged
    // here -- not strictly validated since tract is the real
    // arbiter of which opset versions it can ingest.
    let model_version = require(&props, "nambe.model_version")?;
    info!(model_version, opset, "neural model provenance");

    Ok(NeuralMeta {
        layout,
        pcm_input_samples,
        context_frames,
        context_lookahead,
        harness_lookback_samples,
    })
}

fn require<'a>(props: &HashMap<&str, &'a str>, key: &str) -> Result<&'a str, VocoderError> {
    props
        .get(key)
        .copied()
        .ok_or_else(|| init_err(format!("ONNX metadata missing required key {key:?}")))
}

fn expect_eq(props: &HashMap<&str, &str>, key: &str, expected: &str) -> Result<(), VocoderError> {
    let got = require(props, key)?;
    if got != expected {
        return Err(init_err(format!("{key}={got:?}, expected {expected:?}")));
    }
    Ok(())
}

fn parse_kv<T: FromStr>(props: &HashMap<&str, &str>, key: &str) -> Result<T, VocoderError>
where
    T::Err: std::fmt::Display,
{
    require(props, key)?
        .parse()
        .map_err(|e| init_err(format!("{key}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_layout_totals_49_bits() {
        let total: u8 = FIELDS_DMR_3600X2450.iter().map(|f| f.bits).sum();
        assert_eq!(total, 49);
    }

    #[cfg(feature = "dynarmic")]
    #[test]
    fn silence_sentinel_decodes_to_silence() {
        // The decoder must honor b0=124 and emit ~zero PCM from a
        // freshly-reset state.  If this fails, the warm-up bytes
        // will produce noise on the wire.
        let mut decoder = crate::dynarmic::DynarmicVocoder::new();
        Decoder::reset(&mut decoder);
        let pcm = decoder.decode(Some(&crate::SILENCE_FRAME)).unwrap();
        let mean_sq: f64 =
            pcm.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / pcm.len() as f64;
        let rms_dbfs = if mean_sq > 0.0 {
            10.0 * mean_sq.log10() - 20.0 * 32768.0_f64.log10()
        } else {
            f64::NEG_INFINITY
        };
        assert!(
            rms_dbfs < -50.0,
            "silence sentinel decoded to {rms_dbfs:.1}dBFS, expected < -50.0dBFS"
        );
    }

    #[test]
    fn field_positions_cover_0_to_48_exactly_once() {
        let mut seen = [false; 49];
        for field in FIELDS_DMR_3600X2450 {
            assert_eq!(field.ambe_d.len(), field.bits as usize);
            assert_eq!(1u16 << field.bits, field.vq_size);
            for &pos in field.ambe_d {
                assert!(pos < 49, "{}: position {pos} out of range", field.name);
                assert!(
                    !seen[pos as usize],
                    "{}: position {pos} doubly assigned",
                    field.name
                );
                seen[pos as usize] = true;
            }
        }
        assert!(seen.iter().all(|&b| b));
    }

    /// Speech b0 code given the second-highest logit.
    const B0_RUNNER_UP: u16 = 7;

    /// b0 logits peaking at `peak`, runner-up at `B0_RUNNER_UP`.
    fn b0_logits(peak: u16) -> Vec<f32> {
        let mut logits = vec![0.0f32; usize::from(FIELDS_DMR_3600X2450[B0_FIELD].vq_size)];
        logits[usize::from(B0_RUNNER_UP)] = 1.0;
        logits[usize::from(peak)] = 2.0;
        logits
    }

    #[test]
    fn encoder_never_emits_erasure_or_tone_b0() {
        let may_emit = |idx| encoder_may_emit(B0_FIELD, idx);
        for peak in B0_SPECIAL_MIN..FIELDS_DMR_3600X2450[B0_FIELD].vq_size {
            let expected = if peak == B0_SILENCE {
                B0_SILENCE
            } else {
                B0_RUNNER_UP
            };
            assert_eq!(
                masked_argmax(&b0_logits(peak), may_emit),
                expected,
                "peak {peak}"
            );
        }
        assert_eq!(masked_argmax(&b0_logits(42), may_emit), 42);
    }

    #[test]
    fn encoder_mask_only_applies_to_b0() {
        let field = B0_FIELD + 1;
        assert!((0..FIELDS_DMR_3600X2450[field].vq_size).all(|idx| encoder_may_emit(field, idx)));
    }

    #[test]
    fn frame_to_vq_silence_frame() {
        assert_eq!(frame_to_vq(&crate::SILENCE_FRAME), SILENCE_ROW);
    }

    /// Speech-class row (b0 below the special range).
    fn row(v: u16) -> VqRow {
        [v; 9]
    }

    /// Push `rows`, then drain: every target, in order.
    fn targets(rows: &[Option<VqRow>]) -> Vec<Target> {
        let mut w = ContextWindow::default();
        let mut out: Vec<Target> = rows.iter().filter_map(|&r| w.push(r)).collect();
        out.extend(w.drain());
        out
    }

    #[test]
    fn context_window_drain_pads_with_silence() {
        let mut w = ContextWindow::default();
        assert!(w.push(Some(row(1))).is_none());
        assert!(w.push(Some(row(2))).is_none());
        assert_eq!(
            w.push(Some(row(3))).map(|t| t.window),
            Some([row(1), row(1), row(1), row(2), row(3)])
        );
        let windows: Vec<Window> = w.drain().into_iter().map(|t| t.window).collect();
        assert_eq!(
            windows,
            vec![
                [row(1), row(1), row(2), row(3), SILENCE_ROW],
                [row(1), row(2), row(3), SILENCE_ROW, SILENCE_ROW],
            ]
        );
        assert!(w.drain().is_empty());
        assert!(
            w.push(Some(row(4))).is_none(),
            "drain must empty the window"
        );
    }

    #[test]
    fn lost_rows_repeat_with_falling_gain_then_mute() {
        let mut rows = vec![Some(row(1))];
        rows.extend(std::iter::repeat_n(None, usize::from(MAX_REPEATS) + 1));
        rows.push(Some(row(2)));
        let got: Vec<(u16, f32)> = targets(&rows)
            .iter()
            .map(|t| (t.window[CONTEXT_SIDE][0], t.gain))
            .collect();
        assert_eq!(
            got,
            vec![
                (1, UNITY_GAIN),
                (1, repeat_gain(1)),
                (1, repeat_gain(2)),
                (1, repeat_gain(3)),
                (B0_SILENCE, MUTE_GAIN),
                (2, UNITY_GAIN),
            ]
        );
        assert!(repeat_gain(1) < UNITY_GAIN && repeat_gain(MAX_REPEATS) > MUTE_GAIN);
    }

    #[test]
    fn erasure_code_conceals_like_a_lost_row() {
        let mut erasure = row(0);
        erasure[0] = *B0_ERASURE.start();
        let got = targets(&[Some(row(1)), Some(erasure)]);
        assert_eq!(got[1].window[CONTEXT_SIDE], row(1));
        assert_eq!(got[1].gain, repeat_gain(1));
    }

    #[test]
    fn loss_before_any_good_row_is_silent() {
        let got = targets(&[None]);
        assert_eq!(got[0].window[CONTEXT_SIDE], SILENCE_ROW);
        assert_eq!(got[0].gain, MUTE_GAIN);
    }

    #[test]
    fn special_rows_render_muted() {
        let got = targets(&[Some(row(1)), Some(SILENCE_ROW)]);
        assert_eq!(got[1].gain, MUTE_GAIN);
    }

    #[test]
    fn envelope_ramps_in_fades_out_then_mutes() {
        let speech = Target {
            window: [row(1); 5],
            gain: UNITY_GAIN,
        };
        let muted = Target {
            window: [SILENCE_ROW; 5],
            gain: MUTE_GAIN,
        };
        let mut e = GainEnvelope::default();
        let ramp = |from, to| Ramp { from, to };
        assert_eq!(
            e.plan(&speech),
            Some((speech.window, ramp(MUTE_GAIN, UNITY_GAIN)))
        );
        assert_eq!(
            e.plan(&speech),
            Some((speech.window, ramp(UNITY_GAIN, UNITY_GAIN)))
        );
        // Muted target after sound: the last sound fades out.
        assert_eq!(
            e.plan(&muted),
            Some((speech.window, ramp(UNITY_GAIN, MUTE_GAIN)))
        );
        assert_eq!(e.plan(&muted), None);
    }

    #[test]
    fn ramp_is_continuous() {
        const LEVEL: i16 = 1000;
        let mut pcm = [LEVEL; PCM_SAMPLES];
        Ramp {
            from: UNITY_GAIN,
            to: MUTE_GAIN,
        }
        .apply(&mut pcm);
        let step_max = i32::from(LEVEL) / GAIN_RAMP_SAMPLES as i32 + 1;
        assert!(i32::from(LEVEL - pcm[0]) <= step_max);
        for pair in pcm.windows(2) {
            assert!(i32::from(pair[0] - pair[1]).abs() <= step_max);
        }
        assert!(pcm[GAIN_RAMP_SAMPLES - 1..].iter().all(|&s| s == 0));

        let mut unity = [LEVEL; PCM_SAMPLES];
        Ramp {
            from: UNITY_GAIN,
            to: UNITY_GAIN,
        }
        .apply(&mut unity);
        assert_eq!(unity, [LEVEL; PCM_SAMPLES]);
    }

    /// Native GRU decoder on the bundled v8 weights, argmax sampling
    /// so output is deterministic.
    fn gru_decoder() -> crate::gru::NativeGruDecoder {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = manifest.join("../models/decoder-h128-v8-weights");
        crate::gru::NativeGruDecoder::open(&dir.join("decoder_frame.onnx"), &dir, 0.0)
            .expect("open GRU decoder")
    }

    /// `n` consecutive chip-captured speech frames (FEC-clean, b0
    /// below the special range).
    fn speech_frames(n: usize) -> Vec<AmbeFrame> {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = manifest.join("tests/fixtures/channel_coding/utt000.coded72");
        let bytes = std::fs::read(&path).expect("read speech fixture");
        let frames = bytes.as_chunks::<{ dmr_types::AMBE_FRAME_SIZE }>().0;
        let is_speech = |f: &AmbeFrame| received_row(f).is_some_and(|r| r[0] < B0_SPECIAL_MIN);
        frames
            .windows(n)
            .find(|run| run.iter().all(is_speech))
            .expect("fixture has a speech run")
            .to_vec()
    }

    fn rms(pcm: &PcmFrame) -> f64 {
        (pcm.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / pcm.len() as f64).sqrt()
    }

    /// Decode `frames` then flush; return the output per target
    /// (dropping the lookahead fill).
    fn decode_targets(frames: &[Option<AmbeFrame>]) -> Vec<PcmFrame> {
        let mut decoder = gru_decoder();
        let mut out: Vec<PcmFrame> = frames
            .iter()
            .map(|f| decoder.decode(f.as_ref()).expect("decode"))
            .collect();
        out.extend(decoder.flush().expect("flush"));
        out.split_off(CONTEXT_SIDE)
    }

    #[test]
    fn lost_frames_repeat_then_fade_to_silence() {
        const SPEECH: usize = 8;
        let mut frames: Vec<Option<AmbeFrame>> =
            speech_frames(SPEECH).into_iter().map(Some).collect();
        frames.extend(std::iter::repeat_n(None, usize::from(MAX_REPEATS) + 2));
        let out = decode_targets(&frames);
        let repeats = &out[SPEECH..SPEECH + usize::from(MAX_REPEATS)];
        assert!(rms(&out[SPEECH - 1]) > 0.0);
        assert!(
            repeats.iter().all(|p| rms(p) > 0.0),
            "repeats must not mute"
        );
        assert!(
            rms(&repeats[repeats.len() - 1]) < rms(&repeats[0]),
            "consecutive repeats must fade"
        );
        let fade = &out[SPEECH + usize::from(MAX_REPEATS)];
        assert!(fade[..GAIN_RAMP_SAMPLES - 1].iter().any(|&s| s != 0));
        assert!(fade[GAIN_RAMP_SAMPLES - 1..].iter().all(|&s| s == 0));
        assert_eq!(out[SPEECH + usize::from(MAX_REPEATS) + 1], SILENCE_PCM);
    }

    #[test]
    fn special_frame_after_speech_fades_instead_of_cutting() {
        const SPEECH: usize = 6;
        let mut frames: Vec<Option<AmbeFrame>> =
            speech_frames(SPEECH).into_iter().map(Some).collect();
        frames.extend([Some(*crate::SILENCE_FRAME); 2]);
        let out = decode_targets(&frames);
        let fade = &out[SPEECH];
        assert!(
            fade[..GAIN_RAMP_SAMPLES - 1].iter().any(|&s| s != 0),
            "speech must ramp down, not cut to zero"
        );
        assert!(fade[GAIN_RAMP_SAMPLES - 1..].iter().all(|&s| s == 0));
        assert_eq!(out[SPEECH + 1], SILENCE_PCM);
    }

    #[test]
    fn encoder_flush_emits_lookahead_frames() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let model_path = manifest.join("tests/fixtures/aug50/model.onnx");
        if !model_path.exists() {
            eprintln!("encoder_flush_emits_lookahead_frames: fixture missing; skipping");
            return;
        }
        let mut encoder = NeuralEncoder::open(&model_path).expect("open neural");
        Encoder::reset(&mut encoder);
        encoder.encode(&SILENCE_PCM).expect("encode");
        let tail = encoder.flush().expect("flush");
        assert_eq!(tail.len(), encoder.meta.context_lookahead);
    }

    /// After `reset()`, the first `encode_vq` call must return `Some(vq)`
    /// immediately (no warm-up delay) and the VQ must match direct inference
    /// on the expected silence-prefilled buffer state.
    #[test]
    fn reset_prefills_buffer_yields_vq_immediately() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let fixture = manifest.join("tests").join("fixtures").join("aug50");
        let model_path = fixture.join("model.onnx");
        let wav_path = fixture.join("parity_input.wav");
        if !model_path.exists() || !wav_path.exists() {
            eprintln!(
                "reset_prefills_buffer_yields_vq_immediately: fixtures missing ({} or {}); skipping",
                model_path.display(),
                wav_path.display(),
            );
            return;
        }

        let bytes = std::fs::read(&wav_path).unwrap();
        assert!(bytes.len() > 44, "WAV too short");
        let pcm: Vec<i16> = bytes[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert!(pcm.len() >= PCM_SAMPLES, "fixture has no complete frames");
        let mut frame = [0i16; PCM_SAMPLES];
        frame.copy_from_slice(&pcm[..PCM_SAMPLES]);

        let mut vocoder = NeuralEncoder::open(&model_path).expect("open neural");

        // Fresh vocoder: first frame is in warm-up.
        assert_eq!(
            vocoder.encode_vq(&frame).expect("encode_vq fresh"),
            None,
            "fresh vocoder should return None on first frame",
        );

        // After reset: buffer is pre-filled; first frame produces a VQ.
        Encoder::reset(&mut vocoder);
        let post_reset_vq = vocoder
            .encode_vq(&frame)
            .expect("encode_vq post-reset")
            .expect("post-reset encode_vq must return Some on first frame");

        // Verify VQ matches direct inference on the expected buffer state.
        // reset() leaves [0 × buffer_cap]; one encode_vq trims the oldest
        // PCM_SAMPLES from the front: [0 × (buffer_cap - PCM_SAMPLES), frame].
        let mut reference = NeuralEncoder::open(&model_path).expect("open reference");
        let buffer_cap = reference.buffer_cap;
        reference.samples.clear();
        reference
            .samples
            .extend(std::iter::repeat_n(0i16, buffer_cap - PCM_SAMPLES));
        reference.samples.extend(frame.iter().copied());
        let ref_vq = reference.run_inference().expect("reference run_inference");

        assert_eq!(
            post_reset_vq, ref_vq,
            "post-reset VQ mismatch: streaming={post_reset_vq:?} reference={ref_vq:?}",
        );
    }

    /// Streaming buffer must yield the same slice the model would see
    /// if we reset and pushed the corresponding PCM window directly.
    /// Catches trim/warm-up off-by-ones independently of model
    /// correctness (which `neural_parity` covers).
    #[test]
    fn streaming_matches_offline_for_aug50() {
        // Covers the warm-up boundary plus a steady-state margin;
        // divergence shows on the first few frames anyway.
        const MAX_REFERENCE_FRAMES: usize = 50;

        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let fixture = manifest.join("tests").join("fixtures").join("aug50");
        let model_path = fixture.join("model.onnx");
        let wav_path = fixture.join("parity_input.wav");
        if !model_path.exists() || !wav_path.exists() {
            eprintln!(
                "streaming_offline_parity: fixtures missing ({} or {}); skipping",
                model_path.display(),
                wav_path.display(),
            );
            return;
        }

        let bytes = std::fs::read(&wav_path).unwrap();
        assert!(bytes.len() > 44, "WAV too short");
        let pcm: Vec<i16> = bytes[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(pcm.len() % PCM_SAMPLES, 0);
        let total_frames = pcm.len() / PCM_SAMPLES;

        let mut streaming = NeuralEncoder::open(&model_path).expect("open neural (streaming)");
        let mut streaming_vqs: Vec<(usize, VqRow)> = Vec::new();
        for k in 0..total_frames {
            let mut frame = [0i16; PCM_SAMPLES];
            frame.copy_from_slice(&pcm[k * PCM_SAMPLES..(k + 1) * PCM_SAMPLES]);
            if let Some(vq) = streaming.encode_vq(&frame).expect("encode_vq") {
                streaming_vqs.push((k, vq));
                if streaming_vqs.len() == MAX_REFERENCE_FRAMES {
                    break;
                }
            }
        }
        assert!(
            !streaming_vqs.is_empty(),
            "no post-warm-up frames produced; fixture too short?"
        );

        let mut reference = NeuralEncoder::open(&model_path).expect("open neural (reference)");
        let buffer_cap = reference.buffer_cap;
        let pcm_input_samples = reference.meta.pcm_input_samples;
        for (k, expected_vq) in &streaming_vqs {
            let total_seen = (k + 1) * PCM_SAMPLES;
            let slice_start = total_seen - buffer_cap;
            let slice = &pcm[slice_start..slice_start + pcm_input_samples];
            reference.samples.clear();
            reference.samples.extend(slice.iter().copied());
            let actual_vq = reference.run_inference().expect("run_inference");
            assert_eq!(
                &actual_vq, expected_vq,
                "VQ mismatch at frame {k}: streaming={expected_vq:?} offline={actual_vq:?}",
            );
        }
    }
}
