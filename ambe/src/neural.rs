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
use std::time::Instant;

use tracing::debug;
use tracing::info;
use tract_onnx::pb;
use tract_onnx::prelude::Framework;
use tract_onnx::prelude::InferenceModelExt;
use tract_onnx::prelude::IntoTensor;
use tract_onnx::prelude::Tensor;
use tract_onnx::prelude::TypedModel;
use tract_onnx::prelude::TypedRunnableModel;
use tract_onnx::prelude::tract_ndarray;
use tract_onnx::prelude::tvec;

use crate::Decoder;
use crate::DecoderTimingUs;
use crate::Encoder;
use crate::SILENCE_FRAME;
use crate::VocoderError;
use crate::VqRow;
use crate::gru::B0_SPECIAL_MIN;
use crate::gru::COND_DIM;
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
    plan: TypedRunnableModel<TypedModel>,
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
                .as_slice::<f32>()
                .map_err(|e| VocoderError::Encode(format!("{}: {e}", field.name)))?;
            if logits.len() != usize::from(field.vq_size) {
                return Err(VocoderError::Encode(format!(
                    "{}: logits len {} != vq_size {}",
                    field.name,
                    logits.len(),
                    field.vq_size,
                )));
            }
            let mut best_idx: u16 = 0;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx as u16;
                }
            }
            vq[field_idx] = best_idx;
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

/// Decoder model input: 2 past rows, the target, 2 future rows.
pub(crate) type Window = [VqRow; 2 * CONTEXT_SIDE + 1];

/// Sliding 5-frame symmetric context window shared by the neural
/// decoders.  Targets lag input by `CONTEXT_SIDE` frames; the left
/// edge of a stream replicates the target.
#[derive(Default)]
pub(crate) struct ContextWindow {
    /// Received rows not yet decoded; the front is the next target.
    pending: VecDeque<VqRow>,
    /// Up to `CONTEXT_SIDE` most recently decoded rows, oldest first.
    history: VecDeque<VqRow>,
}

impl ContextWindow {
    /// Queue `row`; return the next target's window once its
    /// right context has arrived.
    pub(crate) fn push(&mut self, row: VqRow) -> Option<Window> {
        self.pending.push_back(row);
        (self.pending.len() > CONTEXT_SIDE).then(|| self.advance())
    }

    /// End of stream: windows for every still-pending target, right
    /// context padded with silence.  Leaves the window empty.
    pub(crate) fn drain(&mut self) -> Vec<Window> {
        let targets = self.pending.len();
        let silence = frame_to_vq(&SILENCE_FRAME);
        self.pending
            .extend(std::iter::repeat_n(silence, CONTEXT_SIDE));
        let windows = (0..targets).map(|_| self.advance()).collect();
        self.clear();
        windows
    }

    pub(crate) fn clear(&mut self) {
        self.pending.clear();
        self.history.clear();
    }

    fn advance(&mut self) -> Window {
        let target = self.pending.pop_front().expect("caller checked pending");
        let past_m2 = self.history.front().copied().unwrap_or(target);
        let past_m1 = self.history.back().copied().unwrap_or(target);
        let window = [past_m2, past_m1, target, self.pending[0], self.pending[1]];
        self.history.push_back(target);
        if self.history.len() > CONTEXT_SIDE {
            self.history.pop_front();
        }
        window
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
    plan: &TypedRunnableModel<TypedModel>,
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
        .as_slice::<i64>()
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
    frame_plan: TypedRunnableModel<TypedModel>,
    /// Per-sample autoregressive step model.
    /// Inputs: prev_mu [1] int64, cond [1,COND_DIM] float32, h_in [1,1,H] float32.
    /// v6 outputs: next_mu [step_stride] int64, h_out [1,1,H] float32.
    /// v8 outputs: next_mu [1] int64, h_out [1,1,H] float32, logits [1,256] float32.
    step_plan: TypedRunnableModel<TypedModel>,
    /// Samples produced per step model call (1 for step-1, 16 for step-16, etc.).
    step_stride: usize,
    /// Cumulative wall-time spent in the frame model (ns).
    frame_ns: u64,
    /// Cumulative wall-time spent in all step model calls per frame (ns).
    step_ns: u64,
    /// Number of frames that have been timed.
    frames_timed: u64,
    window: ContextWindow,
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

        Ok(Self {
            frame_plan,
            step_plan,
            step_stride,
            frame_ns: 0,
            step_ns: 0,
            frames_timed: 0,
            window: ContextWindow::default(),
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

    fn run_frame(&mut self, window: &Window) -> Result<PcmFrame, VocoderError> {
        // Special frames (b0 >= 120): erasure, silence, tone.  Bypass the step
        // model and return silence; h is preserved so the model recovers on speech.
        if window[2][0] >= B0_SPECIAL_MIN {
            self.prev_mu = self.mu_silence;
            return Ok(silence_pcm(self.out_db));
        }

        // Run frame model once to get conditioning vector.
        let bits_tensor = window_tensor(window);
        let t_frame = Instant::now();
        let frame_out = if self.requires_voiced_flag {
            let voiced: i64 = if window[2][0] < B0_SPECIAL_MIN { 1 } else { 0 };
            let vf_tensor = tract_ndarray::arr1(&[voiced]).into_tensor();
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

        // Run step model PCM_SAMPLES/step_stride times to produce one PCM frame.
        let mut prev_mu = self.prev_mu;
        let mut out = [0i16; PCM_SAMPLES];
        let t_step = Instant::now();
        let use_sampling = self.step_has_logits && self.sample_temperature > 0.0;
        for chunk in out.chunks_exact_mut(self.step_stride) {
            let mu_tensor = tract_ndarray::arr1(&[prev_mu]).into_tensor();
            let h_tensor = self.h.clone().into_tensor();
            let step_out = self
                .step_plan
                .run(tvec![mu_tensor.into(), cond_val.clone(), h_tensor.into()])
                .map_err(|e| VocoderError::Decode(format!("step inference: {e}")))?;

            let h_slice = step_out[1]
                .as_slice::<f32>()
                .map_err(|e| VocoderError::Decode(format!("h_out: {e}")))?;
            let h_out = self.h.as_slice_mut().expect("h contiguous");
            if h_slice.len() != h_out.len() {
                return Err(VocoderError::Decode(format!(
                    "h_out size mismatch: model {} vs expected {}",
                    h_slice.len(),
                    h_out.len(),
                )));
            }
            h_out.copy_from_slice(h_slice);

            let next_mu: i64 = if use_sampling {
                let logits = step_out[2]
                    .as_slice::<f32>()
                    .map_err(|e| VocoderError::Decode(format!("logits: {e}")))?;
                crate::gru::sample_logits(logits, self.sample_temperature, &mut self.rng) as i64
            } else {
                let mu_slice = step_out[0]
                    .as_slice::<i64>()
                    .map_err(|e| VocoderError::Decode(format!("mu_out: {e}")))?;
                *mu_slice.last().expect("mu_slice non-empty")
            };
            for s in chunk.iter_mut() {
                *s = ulaw_decode(next_mu as u8);
            }
            prev_mu = next_mu;
        }
        self.step_ns += t_step.elapsed().as_nanos() as u64;
        self.frames_timed += 1;
        self.prev_mu = prev_mu;
        self.out_db.apply(&mut out);
        Ok(out)
    }
}

impl Decoder for NeuralDecoder {
    fn decode(&mut self, ambe: Option<&AmbeFrame>) -> Result<PcmFrame, VocoderError> {
        match self.window.push(
            ambe.and_then(received_row)
                .unwrap_or_else(|| frame_to_vq(&SILENCE_FRAME)),
        ) {
            Some(window) => self.run_frame(&window),
            None => Ok(SILENCE_PCM),
        }
    }

    fn flush(&mut self) -> Result<Vec<PcmFrame>, VocoderError> {
        let windows = self.window.drain();
        windows.iter().map(|w| self.run_frame(w)).collect()
    }

    fn reset(&mut self) {
        self.window.clear();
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

    #[test]
    fn frame_to_vq_silence_frame() {
        // b0 = 124 (0b1111100) occupies bits [0..6] of the 49-bit AMBE-D
        // word in MSB-first order.  b1..b8 should be 0.
        let vq = frame_to_vq(&crate::SILENCE_FRAME);
        assert_eq!(vq[0], 124, "b0");
        for (i, &v) in vq[1..].iter().enumerate() {
            assert_eq!(v, 0, "b{}", i + 1);
        }
    }

    #[test]
    fn context_window_drain_pads_with_silence() {
        let row = |v: u16| [v; 9];
        let silence = frame_to_vq(&SILENCE_FRAME);
        let mut w = ContextWindow::default();
        assert!(w.push(row(1)).is_none());
        assert!(w.push(row(2)).is_none());
        assert_eq!(
            w.push(row(3)),
            Some([row(1), row(1), row(1), row(2), row(3)])
        );
        assert_eq!(
            w.drain(),
            vec![
                [row(1), row(1), row(2), row(3), silence],
                [row(1), row(2), row(3), silence, silence],
            ]
        );
        assert!(w.drain().is_empty());
        assert!(w.push(row(4)).is_none(), "drain must empty the window");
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
