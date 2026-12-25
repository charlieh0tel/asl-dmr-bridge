//! FM <-> DMR voice gateway runtime: the unified half-duplex voice
//! task with its PTT state machine, codec thread, and outbound DMRD
//! queue.  Built on `dmr-wire` (burst / FEC / DMRD codec) and `ambe`
//! (vocoder); the Homebrew session and FM transport live in the
//! binary.
//!
//! Handles both DMR->ASL3 (RX/decode) and ASL3->DMR (TX/encode)
//! with a single `Codec`.  PTT state determines direction;
//! only one can be active at a time.
//!
//! States: Idle -> Rx -> RxHang -> Idle, or Idle -> Tx -> TxTail ->
//! Idle.  RX and RxHang block TX.  TX and TxTail block RX.
//!
//! `PttMachine` and the per-state types live in the `ptt` module;
//! the crate root holds the public surface (`Direction`, `VoiceConfig`,
//! `voice_task`) plus the pure helpers that don't carry state.

use std::time::Duration;

use ambe::Codec;
use dmr_events::CallsignLookup;
use dmr_events::MetaEvent;
use dmr_events::StatsEvent;
use dmr_types::ColorCode;
use dmr_types::Destination;
use dmr_types::DmrId;
use dmr_types::PCM_SAMPLES;
use dmr_types::PcmFrame;
use dmr_types::Slot;
use dmr_types::StreamId;
use dmr_types::SubscriberId;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use tracing::warn;

use crate::audio::AudioFrame;
use crate::audio::VOICE_SAMPLES;
use dmr_wire::bptc::VoiceLcKind;
use dmr_wire::bptc::decode_voice_lc_burst;
use dmr_wire::dmrd::Burst;
use dmr_wire::dmrd::DMR_DATA_SIZE;
use dmr_wire::dmrd::Dmrd;

use outbound::DmrdOutSender;

pub mod audio;
mod codec_thread;
mod diagnostics;
pub mod outbound;
mod ptt;

const FRAMES_PER_BURST: usize = 3;
/// Duration of one 160-sample PCM / AMBE frame at 8 kHz, in ms.
const FRAME_MS: u64 = 20;
/// On-air duration of one DMR voice burst.
const BURST_INTERVAL: Duration = Duration::from_millis(FRAME_MS * FRAMES_PER_BURST as u64);
const SILENCE: PcmFrame = [0i16; PCM_SAMPLES];

/// Out-of-band control messages for `voice_task`.
///
/// These are transport/lifecycle events rather than on-air audio or
/// DMR bursts, so they travel on a dedicated channel.  Keeping them
/// explicit avoids overloading `AudioFrame`/`Dmrd` with impossible
/// sentinel values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlEvent {
    /// The Homebrew session was (re)authenticated and any queued
    /// outbound DMRD from the prior session was discarded.  An active
    /// FM->DMR call must restart from `Idle` so the next keyed audio
    /// emits a fresh header on the new session instead of resuming
    /// mid-stream.
    NetworkReset,
}

// --- Pure helpers ---
//
// DMR types (`Slot`, `Destination`, `Direction`)
// mirror ETSI TS 102 361 wire shapes and are the only config types
// this crate exposes.  The binary's `crate::config::GatewayMode`,
// `crate::types::TimeSlot`, and `crate::config::CallType` are
// application-layer aliases; translation happens at `VoiceConfig`
// construction in `main.rs`, not here.  This keeps the gateway
// free of application types.

/// Log-only validation of an inbound voice LC header or terminator.
/// Decodes the BPTC(196,96) matrix with Hamming correction, unmaskes
/// the RS(12,9) parity, and cross-checks the LC body's src/dst against
/// the DMRD header.  Never drops a frame -- just emits warnings if
/// something is off.
fn check_voice_lc(pkt: &Dmrd, kind: VoiceLcKind) {
    let Some(lc) = decode_voice_lc_burst(&pkt.dmr_data, kind) else {
        warn!(stream_id = %pkt.stream_id, "LC BPTC uncorrectable");
        return;
    };
    if lc.bptc_corrected_bits > 0 {
        debug!(
            stream_id = %pkt.stream_id,
            bptc_corrected_bits = lc.bptc_corrected_bits,
            "LC BPTC bits corrected"
        );
    }
    if lc.rs_syndromes != [0, 0, 0] {
        if lc.rs_corrected {
            debug!(
                stream_id = %pkt.stream_id,
                rs_syndromes = ?lc.rs_syndromes,
                "LC RS corrected single-byte error"
            );
        } else {
            warn!(
                stream_id = %pkt.stream_id,
                rs_syndromes = ?lc.rs_syndromes,
                "LC RS uncorrectable (>= 2 byte errors)"
            );
        }
    }
    if lc.src_id != pkt.src_id.as_u32() || lc.destination != Some(pkt.destination) {
        warn!(
            stream_id = %pkt.stream_id,
            lc_src = lc.src_id,
            lc_dst = ?lc.destination,
            hdr_src = pkt.src_id.as_u32(),
            hdr_dst = ?pkt.destination,
            "LC vs DMRD header mismatch"
        );
    }
}

fn matches_config(pkt: &Dmrd, config: &VoiceConfig) -> bool {
    pkt.slot == config.slot && pkt.destination == config.rx_destination()
}

/// Generate a fresh 32-bit stream ID for an outgoing voice call.
/// One `getrandom(2)` syscall per call-key-up; collision probability
/// across overlapping streams is ~2^-32 which is fine for a stream
/// disambiguator (Brandmeister also tolerates collisions).
fn new_stream_id() -> StreamId {
    let mut buf = [0u8; 4];
    getrandom::fill(&mut buf).expect("OS entropy source unavailable");
    StreamId::from(u32::from_ne_bytes(buf))
}

// --- Audio frame builders ---

fn make_voice_frame(samples: [i16; VOICE_SAMPLES], dmr_stream_id: StreamId) -> AudioFrame {
    AudioFrame::Voice {
        samples,
        dmr_stream_id: Some(dmr_stream_id),
    }
}

fn make_unkey_frame(dmr_stream_id: Option<StreamId>) -> AudioFrame {
    AudioFrame::Unkey { dmr_stream_id }
}

// --- DMRD builder ---

fn build_dmrd(
    seq: u8,
    config: &VoiceConfig,
    stream_id: StreamId,
    burst: Burst,
    dmr_data: [u8; DMR_DATA_SIZE],
) -> Dmrd {
    Dmrd {
        seq,
        src_id: config.src_id,
        destination: config.destination,
        repeater_id: config.repeater_id,
        slot: config.slot,
        burst,
        stream_id,
        dmr_data,
    }
}

// --- Public config ---

/// Direction mode for the voice gateway.  Local to this crate so
/// the binary's `crate::config::GatewayMode` can be translated at the
/// `VoiceConfig` construction boundary and the gateway stays free
/// of application types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Both directions: DMR <-> FM.
    Both,
    /// DMR -> FM only.
    DmrToFm,
    /// FM -> DMR only.
    FmToDmr,
}

/// Self-contained configuration for the voice task.  Owns primitives
/// and dmr-wire types only; transport-specific config (USRP local
/// addresses, BM credentials, etc.) belongs to the calling binary
/// and is translated to a `VoiceConfig` at construction time.
#[derive(Debug, Clone)]
pub struct VoiceConfig {
    pub gateway: Direction,
    pub slot: Slot,
    /// TX call target: the talkgroup (group call) or the addressee
    /// (private call).
    pub destination: Destination,
    pub hang_time: Duration,
    pub stream_timeout: Duration,
    pub tx_timeout: Duration,
    /// Max gap in keyed FM audio before a TX call ends as if unkeyed,
    /// covering a lost USRP unkey.  Also clears a TX lockout once FM
    /// audio has been absent this long (the stuck key was released).
    pub fm_idle_timeout: Duration,
    /// Longest a TX lockout lasts while FM stays keyed; past it, keyed
    /// audio starts a new call (which `tx_timeout` bounds again).
    /// Zero means no maximum.
    pub tx_lockout_max: Duration,
    /// How long codec work may continue after cancel, so `on_shutdown`
    /// can encode / decode the final partial burst and flush codec
    /// lookahead.  Past it, codec calls return `Cancelled` and the
    /// shutdown proceeds without them.  Must be strictly shorter than
    /// the outbound consumers' drain budget: with a wedged backend the
    /// terminator / unkey are queued only when this budget expires, and
    /// output queued after the consumers stop never reaches the peers.
    pub shutdown_drain: Duration,
    /// Homebrew-protocol repeater identity, used in the DMRD
    /// `repeater_id` field.
    pub repeater_id: DmrId,
    /// On-air DMR subscriber ID used in the DMRD `src_id` field and
    /// the embedded LC.  Must be a separately registered subscriber
    /// ID -- the 32-bit hotspot `repeater_id` would alias onto an
    /// unrelated subscriber if reused here.
    pub src_id: SubscriberId,
    pub color_code: ColorCode,
    /// Operator callsign / alias emitted as Talker Alias on
    /// alternate superframes during outbound DMR calls.  Up to 31
    /// ASCII chars: 7 fit in the TA Header (FLCO=4), the remainder
    /// stream across up to 3 TA Blocks (FLCO=5/6/7) one per
    /// superframe.  Empty / non-ASCII / over-31 disables TA
    /// emission and the voice LC is sent every superframe.
    pub callsign: String,
}

impl VoiceConfig {
    /// Destination of the inbound calls we accept.  A group call is
    /// heard on the talkgroup we transmit to; a private reply is
    /// addressed to our own subscriber ID, not to the TX target.
    fn rx_destination(&self) -> Destination {
        match self.destination {
            Destination::Group(_) => self.destination,
            Destination::Unit(_) => Destination::Unit(self.src_id),
        }
    }
}

/// Per-call diagnostic capture knobs for `PttMachine`.  Pure
/// observation; no effect on wire output.
#[derive(Debug, Clone, Default)]
pub struct PttDiagnostics {
    /// When `Some`, write per-call WAV files (8 kHz mono i16 LE) for
    /// encoder input on TX calls and pre-AGC decoder output on RX
    /// calls.
    pub pcm_record_dir: Option<std::path::PathBuf>,
}

// --- Main task ---

/// The codec became unusable (a codec call panicked); `voice_task`
/// still shut down cleanly, but the process should exit non-zero.
#[derive(Debug, thiserror::Error)]
#[error("vocoder unusable: {0}")]
pub struct VocoderFailed(String);

/// Channel ends `voice_task` reads from and writes to.
pub struct VoiceIo {
    /// Inbound DMRD from the Homebrew client.
    pub dmrd_in: mpsc::Receiver<Dmrd>,
    /// FM audio from the FM transport.
    pub audio_in: mpsc::Receiver<AudioFrame>,
    /// Out-of-band transport events.
    pub control_in: mpsc::Receiver<ControlEvent>,
    pub outputs: VoiceOutputs,
}

/// Channel ends the PTT machine sends on.
pub struct VoiceOutputs {
    /// Decoded audio (and unkeys) to the FM transport.
    pub audio: mpsc::Sender<AudioFrame>,
    /// Outbound DMRD to the Homebrew client.
    pub dmrd: DmrdOutSender,
    /// Call metadata for the FM transport.
    pub metadata: mpsc::Sender<MetaEvent>,
    /// Best-effort stats; `None` disables them.
    pub stats: Option<mpsc::Sender<StatsEvent>>,
}

/// All exit paths are graceful (cancel, channel close) and run
/// `on_shutdown`.  Per-frame errors (decode, send) are logged and the
/// loop continues.  Returns `Err` only if the codec died, so the
/// supervisor sees a failure rather than a clean exit.
pub async fn voice_task(
    io: VoiceIo,
    callsign_lookup: Option<CallsignLookup>,
    vocoder: Codec,
    config: VoiceConfig,
    diagnostics: PttDiagnostics,
    cancel: CancellationToken,
) -> Result<(), VocoderFailed> {
    let VoiceIo {
        mut dmrd_in,
        mut audio_in,
        mut control_in,
        outputs,
    } = io;
    let mut m = ptt::PttMachine::new(
        config,
        diagnostics,
        vocoder,
        outputs,
        callsign_lookup,
        cancel.clone(),
    );
    // Every exit path (cancel or upstream channel close) must run
    // on_shutdown so an in-flight call ends cleanly: terminator on the
    // DMR side, unkey + Clear metadata on the FM side.  A bare `return`
    // here would strand peers mid-call -- the FM repeater stays keyed,
    // and BM never sees the LC terminator.
    //
    // Timeouts are polled after the inputs: after a stall (slow codec
    // call) the queued input must be handled before judging the
    // stream idle, or a backlog of keyed audio would end TX.
    loop {
        let deadline = m.deadline();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => break,
            event = control_in.recv() => {
                let Some(event) = event else { break };
                m.on_control(event).await;
            }
            pkt = dmrd_in.recv() => {
                let Some(pkt) = pkt else { break };
                m.on_dmrd(&pkt).await;
            }
            frame = audio_in.recv() => {
                let Some(frame) = frame else { break };
                m.on_audio(&frame).await;
            }
            _ = tokio::time::sleep_until(deadline) => m.on_timeout().await,
        }
    }
    m.on_shutdown().await;
    match m.codec_failure() {
        Some(what) => Err(VocoderFailed(what.to_owned())),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
