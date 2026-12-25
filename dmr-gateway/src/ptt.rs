//! Voice PTT state machine.
//!
//! Owns mutable call state, the codec thread handle, the outbound
//! channels, and the cancellation token.  The outer `voice_task` select loop
//! dispatches events (`on_dmrd`, `on_audio`, `on_timeout`,
//! `on_shutdown`) to methods here; each method fully owns its state
//! transitions.  Tests construct a `PttMachine` directly and drive
//! events without spinning up the full select loop.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::Duration;

use ambe::Codec;
use ambe::SILENCE_FRAME;
use ambe::VocoderError;
use dmr_events::CallDirection;
use dmr_events::CallMetadata;
use dmr_events::CallsignLookup;
use dmr_events::MetaEvent;
use dmr_events::StatsEvent;
use dmr_events::TerminationReason;
use dmr_types::AmbeFrame;
use dmr_types::PcmFrame;
use dmr_types::StreamId;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::audio::AudioFrame;
use dmr_wire::bptc::VoiceLcKind;
use dmr_wire::bptc::build_data_burst;
use dmr_wire::bptc::build_voice_lc;
use dmr_wire::bptc::build_voice_lc_body;
use dmr_wire::dmrd::Burst;
use dmr_wire::dmrd::DataType;
use dmr_wire::dmrd::Dmrd;
use dmr_wire::dmrd::PACKET_SIZE;
use dmr_wire::dmrd::VoiceSeq;
use dmr_wire::embedded_lc::build_fragments;
use dmr_wire::embedded_lc::lcss_for_fragment;
use dmr_wire::frame::assemble_burst;
use dmr_wire::frame::extract_ambe;
use dmr_wire::sync::BS_DATA_SYNC;
use dmr_wire::sync::BS_VOICE_SYNC;
use dmr_wire::sync::build_emb_section;
use dmr_wire::sync::build_null_emb;
use dmr_wire::talker_alias;

use crate::BURST_INTERVAL;
use crate::ControlEvent;
use crate::Direction;
use crate::FRAMES_PER_BURST;
use crate::PttDiagnostics;
use crate::SILENCE;
use crate::VoiceConfig;
use crate::VoiceOutputs;
use crate::build_dmrd;
use crate::check_voice_lc;
use crate::codec_thread::CodecThread;
use crate::make_unkey_frame;
use crate::make_voice_frame;
use crate::matches_config;
use crate::new_stream_id;
use crate::outbound::DmrdOutSender;

/// Beyond this gap, frame-repeat compensation costs more wire
/// RTT than the burst budget allows and sounds broken past
/// ~200 ms anyway; treat as a stream boundary (one on_ptt_up
/// instead of per-frame compensation).
const GAP_BOUNDARY_PACKETS: u8 = 3;

/// Wrapping seq deltas (to the expected next seq) at or past this,
/// half the u8 seq space, are behind: late or duplicate packets.
const SEQ_BEHIND: u8 = 128;

/// A single encode or decode call that takes longer than this
/// will be logged at WARN level.  Even moderate overruns accumulate
/// into audible gaps: usrp tx_task's prefill absorbs a little
/// lateness, but past that it re-anchors its pacing clock on the late
/// frame, so the shortfall plays as a gap and is never made up.
const TRANSCODE_BUDGET: Duration = Duration::from_millis(20);

/// Bursts in a DMR voice superframe.
pub(super) const SUPERFRAME_BURSTS: u32 = 6;

/// While the active RX stream has been heard within this window,
/// packets from any other stream are ignored rather than taking over
/// the call.  Interleaved streams (contention, the late tail of an
/// old stream) would otherwise unkey and restart FM every burst.  One
/// superframe of silence: longer than normal jitter, short enough
/// that a call whose terminator was lost yields quickly.
pub(super) const STREAM_LOCK: Duration = BURST_INTERVAL.saturating_mul(SUPERFRAME_BURSTS);

/// Voice LC headers sent at TX start, so one lost UDP packet still
/// leaves the receiver a header.  BrandMeister sends 3 per call, as
/// MMDVMHost does on duplex RF (`NO_HEADERS_DUPLEX`).
pub(super) const TX_HEADERS: usize = 3;

/// Voice bursts a TX call may hold behind its headers (one
/// superframe, 360 ms).  Past it the oldest is dropped, so FM audio
/// arriving faster than real time cannot build TX latency without
/// bound.
pub(super) const TX_VOICE_BACKLOG: usize = SUPERFRAME_BURSTS as usize;

/// How long packets of an RX stream that ended normally (terminator
/// or takeover) are dropped, so voice reordered behind its terminator
/// cannot re-key FM as a phantom call.
const ENDED_STREAM_HOLDOFF: Duration = Duration::from_secs(2);

/// An inbound DMR call being decoded to FM.
pub(crate) struct RxCall {
    pub(crate) stream_id: StreamId,
    /// When the last voice burst arrived (call start until the
    /// first); drives `stream_timeout` and `STREAM_LOCK`.
    pub(super) last_voice: Instant,
    /// Last DMRD `seq` on a voice frame for this stream.  `None` until
    /// the first voice frame; thereafter, `Some(s)` so the next frame
    /// detects gaps via `pkt.seq.wrapping_sub(s + 1)`.  Wrapping deltas
    /// at or past `SEQ_BEHIND` are late or duplicate packets, dropped
    /// without moving `last_seq`.
    last_seq: Option<u8>,
}

/// TX lockout after a stuck key hit `tx_timeout`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TxLockout {
    /// When the lockout began; bounds it by `tx_lockout_max`.
    pub(crate) since: Instant,
    /// When keyed FM audio last arrived; an `fm_idle_timeout` gap
    /// after it clears the lockout.
    pub(crate) last_audio: Instant,
}

impl TxLockout {
    fn new(now: Instant) -> Self {
        Self {
            since: now,
            last_audio: now,
        }
    }
}

pub(crate) struct TxCall {
    pub(crate) stream_id: StreamId,
    dmrd_seq: u8,
    vseq: VoiceSeq,
    pcm_buf: Vec<PcmFrame>,
    pub(crate) started: Instant,
    /// When keyed FM audio last arrived; drives `fm_idle_timeout`.
    pub(crate) last_audio: Instant,
    /// Headers waiting for their burst slots, and voice held behind
    /// them; handed to the call's `TxTail`.
    pub(crate) pacer: TxPacer,
    /// Pre-encoded embedded-LC fragment sets cycled across
    /// superframes.  Without a Talker Alias, one entry: the voice LC.
    /// With one, the voice LC alternates with each TA LC in turn (V,
    /// H, V, B1, V, B2, V, B3), so the voice LC, which late entry
    /// needs, airs every other superframe however long the alias.
    /// Each fragment-set has 4 entries for voice bursts B-E.  Burst F
    /// uses LCSS=0 null EMB; burst A carries the sync pattern.
    pub(crate) lc_rotation: Vec<[[u8; 4]; 4]>,
    /// Counts completed superframes since TX start (each superframe
    /// = 6 voice bursts).  Indexes `lc_rotation` so the consumed LC
    /// alternates round-robin; advances when vseq wraps from F to A.
    pub(crate) superframe_idx: u32,
}

/// Encoded voice burst plus its per-frame transcode times (stats).
type VoiceBurst = ([u8; PACKET_SIZE], [Duration; FRAMES_PER_BURST]);

/// A TX DMRD packet bound for the outbound queue.
enum TxPacket {
    /// Voice LC header or terminator: queued as control.
    Control {
        pkt: [u8; PACKET_SIZE],
        kind: &'static str,
    },
    /// Voice burst: subject to the outbound voice budget.
    Voice(VoiceBurst),
}

/// Releases a TX call's packets in order.  Control packets (voice
/// LC headers, terminator) take one burst slot (`BURST_INTERVAL`)
/// each, as a radio keys them on air; MMDVMHost queues its 3 RF
/// headers into the modem's slot queue the same way.  During the call
/// voice is not paced: bursts held behind the headers go back to back
/// right after the last one, later bursts as soon as they are ready.
/// In the tail (`pace_voice`) every packet takes a slot.
pub(crate) struct TxPacer {
    /// Packets waiting, in wire order.
    queue: VecDeque<TxPacket>,
    /// Earliest time the next paced packet may go: one slot after
    /// the last packet released.
    pub(crate) next_send: Instant,
    /// Voice takes a slot too (call tail), not just control.
    pace_voice: bool,
}

impl TxPacer {
    fn new(now: Instant) -> Self {
        Self {
            queue: VecDeque::new(),
            next_send: now,
            pace_voice: false,
        }
    }

    fn paced(&self, pkt: &TxPacket) -> bool {
        self.pace_voice || matches!(pkt, TxPacket::Control { .. })
    }

    /// `pkt` back if it may go now, else queue it behind the rest.
    fn offer(&mut self, pkt: TxPacket, now: Instant) -> Option<TxPacket> {
        if self.queue.is_empty() && (!self.paced(&pkt) || now >= self.next_send) {
            self.next_send = now + BURST_INTERVAL;
            return Some(pkt);
        }
        self.queue.push_back(pkt);
        None
    }

    /// The next queued packet, if it may go now.
    fn pop_due(&mut self, now: Instant) -> Option<TxPacket> {
        let paced = self.paced(self.queue.front()?);
        if paced && now < self.next_send {
            return None;
        }
        let pkt = self.queue.pop_front()?;
        self.next_send = if paced {
            // Anchored on schedule so wake-up jitter does not
            // accumulate, but never in the past: a late wake must not
            // release the rest as a clump.
            (self.next_send + BURST_INTERVAL).max(now)
        } else {
            now + BURST_INTERVAL
        };
        Some(pkt)
    }

    /// When the next queued packet is due; `None` if none is queued.
    pub(crate) fn deadline(&self) -> Option<Instant> {
        (!self.queue.is_empty()).then_some(self.next_send)
    }

    /// Queued voice bursts.
    fn voice_backlog(&self) -> usize {
        self.queue
            .iter()
            .filter(|p| matches!(p, TxPacket::Voice(_)))
            .count()
    }

    /// Drop the oldest queued voice burst; `true` if there was one.
    fn drop_oldest_voice(&mut self) -> bool {
        let Some(i) = self
            .queue
            .iter()
            .position(|p| matches!(p, TxPacket::Voice(_)))
        else {
            return false;
        };
        self.queue.remove(i);
        true
    }
}

/// A TX call that has ended (unkey or timeout) whose remaining
/// packets are still being paced out: any headers and voice the call
/// had queued, the silence-padded partial burst, the encoder's
/// lookahead tail, and last the terminator.  Paced so the tail
/// reaches the network at on-air rate rather than as a clump.
pub(crate) struct TxTail {
    stream_id: StreamId,
    /// Never empty until the terminator, always last, is released.
    pub(crate) pacer: TxPacer,
    reason: TerminationReason,
}

/// An RX stream that ended normally; its late packets are dropped
/// until `until`.
struct EndedRxStream {
    stream_id: StreamId,
    until: Instant,
}

/// Where `route_rx_stream` sends an inbound header or voice burst.
enum RxRoute {
    /// Belongs to the active RX call.
    Active,
    /// No active RX call (any left was ended): start one.
    Start,
    /// Another stream holds the call, or the stream already ended.
    Ignore,
}

pub(crate) enum PttState {
    Idle,
    Rx(RxCall),
    RxHang(Instant),
    Tx(TxCall),
    TxTail(TxTail),
}

/// Best-effort stats producer.  `None` channel means stats are
/// disabled (no allocation, no timing); `try_send` drops on full so
/// the voice path never backpressures on the stats consumer.
struct StatsEmitter {
    tx: Option<mpsc::Sender<StatsEvent>>,
}

impl StatsEmitter {
    fn new(tx: Option<mpsc::Sender<StatsEvent>>) -> Self {
        Self { tx }
    }

    fn voice_frame(&self, dir: CallDirection, transcode: Duration) {
        self.send(StatsEvent::VoiceFrame { dir, transcode });
    }

    fn frames_dropped(&self, dir: CallDirection, frames: usize) {
        let frames = u32::try_from(frames).unwrap_or(u32::MAX);
        self.send(StatsEvent::Drop { dir, frames });
    }

    fn call_start(
        &self,
        dir: CallDirection,
        src_id: dmr_types::SubscriberId,
        destination: dmr_types::Destination,
        slot: dmr_types::Slot,
    ) {
        self.send(StatsEvent::CallStart {
            dir,
            src_id,
            destination,
            slot,
        });
    }

    fn call_end(&self, dir: CallDirection, reason: TerminationReason) {
        self.send(StatsEvent::CallEnd { dir, reason });
    }

    fn send(&self, evt: StatsEvent) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(evt);
        }
    }
}

pub(crate) struct PttMachine {
    config: VoiceConfig,
    /// Owns the codec; every codec call goes through it, in order.
    codec: CodecThread,
    /// Codec calls after cancel run until this deadline
    /// (`config.shutdown_drain` from the first of: on_shutdown, or a
    /// codec call seeing cancel), then return `Cancelled`.  `OnceLock`, not `Cell`: handler futures borrow
    /// `&self` across awaits and must stay `Send`.
    shutdown_deadline: OnceLock<Instant>,
    /// Set once by `fatal_vocoder`; `voice_task` reports it as an
    /// error so the process exits non-zero.  `OnceLock` for the same
    /// `&self` + `Send` reason as `shutdown_deadline`.
    codec_failure: OnceLock<String>,
    audio_tx: mpsc::Sender<AudioFrame>,
    /// Single ordered DMRD queue to the network; see `outbound`.
    dmrd_out: DmrdOutSender,
    /// Out-of-band call metadata events destined for USRP TEXT
    /// frames (the bridge layer encodes to JSON).  try_send'd
    /// without backpressure: dropping a metadata frame is preferable
    /// to stalling the voice path.
    metadata_tx: mpsc::Sender<MetaEvent>,
    /// Best-effort stats producer.  Wraps the optional sender +
    /// per-variant helpers so call sites don't repeat the
    /// `StatsEvent::Foo { dir, ... }` literal everywhere.
    stats: StatsEmitter,
    /// Optional resolver from on-air DMR ID to (callsign, first-name).
    /// `None` skips enrichment; the JSON omits `call` / `name`.
    callsign_lookup: Option<CallsignLookup>,
    cancel: CancellationToken,
    pub(crate) state: PttState,
    /// `Some` while TX is locked out.  Set when a TX call hits
    /// `tx_timeout`; cleared by the next FM unkey, by keyed audio
    /// arriving after `fm_idle_timeout` without any (the key was
    /// released but its unkey lost), or by keyed audio once the
    /// lockout has lasted `tx_lockout_max`.  While set, keyed FM audio
    /// is dropped so a stuck PTT can't re-key the network in
    /// `tx_timeout`-long chunks.  Kept orthogonal to `state` (not a
    /// `PttState` variant) so inbound DMR RX still proceeds as from
    /// Idle during lockout without an RX call silently clearing it.
    /// A Homebrew session reset leaves it alone: a stuck key is an FM
    /// side fault, unrelated to the DMR network.
    pub(crate) tx_lockout: Option<TxLockout>,
    /// Last RX stream that ended normally, while its holdoff lasts.
    /// Orthogonal to `state` so it survives RxHang -> Idle.
    ended_rx: Option<EndedRxStream>,
    diag: crate::diagnostics::CallDiagnostics,
}

impl PttMachine {
    pub(crate) fn new(
        config: VoiceConfig,
        diagnostics: PttDiagnostics,
        vocoder: Codec,
        outputs: VoiceOutputs,
        callsign_lookup: Option<CallsignLookup>,
        cancel: CancellationToken,
    ) -> Self {
        let VoiceOutputs {
            audio: audio_tx,
            dmrd: dmrd_out,
            metadata: metadata_tx,
            stats: stats_tx,
        } = outputs;
        let diag = crate::diagnostics::CallDiagnostics::new(diagnostics.pcm_record_dir);
        // Validate the configured callsign once: a non-empty value
        // that the TA encoder rejects (non-ASCII or >31 chars) means
        // outbound calls will silently emit no Talker Alias.  Warn at
        // construction so the operator notices instead of wondering
        // why their callsign never reaches the listener.
        if !config.callsign.is_empty()
            && talker_alias::encode_talker_alias_lcs(&config.callsign).is_empty()
        {
            warn!(
                callsign = %config.callsign,
                "TA disabled: callsign must be ASCII and <=31 chars",
            );
        }
        Self {
            config,
            codec: CodecThread::spawn(vocoder),
            shutdown_deadline: OnceLock::new(),
            codec_failure: OnceLock::new(),
            audio_tx,
            dmrd_out,
            metadata_tx,
            stats: StatsEmitter::new(stats_tx),
            callsign_lookup,
            cancel,
            state: PttState::Idle,
            tx_lockout: None,
            ended_rx: None,
            diag,
        }
    }

    // --- Diagnostic recording + level accumulator lifecycle.
    //     Strictly diagnostic concerns: vocoder reset stays in
    //     `on_ptt_up()` and is the caller's separate responsibility.

    fn on_tx_call_start(&mut self, stream_id: StreamId) {
        self.diag.on_tx_start(stream_id);
    }

    fn on_tx_call_end(&mut self, stream_id: StreamId) {
        self.diag.on_tx_end(stream_id);
    }

    fn on_rx_call_start(&mut self, stream_id: StreamId) {
        self.diag.on_rx_start(stream_id);
    }

    fn on_rx_call_end(&mut self, stream_id: StreamId) {
        self.diag.on_rx_end(stream_id);
    }

    fn record_tx_frame(&mut self, pcm: &PcmFrame) {
        self.diag.record_tx_pcm(pcm);
    }

    /// Build + try_send a `MetaEvent::Call` for the given inbound
    /// DMRD packet.  Drops on full channel; metadata is best-effort
    /// and must never backpressure voice.
    fn emit_call_metadata(&self, pkt: &Dmrd) {
        let (call, name) = match self.callsign_lookup.as_ref().and_then(|f| f(pkt.src_id)) {
            Some((c, n)) => {
                let call = if c.is_empty() { None } else { Some(c) };
                let name = if n.is_empty() { None } else { Some(n) };
                (call, name)
            }
            None => (None, None),
        };
        let meta = CallMetadata {
            dmr_id: pkt.src_id,
            destination: pkt.destination,
            slot: pkt.slot,
            cc: self.config.color_code,
            call,
            name,
        };
        let _ = self.metadata_tx.try_send(MetaEvent::Call(meta));
    }

    /// try_send a `MetaEvent::Clear` to clear the active-call
    /// metadata at end of call.  Drops on full channel.
    fn emit_clear_metadata(&self) {
        let _ = self.metadata_tx.try_send(MetaEvent::Clear);
    }

    /// Take the current PTT state by value, leaving `Idle` in its
    /// place.  Replaces the `std::mem::replace(&mut self.state,
    /// PttState::Idle)` idiom at four call sites.
    fn take_state(&mut self) -> PttState {
        std::mem::replace(&mut self.state, PttState::Idle)
    }

    /// Deadline for the outer select-loop's sleep_until.  Idle uses a
    /// far-future sentinel since no timeout work is pending.
    pub(crate) fn deadline(&self) -> Instant {
        match &self.state {
            PttState::Rx(rx) => rx.last_voice + self.config.stream_timeout,
            PttState::RxHang(dl) => *dl,
            PttState::Tx(tx) => {
                let timeout = (tx.started + self.config.tx_timeout)
                    .min(tx.last_audio + self.config.fm_idle_timeout);
                tx.pacer.deadline().map_or(timeout, |due| due.min(timeout))
            }
            PttState::TxTail(tail) => tail.pacer.next_send,
            PttState::Idle => Instant::now() + Duration::from_secs(3600),
        }
    }

    // --- Vocoder (codec thread + shutdown budget) ---

    /// Codec thread died (a codec call panicked): chip protocol state
    /// is mid-frame and decoder predictor history is corrupt.  Cancel
    /// the task so `voice_task` exits via `on_shutdown` and peers see
    /// a clean call-end before the supervisor restarts us.
    fn fatal_vocoder(&self, what: &str) {
        let _ = self.codec_failure.set(what.to_owned());
        if !self.cancel.is_cancelled() {
            tracing::error!("vocoder unusable: {what}; cancelling voice_task");
            self.cancel.cancel();
        }
    }

    /// Why the codec became unusable, if it did.
    pub(crate) fn codec_failure(&self) -> Option<&str> {
        self.codec_failure.get().map(String::as_str)
    }

    /// End of the post-cancel codec budget; fixed on first call.
    fn shutdown_deadline(&self) -> Instant {
        *self
            .shutdown_deadline
            .get_or_init(|| Instant::now() + self.config.shutdown_drain)
    }

    /// Run `op` on the codec thread and await the result.  After
    /// cancel, calls still run (so `on_shutdown` can play out tails)
    /// until `shutdown_deadline`; past it they return `Cancelled`,
    /// so a wedged backend cannot hold up exit.  A dead codec thread
    /// is fatal (`fatal_vocoder`) and surfaces as `on_panic`.
    async fn run_codec<T: Send + 'static>(
        &self,
        what: &'static str,
        on_panic: fn(String) -> VocoderError,
        op: impl FnOnce(&mut Codec) -> Result<T, VocoderError> + Send + 'static,
    ) -> Result<T, VocoderError> {
        if self.cancel.is_cancelled() && Instant::now() >= self.shutdown_deadline() {
            return Err(VocoderError::Cancelled);
        }
        let budget = async {
            self.cancel.cancelled().await;
            tokio::time::sleep_until(self.shutdown_deadline()).await;
        };
        tokio::select! {
            biased;
            reply = self.codec.call(op) => reply.unwrap_or_else(|_| {
                self.fatal_vocoder(&format!("{what} panic"));
                Err(on_panic("vocoder panic".into()))
            }),
            () = budget => Err(VocoderError::Cancelled),
        }
    }

    /// Queue `op` on the codec thread without waiting; later calls
    /// run after it.  A dead codec thread is fatal.
    fn post_codec(&self, what: &'static str, op: impl FnOnce(&mut Codec) + Send + 'static) {
        if self.codec.post(op).is_err() {
            self.fatal_vocoder(&format!("{what}: codec thread gone"));
        }
    }

    /// `ambe = Some(frame)` decodes a real frame; `None` is a
    /// known-missing slot in the stream (RX seq gap), so the
    /// vocoder advances state and synthesizes compensation.
    async fn decode(&self, ambe: Option<AmbeFrame>) -> Result<PcmFrame, VocoderError> {
        self.run_codec("decode", VocoderError::Decode, move |c| {
            c.decode(ambe.as_ref())
        })
        .await
    }

    async fn encode(&self, pcm: PcmFrame) -> Result<AmbeFrame, VocoderError> {
        self.run_codec("encode", VocoderError::Encode, move |c| c.encode(&pcm))
            .await
    }

    /// Play out the decoder's lookahead tail on `stream_id`.  Must run
    /// before the next `on_ptt_up`, whose reset discards the tail.
    async fn flush_decoder_tail(&mut self, stream_id: StreamId) {
        let tail = self
            .run_codec("decoder flush", VocoderError::Decode, |c| {
                c.decoder().flush()
            })
            .await
            .unwrap_or_else(|e| {
                warn!(stream_id = %stream_id, "decoder flush: {e}");
                Vec::new()
            });
        for pcm in &tail {
            crate::diagnostics::record_pcm(
                &mut self.diag.rx_recorder,
                &mut self.diag.rx_levels,
                pcm,
                "rx",
            );
        }
        if !tail.is_empty() {
            match self.audio_tx.try_reserve_many(tail.len()) {
                Ok(permits) => {
                    for (permit, pcm) in permits.zip(tail) {
                        permit.send(make_voice_frame(pcm, stream_id));
                    }
                }
                Err(_) => {
                    warn!(stream_id = %stream_id, "audio tx channel full, dropping decoder tail");
                    self.stats
                        .frames_dropped(CallDirection::DmrToFm, tail.len());
                }
            }
        }
    }

    /// End an RX call; every RX end (terminator, stream timeout,
    /// stream change, shutdown) goes through here.  Clears FM
    /// metadata, reports the call end, plays out the decoder tail,
    /// closes per-call diagnostics, then unkeys FM.  The caller sets
    /// the next state.
    async fn end_rx_call(&mut self, rx: RxCall, reason: TerminationReason) {
        // Not after a stream timeout: that stream was silent, and if
        // it resumes it is live again, not a reordered straggler.
        if reason == TerminationReason::Normal {
            self.ended_rx = Some(EndedRxStream {
                stream_id: rx.stream_id,
                until: Instant::now() + ENDED_STREAM_HOLDOFF,
            });
        }
        self.emit_clear_metadata();
        self.stats.call_end(CallDirection::DmrToFm, reason);
        self.flush_decoder_tail(rx.stream_id).await;
        self.on_rx_call_end(rx.stream_id);
        let _ = self
            .audio_tx
            .send(make_unkey_frame(Some(rx.stream_id)))
            .await;
    }

    /// Start an RX call on `pkt`'s stream.  `last_seq` seeds gap
    /// detection: `None` for a header (its seq is no baseline),
    /// `Some` for an implicit start on a voice burst.
    fn start_rx_call(&mut self, pkt: &Dmrd, last_seq: Option<u8>) {
        self.stats.call_start(
            CallDirection::DmrToFm,
            pkt.src_id,
            pkt.destination,
            pkt.slot,
        );
        self.on_ptt_up();
        self.warm_decoder_cache();
        self.on_rx_call_start(pkt.stream_id);
        self.emit_call_metadata(pkt);
        self.state = PttState::Rx(RxCall {
            stream_id: pkt.stream_id,
            last_voice: Instant::now(),
            last_seq,
        });
    }

    /// Route an inbound header or voice burst by stream.  Drops late
    /// packets of a recently ended stream and, while the active
    /// stream is live (`STREAM_LOCK`), voice of any other.  A header
    /// from another stream, or its voice past the lock, takes over:
    /// the active call ends so the new one starts clean.  Headers skip
    /// the lock so a call following a lost terminator loses no audio;
    /// contention then costs one switch, not one per burst.
    async fn route_rx_stream(&mut self, pkt: &Dmrd) -> RxRoute {
        let now = Instant::now();
        if self
            .ended_rx
            .as_ref()
            .is_some_and(|e| e.stream_id == pkt.stream_id && now < e.until)
        {
            debug!(stream_id = %pkt.stream_id, "RX ignoring ended stream");
            return RxRoute::Ignore;
        }
        let PttState::Rx(rx) = &self.state else {
            return RxRoute::Start;
        };
        if rx.stream_id == pkt.stream_id {
            return RxRoute::Active;
        }
        let header = pkt.burst == Burst::Data(DataType::VoiceLcHeader);
        if !header && now < rx.last_voice + STREAM_LOCK {
            debug!(
                active = %rx.stream_id,
                other = %pkt.stream_id,
                "RX ignoring other stream"
            );
            return RxRoute::Ignore;
        }
        info!(old = %rx.stream_id, new = %pkt.stream_id, "RX stream change");
        let PttState::Rx(rx) = self.take_state() else {
            unreachable!("just matched Rx");
        };
        self.end_rx_call(rx, TerminationReason::Normal).await;
        RxRoute::Start
    }

    /// Hook fired at every PTT-up boundary -- both TX (new TxCall)
    /// and RX (new stream-id, including implicit start from
    /// Idle/RxHang).
    /// Queued, not awaited: the codec thread runs it before any
    /// later encode / decode.
    fn on_ptt_up(&self) {
        self.post_codec("on_ptt_up", Codec::reset);
    }

    /// Queued like `on_ptt_up`.
    fn warm_decoder_cache(&self) {
        self.post_codec("warm_decoder_cache", Codec::warm_cache);
    }

    // --- TX burst builders ---

    /// Build the call's voice LC header or terminator DMRD packet and
    /// advance `tx`'s dmrd_seq.
    fn build_tx_lc(&self, tx: &mut TxCall, kind: VoiceLcKind) -> [u8; PACKET_SIZE] {
        let lc = build_voice_lc(self.config.destination, self.config.src_id, kind);
        let burst = build_data_burst(
            &lc,
            kind.data_type(),
            self.config.color_code.value(),
            &BS_DATA_SYNC,
        );
        let pkt = build_dmrd(
            tx.dmrd_seq,
            &self.config,
            tx.stream_id,
            Burst::Data(kind.data_type()),
            burst,
        );
        tx.dmrd_seq = tx.dmrd_seq.wrapping_add(1);
        pkt.serialize()
    }

    async fn build_tx_voice(
        &mut self,
        pcm: &[PcmFrame; FRAMES_PER_BURST],
        tx: &mut TxCall,
    ) -> Option<([u8; PACKET_SIZE], [Duration; FRAMES_PER_BURST])> {
        let mut ambe = [AmbeFrame::default(); FRAMES_PER_BURST];
        let mut transcode_times = [Duration::ZERO; FRAMES_PER_BURST];
        for (i, frame) in pcm.iter().enumerate() {
            let t0 = Instant::now();
            match self.encode(*frame).await {
                Ok(encoded) => {
                    ambe[i] = encoded;
                    transcode_times[i] = t0.elapsed();
                    if transcode_times[i] > TRANSCODE_BUDGET {
                        warn!(
                            stream_id = %tx.stream_id,
                            elapsed_ms = transcode_times[i].as_millis(),
                            "fm_to_dmr encode over 20ms budget"
                        );
                    }
                    self.diag.record_tx_ambe(&encoded);
                }
                Err(e) => {
                    warn!(vseq = tx.vseq.index(), sub = i, "encode error: {e}");
                    return None;
                }
            }
        }
        Some((self.build_voice_burst(&ambe, tx), transcode_times))
    }

    /// Wrap 3 channel-coded AMBE frames in a DMR voice burst with the
    /// vseq-correct sync/EMB section, build the DMRD packet, and
    /// advance `tx`'s vseq + dmrd_seq + superframe_idx.  Burst A
    /// carries `BS_VOICE_SYNC`; bursts B-E carry embedded-LC fragments
    /// 0..3 with LCSS 1/3/3/2 per ETSI TS 102 361-1; burst F carries
    /// null EMB.
    fn build_voice_burst(
        &self,
        ambe: &[AmbeFrame; FRAMES_PER_BURST],
        tx: &mut TxCall,
    ) -> [u8; PACKET_SIZE] {
        let sync = match tx.vseq {
            VoiceSeq::A => BS_VOICE_SYNC,
            n @ (VoiceSeq::B | VoiceSeq::C | VoiceSeq::D | VoiceSeq::E) => {
                // B carries fragment 0.
                let fragment_idx = usize::from(n.index() - VoiceSeq::B.index());
                let lc_idx = (tx.superframe_idx as usize) % tx.lc_rotation.len();
                build_emb_section(
                    self.config.color_code.value(),
                    lcss_for_fragment(fragment_idx),
                    &tx.lc_rotation[lc_idx][fragment_idx],
                )
            }
            VoiceSeq::F => build_null_emb(self.config.color_code.value()),
        };
        let burst = assemble_burst(ambe, &sync);
        let kind = match tx.vseq {
            VoiceSeq::A => Burst::VoiceSync,
            n => Burst::Voice(n),
        };
        let pkt = build_dmrd(tx.dmrd_seq, &self.config, tx.stream_id, kind, burst);
        tx.dmrd_seq = tx.dmrd_seq.wrapping_add(1);
        let next_vseq = tx.vseq.next();
        if next_vseq == VoiceSeq::A {
            tx.superframe_idx = tx.superframe_idx.wrapping_add(1);
        }
        tx.vseq = next_vseq;
        pkt.serialize()
    }

    /// try_send + warn-on-full for DMRD voice (bounded voice budget).
    /// Never awaits: if `homebrew_client::run` is in reconnect backoff,
    /// nothing is draining `dmrd_out` for up to BACKOFF_MAX (60 s),
    /// and `connect_once` drains stale packets on reconnect anyway.
    /// Blocking here would freeze the whole voice task -- both
    /// directions, since `voice_task` is single-threaded over its
    /// select loop.
    ///
    /// Folds in stats emission so frame counts stay in lockstep with
    /// what reaches the wire: VoiceFrame on success, Drop on full.
    fn try_send_voice_dmrd(&self, (pkt, transcode_times): VoiceBurst) {
        if let Err(e) = self.dmrd_out.try_send_voice(pkt) {
            warn!("tx_voice: {e}, dropping packet");
            self.stats
                .frames_dropped(CallDirection::FmToDmr, FRAMES_PER_BURST);
        } else {
            for t in transcode_times {
                self.stats.voice_frame(CallDirection::FmToDmr, t);
            }
        }
    }

    /// Emit a FRAMES_PER_BURST Drop event for an encode failure (whole
    /// burst lost; per-frame transcode latencies are not recorded for
    /// the partial-success prefix because the listener never hears it).
    fn drop_burst_fm_to_dmr(&self) {
        self.stats
            .frames_dropped(CallDirection::FmToDmr, FRAMES_PER_BURST);
    }

    /// Headers and terminators define call boundaries.  Queued as
    /// control on the same FIFO as voice (so a terminator can never
    /// overtake the last burst), but exempt from the voice budget so
    /// they are never dropped by bursty voice traffic.
    fn send_control_dmrd(&self, pkt: [u8; PACKET_SIZE], kind: &'static str) {
        if let Err(e) = self.dmrd_out.send_control(pkt) {
            warn!(kind, "{e}");
        }
    }

    fn send_tx_packet(&self, pkt: TxPacket) {
        match pkt {
            TxPacket::Control { pkt, kind } => self.send_control_dmrd(pkt, kind),
            TxPacket::Voice(burst) => self.try_send_voice_dmrd(burst),
        }
    }

    /// Send `pkt` now if its burst slot has come, else queue it.
    fn pace_tx_packet(&self, pacer: &mut TxPacer, pkt: TxPacket) {
        if let Some(pkt) = pacer.offer(pkt, Instant::now()) {
            self.send_tx_packet(pkt);
        }
    }

    /// End of a TX call: encode the partial burst (silence-padded),
    /// then the encoder's lookahead tail, if any, as further bursts
    /// padded with the AMBE silence frame.  Returns them in wire
    /// order, all to precede the caller's terminator.
    async fn flush_tx(&mut self, tx: &mut TxCall) -> VecDeque<VoiceBurst> {
        let mut bursts = VecDeque::new();
        if !tx.pcm_buf.is_empty() {
            tx.pcm_buf.resize(FRAMES_PER_BURST, SILENCE);
            let pcm: [PcmFrame; FRAMES_PER_BURST] = tx.pcm_buf[..FRAMES_PER_BURST]
                .try_into()
                .expect("sliced to FRAMES_PER_BURST");
            tx.pcm_buf.clear();
            for frame in &pcm {
                self.record_tx_frame(frame);
            }
            match self.build_tx_voice(&pcm, tx).await {
                Some(burst) => bursts.push_back(burst),
                None => self.drop_burst_fm_to_dmr(),
            }
        }
        let t0 = Instant::now();
        let tail = match self
            .run_codec("encoder flush", VocoderError::Encode, |c| {
                c.encoder().flush()
            })
            .await
        {
            Ok(tail) => tail,
            Err(e) => {
                warn!(stream_id = %tx.stream_id, "encoder flush: {e}");
                return bursts;
            }
        };
        if tail.is_empty() {
            return bursts;
        }
        let per_frame = t0.elapsed() / u32::try_from(tail.len()).unwrap_or(u32::MAX);
        for chunk in tail.chunks(FRAMES_PER_BURST) {
            let mut ambe = [*SILENCE_FRAME; FRAMES_PER_BURST];
            ambe[..chunk.len()].copy_from_slice(chunk);
            for frame in &ambe {
                self.diag.record_tx_ambe(frame);
            }
            let pkt = self.build_voice_burst(&ambe, tx);
            bursts.push_back((pkt, [per_frame; FRAMES_PER_BURST]));
        }
        bursts
    }

    /// End a TX call: encode what is left and build the terminator.
    /// The caller paces the returned tail (`PttState::TxTail`) or
    /// releases it at once (`drain_tx_tail`).
    async fn end_tx_call(&mut self, mut tx: TxCall, reason: TerminationReason) -> TxTail {
        let voice = self.flush_tx(&mut tx).await;
        let terminator = self.build_tx_lc(&mut tx, VoiceLcKind::Terminator);
        let mut pacer = tx.pacer;
        pacer.pace_voice = true;
        pacer.queue.extend(voice.into_iter().map(TxPacket::Voice));
        pacer.queue.push_back(TxPacket::Control {
            pkt: terminator,
            kind: "tx_terminator",
        });
        // Next burst slot, or now if that slot has passed (e.g.
        // FM-idle end).
        pacer.next_send = pacer.next_send.max(Instant::now());
        TxTail {
            stream_id: tx.stream_id,
            pacer,
            reason,
        }
    }

    /// Call-end bookkeeping once the terminator is queued.
    fn finish_tx_tail(&mut self, tail: &TxTail) {
        info!(
            stream_id = %tail.stream_id,
            reason = tail.reason.as_str(),
            "TX terminator"
        );
        self.stats.call_end(CallDirection::FmToDmr, tail.reason);
        self.on_tx_call_end(tail.stream_id);
    }

    /// Release the rest of the tail unpaced: on shutdown (drains must
    /// finish within budget) or when the next over keys up.
    fn drain_tx_tail(&mut self, mut tail: TxTail) {
        for pkt in std::mem::take(&mut tail.pacer.queue) {
            self.send_tx_packet(pkt);
        }
        self.finish_tx_tail(&tail);
    }

    // --- Event handlers ---

    pub(crate) async fn on_control(&mut self, event: ControlEvent) {
        match event {
            ControlEvent::NetworkReset => self.on_network_reset().await,
        }
    }

    async fn on_network_reset(&mut self) {
        // The prior session's queued DMRD is gone; what remains of a
        // TX call (or its tail) would reach the new session headerless.
        let stream_id = match self.take_state() {
            PttState::Tx(tx) => {
                warn!(
                    stream_id = %tx.stream_id,
                    buffered_pcm = tx.pcm_buf.len(),
                    "Homebrew session reset during TX; restarting call on next audio"
                );
                tx.stream_id
            }
            PttState::TxTail(tail) => {
                warn!(
                    stream_id = %tail.stream_id,
                    "Homebrew session reset during TX tail; tail dropped"
                );
                tail.stream_id
            }
            other => {
                self.state = other;
                return;
            }
        };
        self.stats
            .call_end(CallDirection::FmToDmr, TerminationReason::NetworkReset);
        self.on_tx_call_end(stream_id);
    }

    pub(crate) async fn on_dmrd(&mut self, pkt: &Dmrd) {
        if self.config.gateway == Direction::FmToDmr {
            return;
        }
        if !matches_config(pkt, &self.config) {
            return;
        }
        if matches!(self.state, PttState::Tx(_) | PttState::TxTail(_)) {
            return;
        }

        match pkt.burst {
            Burst::Data(DataType::VoiceLcHeader) => {
                // BM (and most DMR masters) sends 3 redundant voice
                // headers per call for FEC; suppress the duplicates so
                // the log + metadata emission fire once per stream.
                let RxRoute::Start = self.route_rx_stream(pkt).await else {
                    return;
                };
                info!(
                    stream_id = %pkt.stream_id,
                    src_id = pkt.src_id.as_u32(),
                    dst_id = pkt.destination.as_u32(),
                    "RX header"
                );
                check_voice_lc(pkt, VoiceLcKind::Header);
                self.start_rx_call(pkt, None);
            }
            Burst::Data(DataType::TerminatorWithLc) => {
                // matches! ends the immutable borrow on self.state before
                // we need to mutate it; an if-let binding would linger.
                let same_stream =
                    matches!(&self.state, PttState::Rx(rx) if rx.stream_id == pkt.stream_id);
                if same_stream {
                    info!(stream_id = %pkt.stream_id, "RX terminator");
                    check_voice_lc(pkt, VoiceLcKind::Terminator);
                    let PttState::Rx(rx) = self.take_state() else {
                        unreachable!("just matched Rx");
                    };
                    self.end_rx_call(rx, TerminationReason::Normal).await;
                    self.state = PttState::RxHang(Instant::now() + self.config.hang_time);
                }
            }
            Burst::Voice(_) | Burst::VoiceSync => {
                // Continue the current Rx stream, or (Idle / RxHang /
                // after ending a different stream) start one
                // implicitly.  Tx already excluded above.
                let mut seq_gap: u8 = 0;
                match self.route_rx_stream(pkt).await {
                    RxRoute::Ignore => return,
                    RxRoute::Start => {
                        debug!(stream_id = %pkt.stream_id, "RX implicit start");
                        self.start_rx_call(pkt, Some(pkt.seq));
                    }
                    RxRoute::Active => {
                        let PttState::Rx(rx) = &mut self.state else {
                            unreachable!("Active is only returned in Rx");
                        };
                        if let Some(last) = rx.last_seq {
                            // Wrapping delta to expected (last+1): 0 =
                            // in order; below SEQ_BEHIND = gap.
                            let delta = pkt.seq.wrapping_sub(last.wrapping_add(1));
                            if delta >= SEQ_BEHIND {
                                debug!(
                                    stream_id = %pkt.stream_id,
                                    seq = pkt.seq,
                                    last_seq = last,
                                    "RX dropping late or duplicate voice"
                                );
                                return;
                            }
                            seq_gap = delta;
                        }
                        rx.last_seq = Some(pkt.seq);
                        rx.last_voice = Instant::now();
                    }
                }
                if seq_gap > 0 {
                    self.stats.frames_dropped(
                        CallDirection::DmrToFm,
                        FRAMES_PER_BURST * usize::from(seq_gap),
                    );
                }

                let ambe_frames = extract_ambe(&pkt.dmr_data);
                for frame in &ambe_frames {
                    self.diag.record_rx_ambe(frame);
                }
                let gap_frames = if seq_gap > GAP_BOUNDARY_PACKETS {
                    // Same stream, so no unkey, but the audio before
                    // the gap is complete: play out its decoder tail
                    // rather than let the reset discard it.
                    self.flush_decoder_tail(pkt.stream_id).await;
                    self.on_ptt_up();
                    0
                } else {
                    FRAMES_PER_BURST * seq_gap as usize
                };
                let total_frames = FRAMES_PER_BURST + gap_frames;
                // All-or-nothing reservation: per-frame try_send
                // would let some frames sneak in while later ones
                // dropped, producing an audible mid-burst gap.
                let mut permits = match self.audio_tx.try_reserve_many(total_frames) {
                    Ok(p) => p,
                    Err(_) => {
                        warn!(
                            stream_id = %pkt.stream_id,
                            "audio tx channel full, dropping voice burst"
                        );
                        self.stats
                            .frames_dropped(CallDirection::DmrToFm, FRAMES_PER_BURST);
                        return;
                    }
                };
                // Take recorder + levels out of self so the per-
                // frame work doesn't need `&mut self` while
                // `permits` holds a shared borrow on self.audio_tx.
                let mut rx_rec = self.diag.rx_recorder.take();
                let mut rx_acc = std::mem::take(&mut self.diag.rx_levels);
                for _ in 0..gap_frames {
                    let permit = permits.next().expect("reserved gap-fill permit");
                    let t0 = Instant::now();
                    match self.decode(None).await {
                        Ok(pcm) => {
                            let elapsed = t0.elapsed();
                            if elapsed > TRANSCODE_BUDGET {
                                warn!(
                                    stream_id = %pkt.stream_id,
                                    elapsed_ms = elapsed.as_millis(),
                                    "dmr_to_fm gap decode over 20ms budget"
                                );
                            }
                            crate::diagnostics::record_pcm(&mut rx_rec, &mut rx_acc, &pcm, "rx");
                            permit.send(make_voice_frame(pcm, pkt.stream_id));
                        }
                        Err(e) => {
                            warn!(stream_id = %pkt.stream_id, "lost-frame decode error: {e}");
                            // permit drops, releasing its slot.
                        }
                    }
                }
                for (i, ambe) in ambe_frames.iter().enumerate() {
                    let permit = permits.next().expect("reserved voice-burst permit");
                    let t0 = Instant::now();
                    match self.decode(Some(*ambe)).await {
                        Ok(pcm) => {
                            let elapsed = t0.elapsed();
                            if elapsed > TRANSCODE_BUDGET {
                                warn!(
                                    stream_id = %pkt.stream_id,
                                    elapsed_ms = elapsed.as_millis(),
                                    "dmr_to_fm decode over 20ms budget"
                                );
                            }
                            self.stats.voice_frame(CallDirection::DmrToFm, elapsed);
                            crate::diagnostics::record_pcm(&mut rx_rec, &mut rx_acc, &pcm, "rx");
                            permit.send(make_voice_frame(pcm, pkt.stream_id));
                        }
                        Err(e) => {
                            warn!(stream_id = %pkt.stream_id, sub = i, "decode error: {e}");
                            self.stats.frames_dropped(CallDirection::DmrToFm, 1);
                            // permit drops, releasing its slot.
                        }
                    }
                }
                self.diag.rx_recorder = rx_rec;
                self.diag.rx_levels = rx_acc;
            }
            Burst::Data(_) => {}
        }
    }

    pub(crate) async fn on_audio(&mut self, frame: &AudioFrame) {
        if self.config.gateway == Direction::DmrToFm {
            return;
        }

        let audio = match frame {
            AudioFrame::Voice { samples, .. } => *samples,
            AudioFrame::Unkey { .. } => {
                if self.tx_lockout.take().is_some() {
                    info!("TX lockout cleared by unkey");
                }
                // Unkey: if we were TX'ing, flush + terminator.  Stray
                // unkey while in Rx/RxHang/Idle is a no-op and must NOT
                // clobber state.
                if matches!(self.state, PttState::Tx(_)) {
                    let PttState::Tx(tx) = self.take_state() else {
                        unreachable!("just matched Tx");
                    };
                    self.state =
                        PttState::TxTail(self.end_tx_call(tx, TerminationReason::Normal).await);
                }
                return;
            }
        };

        let now = Instant::now();
        if let Some(lockout) = &mut self.tx_lockout {
            let max = self.config.tx_lockout_max;
            if now.duration_since(lockout.last_audio) >= self.config.fm_idle_timeout {
                self.tx_lockout = None;
                info!("TX lockout cleared: FM audio was idle");
            } else if !max.is_zero() && now.duration_since(lockout.since) >= max {
                self.tx_lockout = None;
                warn!("TX lockout expired after {max:?} with FM still keyed; allowing a new call");
            } else {
                lockout.last_audio = now;
                return;
            }
        }

        if matches!(self.state, PttState::Rx(_) | PttState::RxHang(_)) {
            return;
        }

        // Next over keyed up while the last one's tail is still being
        // paced out: release the rest now so the new call starts
        // without dropping its first audio.
        if matches!(self.state, PttState::TxTail(_)) {
            let PttState::TxTail(tail) = self.take_state() else {
                unreachable!("just matched TxTail");
            };
            self.drain_tx_tail(tail);
        }

        if matches!(self.state, PttState::Idle) {
            // Compute embedded LC fragments from the 72-bit LC body
            // (PF+FLCO+FID+opts+dst+src, no RS parity -- embedded LCs
            // carry a 5-bit CRC instead).
            let lc_body = build_voice_lc_body(self.config.destination, self.config.src_id);
            let voice_fragments = build_fragments(&lc_body);

            // Voice LC first, so the receiving radio identifies the
            // call before the TA.
            let ta_lcs = talker_alias::encode_talker_alias_lcs(&self.config.callsign);
            let lc_rotation = if ta_lcs.is_empty() {
                vec![voice_fragments]
            } else {
                ta_lcs
                    .iter()
                    .flat_map(|ta_bits| [voice_fragments, build_fragments(ta_bits)])
                    .collect()
            };

            let mut tx = TxCall {
                stream_id: new_stream_id(),
                dmrd_seq: 0,
                vseq: VoiceSeq::A,
                pcm_buf: Vec::with_capacity(FRAMES_PER_BURST),
                started: now,
                last_audio: now,
                pacer: TxPacer::new(now),
                lc_rotation,
                superframe_idx: 0,
            };
            info!(stream_id = %tx.stream_id, "TX header");
            self.on_ptt_up();
            self.on_tx_call_start(tx.stream_id);
            self.stats.call_start(
                CallDirection::FmToDmr,
                self.config.src_id,
                self.config.destination,
                self.config.slot,
            );
            // The first header goes now, the rest one per burst slot.
            for _ in 0..TX_HEADERS {
                let pkt = self.build_tx_lc(&mut tx, VoiceLcKind::Header);
                self.pace_tx_packet(
                    &mut tx.pacer,
                    TxPacket::Control {
                        pkt,
                        kind: "tx_header",
                    },
                );
            }
            tx.pcm_buf.push(audio);
            self.state = PttState::Tx(tx);
            return;
        }

        // Must be Tx now.  mem::replace to sidestep the borrow of
        // self.state that would otherwise block calls to self methods.
        let PttState::Tx(mut tx) = self.take_state() else {
            unreachable!("state was checked above");
        };
        if now >= tx.started + self.config.tx_timeout {
            // A steady audio backlog can keep voice_task's timeout arm
            // from firing; enforce the stuck-key limit here too.
            self.state = PttState::Tx(tx);
            self.on_timeout().await;
            return;
        }
        tx.last_audio = now;
        tx.pcm_buf.push(audio);
        if tx.pcm_buf.len() >= FRAMES_PER_BURST {
            let pcm: [PcmFrame; FRAMES_PER_BURST] = tx.pcm_buf[..FRAMES_PER_BURST]
                .try_into()
                .expect("sliced to FRAMES_PER_BURST");
            tx.pcm_buf.clear();
            for frame in &pcm {
                self.record_tx_frame(frame);
            }
            let vseq = tx.vseq.index();
            match self.build_tx_voice(&pcm, &mut tx).await {
                Some(burst) => {
                    if tx.pacer.voice_backlog() >= TX_VOICE_BACKLOG && tx.pacer.drop_oldest_voice()
                    {
                        warn!(stream_id = %tx.stream_id, "TX voice backlog full, dropping oldest burst");
                        self.drop_burst_fm_to_dmr();
                    }
                    debug!(stream_id = %tx.stream_id, vseq, "TX voice");
                    self.pace_tx_packet(&mut tx.pacer, TxPacket::Voice(burst));
                }
                None => self.drop_burst_fm_to_dmr(),
            }
        }
        self.state = PttState::Tx(tx);
    }

    pub(crate) async fn on_timeout(&mut self) {
        match self.take_state() {
            PttState::Rx(rx) => {
                warn!(stream_id = %rx.stream_id, "RX stream timeout");
                self.end_rx_call(rx, TerminationReason::StreamTimeout).await;
                self.state = PttState::RxHang(Instant::now() + self.config.hang_time);
            }
            PttState::RxHang(_) => {
                debug!("RX hang expired");
                // state already Idle from mem::replace.
            }
            PttState::Tx(mut tx) => {
                let now = Instant::now();
                if now >= tx.started + self.config.tx_timeout {
                    // Keyed audio is recent here (else the FM-idle
                    // timeout would have ended the call): a stuck key.
                    warn!(
                        stream_id = %tx.stream_id,
                        "TX timeout; locking out TX until unkey, FM idle or tx_lockout_max"
                    );
                    self.tx_lockout = Some(TxLockout::new(now));
                    self.state =
                        PttState::TxTail(self.end_tx_call(tx, TerminationReason::TxTimeout).await);
                } else if now >= tx.last_audio + self.config.fm_idle_timeout {
                    // Unkey lost (UDP drop, FM peer restart): end the
                    // call normally, no lockout.
                    warn!(stream_id = %tx.stream_id, "FM audio stopped without unkey");
                    self.state = PttState::TxTail(
                        self.end_tx_call(tx, TerminationReason::FmIdleTimeout).await,
                    );
                } else {
                    while let Some(pkt) = tx.pacer.pop_due(now) {
                        self.send_tx_packet(pkt);
                    }
                    self.state = PttState::Tx(tx);
                }
            }
            PttState::TxTail(mut tail) => {
                if let Some(pkt) = tail.pacer.pop_due(Instant::now()) {
                    self.send_tx_packet(pkt);
                }
                if tail.pacer.deadline().is_some() {
                    self.state = PttState::TxTail(tail);
                } else {
                    self.finish_tx_tail(&tail);
                }
            }
            PttState::Idle => {}
        }
    }

    pub(crate) async fn on_shutdown(&mut self) {
        // Anchor the codec budget now, not at the first codec call:
        // a later anchor would let codec work outlast the consumers'
        // drain, which starts at cancel.
        let _ = self.shutdown_deadline();
        match self.take_state() {
            PttState::Rx(rx) => {
                self.end_rx_call(rx, TerminationReason::Shutdown).await;
            }
            PttState::RxHang(_) => {
                // Clear was already emitted on the Rx -> RxHang
                // transition (terminator or stream timeout).  Just
                // make sure the FM peer ends up unkeyed.
                let _ = self.audio_tx.send(make_unkey_frame(None)).await;
            }
            // Unpaced: the consumers' drains are time-bounded.
            PttState::Tx(tx) => {
                let tail = self.end_tx_call(tx, TerminationReason::Shutdown).await;
                self.drain_tx_tail(tail);
            }
            PttState::TxTail(tail) => self.drain_tx_tail(tail),
            PttState::Idle => {}
        }
    }
}
