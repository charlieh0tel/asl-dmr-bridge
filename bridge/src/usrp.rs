//! Bridge between the USRP wire format (`usrp_wire`) and
//! `dmr_wire::audio::AudioFrame`.  rx_task strips the USRP-specific
//! fields (seq, talkgroup, FrameType) and forwards an AudioFrame to
//! `voice_task`; tx_task does the inverse, attaching wire fields and
//! pacing the voice frames out at 20 ms.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio::time::sleep_until;
use tracing::debug;
use tracing::info;
use tracing::warn;

use dmr_events::CallDirection;
use dmr_events::MetaEvent;
use dmr_events::StatsEvent;
use dmr_types::StreamId;
use dmr_wire::audio::AudioFrame;
use usrp_wire::Frame;
use usrp_wire::FrameType;
use usrp_wire::PACKET_SIZE;
use usrp_wire::RECV_SLACK;
use usrp_wire::VOICE_FRAME_INTERVAL;

use dsp::agc::AgcSummary;
use dsp::chain::Chain;
use dsp::chain::StageSummary;
use dsp::levels::LevelAccumulator;
use dsp::levels::fmt_dbfs;
use dsp::limiter::LimiterSummary;
use pcm_utils::wav::WavRecorder;

/// Receive USRP packets from the socket, strip the wire-only fields
/// (seq, talkgroup, frame_type), and forward the resulting
/// `AudioFrame` to `voice_task`.  Non-voice frame types (DTMF, text)
/// are dropped at this seam since the voice path doesn't consume them,
/// as are header-only keyups (no audio; the first voice frame keys
/// the call).
///
/// Voice frames are dropped (and counted) when `voice_task`'s channel
/// is full; unkeys wait for room instead.
///
/// Only packets whose source address matches `remote` are accepted;
/// everything else is dropped with a warn log.  ASL3 is the sole
/// peer in this bridge -- accepting voice from arbitrary senders
/// would let a network neighbor inject audio onto the DMR side.
///
/// `chain` (the FM->DMR audio chain) processes keyed voice samples in
/// place per frame, so the encoder sees the processed PCM.  It resets
/// at each call boundary so each new talker starts neutral: on unkey,
/// and on voice after a gap of more than `fm_idle_timeout` (the call
/// voice_task already ended for inactivity, e.g. a lost unkey).
/// Running here rather than in voice_task keeps both directions'
/// chains in one place; per-call stage summaries are emitted as
/// `call_agc dir=fm_to_dmr ...` etc.
///
/// `stats`, when `Some`, receives a `Drop` per frame lost to a full
/// voice_task channel so the per-call `drops=` count includes them.
#[expect(
    clippy::too_many_arguments,
    reason = "rx_task is the bridge's USRP-in hub: socket + voice and stats channel ends + remote addr + byte_swap + audio chain + idle timeout + cancel; refactor when there's a clear grouping, not preemptively."
)]
pub(crate) async fn rx_task(
    socket: Arc<UdpSocket>,
    tx: mpsc::Sender<AudioFrame>,
    stats: Option<mpsc::Sender<StatsEvent>>,
    remote: SocketAddr,
    byte_swap: bool,
    mut chain: Chain,
    fm_idle_timeout: Duration,
    cancel: tokio_util::sync::CancellationToken,
) -> anyhow::Result<()> {
    let mut buf = [0u8; PACKET_SIZE + RECV_SLACK];
    let mut had_voice_in_call = false;
    // Arrival time of the last keyed voice frame; drives the
    // idle-gap chain reset.
    let mut last_voice: Option<Instant> = None;
    loop {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                finalize_fm_in_call(&mut chain, &mut had_voice_in_call);
                return Ok(());
            }
            result = socket.recv_from(&mut buf) => {
                let (len, addr) = match result {
                    Ok(v) => v,
                    Err(e) => {
                        warn!("USRP rx: recv error: {e}");
                        continue;
                    }
                };
                if addr != remote {
                    warn!(%addr, %remote, "USRP rx: dropping packet from unexpected peer");
                    continue;
                }
                match Frame::parse(&buf[..len], byte_swap) {
                    Ok(frame) => {
                        debug!(seq = frame.seq, keyup = frame.keyup, "USRP rx");
                        if frame.frame_type != FrameType::Voice {
                            continue;
                        }
                        let audio = match (frame.keyup, frame.audio) {
                            (false, _) => {
                                finalize_fm_in_call(&mut chain, &mut had_voice_in_call);
                                AudioFrame::Unkey {
                                    dmr_stream_id: None,
                                }
                            }
                            (true, Some(mut samples)) => {
                                let now = Instant::now();
                                if last_voice.is_some_and(|t| now.duration_since(t) > fm_idle_timeout) {
                                    finalize_fm_in_call(&mut chain, &mut had_voice_in_call);
                                }
                                last_voice = Some(now);
                                chain.process(&mut samples);
                                had_voice_in_call = true;
                                AudioFrame::Voice {
                                    samples,
                                    dmr_stream_id: None,
                                }
                            }
                            // Header-only keyup: no audio to encode, and
                            // voice_task keys up on the first voice frame.
                            (true, None) => continue,
                        };
                        if matches!(audio, AudioFrame::Unkey { .. }) {
                            // Unkeys are never dropped: a lost
                            // unkey holds TX open until fm_idle_timeout.
                            // voice_task drains promptly, so wait for room.
                            let sent = tokio::select! {
                                biased;
                                _ = cancel.cancelled() => false,
                                r = tx.send(audio) => r.is_ok(),
                            };
                            if !sent {
                                finalize_fm_in_call(&mut chain, &mut had_voice_in_call);
                                return Ok(());
                            }
                            continue;
                        }
                        // Voice: try_send rather than send().await:
                        // backpressuring the recv loop would just push
                        // the drop down to the kernel UDP buffer where we
                        // couldn't see it.  Better to drop visibly here.
                        match tx.try_send(audio) {
                            Ok(()) => {}
                            Err(mpsc::error::TrySendError::Full(_)) => {
                                warn!("USRP rx: voice_task channel full, dropping frame");
                                if let Some(stats) = &stats {
                                    let _ = stats.try_send(StatsEvent::Drop {
                                        dir: CallDirection::FmToDmr,
                                        frames: 1,
                                    });
                                }
                            }
                            Err(mpsc::error::TrySendError::Closed(_)) => {
                                finalize_fm_in_call(&mut chain, &mut had_voice_in_call);
                                return Ok(());
                            }
                        }
                    }
                    Err(e) => {
                        warn!("USRP rx: dropping malformed packet: {e}");
                    }
                }
            }
        }
    }
}

/// Read `AudioFrame`s from the channel and send them as USRP packets,
/// adding the wire-only fields (seq, talkgroup, FrameType) here.
///
/// Voice frames are paced at `VOICE_FRAME_INTERVAL` by a `Pacer` that
/// holds each stream's first frame for `prefill_frames` intervals;
/// unkeys fire immediately and reset the pacer so the next voice
/// frame starts a fresh stream.
/// `metadata_rx` carries out-of-band `MetaEvent`s emitted by the
/// voice task; `Call` is JSON-encoded and `Clear` becomes `"{}"`,
/// both sent as USRP TEXT (frame_type=2) packets at call boundaries.
/// `chain` (the DMR->FM audio chain) processes voice samples in place
/// per frame and resets on unkey so each new talker starts neutral.
///
/// Cancel does not stop the task directly: it keeps sending, unpaced,
/// until `rx` closes (voice_task returned after queuing its unkey) or
/// `drain_budget` elapses.
#[expect(
    clippy::too_many_arguments,
    reason = "tx_task is the bridge's USRP-out hub: socket + 2 channel ends + remote addr + tg + byte_swap + audio chain + prefill + record dir + drain budget + cancel; refactor when there's a clear grouping, not preemptively."
)]
pub(crate) async fn tx_task(
    socket: Arc<UdpSocket>,
    mut rx: mpsc::Receiver<AudioFrame>,
    mut metadata_rx: mpsc::Receiver<MetaEvent>,
    remote: SocketAddr,
    talkgroup: u32,
    byte_swap: bool,
    mut chain: Chain,
    prefill_frames: u32,
    pcm_record_dir: Option<PathBuf>,
    drain_budget: Duration,
    cancel: tokio_util::sync::CancellationToken,
) -> anyhow::Result<()> {
    // USRP wire sequence counter; the FM peer treats it as a per-
    // packet monotonic counter for loss detection.
    let mut seq: u32 = 0;
    let mut pacer = Pacer::new(VOICE_FRAME_INTERVAL, prefill_frames);
    // Per-call accumulator + WAV on the post-AGC PCM (= what hits
    // the FM peer).  Resets and emits a summary on each unkey.
    let mut agc_out_levels = LevelAccumulator::default();
    let mut agc_out_recorder: Option<WavRecorder> = None;
    let mut current_dmr_stream_id: Option<StreamId> = None;
    let mut had_voice_in_call = false;
    // Set on cancel.  Until then (or until `rx` closes), keep sending
    // so voice_task's on_shutdown unkey reaches the FM peer.
    let mut drain_deadline: Option<Instant> = None;
    // voice_task drops both senders together; whichever closes first,
    // only `rx` closing ends the task so a queued unkey isn't lost.
    let mut metadata_open = true;
    loop {
        tokio::select! {
            biased;
            _ = cancel.cancelled(), if drain_deadline.is_none() => {
                drain_deadline = Some(Instant::now() + drain_budget);
            }
            event = metadata_rx.recv(), if metadata_open => {
                let Some(event) = event else {
                    metadata_open = false;
                    continue;
                };
                let text = match event {
                    MetaEvent::Call(meta) => {
                        // Not PII: callsign + first name come from the
                        // public RadioID / DMR-MARC subscriber registry,
                        // and the call itself was just transmitted in
                        // clear over RF -- anyone within range heard it.
                        info!(
                            dmr_id = %meta.dmr_id,
                            tg = %meta.destination,
                            call = meta.call.as_deref().unwrap_or(""),
                            name = meta.name.as_deref().unwrap_or(""),
                            "metadata Call"
                        );
                        match serde_json::to_string(&meta) {
                            Ok(s) => s,
                            Err(e) => {
                                warn!("call metadata serialize: {e}");
                                continue;
                            }
                        }
                    }
                    MetaEvent::Clear => {
                        info!("metadata Clear");
                        "{}".to_string()
                    }
                };
                let buf = Frame::serialize_text(seq, &text);
                seq = seq.wrapping_add(1);
                debug!(seq, len = text.len(), "USRP tx text");
                if let Err(e) = socket.send_to(&buf, remote).await {
                    warn!("USRP tx: text send error: {e}");
                }
            }
            audio = rx.recv() => {
                let Some(audio) = audio else {
                    finalize_agc_out_call(
                        &mut agc_out_levels,
                        &mut agc_out_recorder,
                        &mut current_dmr_stream_id,
                        &mut had_voice_in_call,
                        &mut chain,
                    );
                    return Ok(());
                };

                let (keyup, samples) = match audio {
                    AudioFrame::Voice {
                        mut samples,
                        dmr_stream_id,
                    } => {
                        let deadline = pacer.schedule(Instant::now());
                        if Instant::now() < deadline {
                            // Cancel cuts pacing short: on shutdown the
                            // remaining frames and the unkey go out now.
                            tokio::select! {
                                biased;
                                _ = cancel.cancelled() => {}
                                _ = sleep_until(deadline) => {}
                            }
                        }
                        chain.process(&mut samples);

                        // Per-call AGC-out diagnostics: open a WAV on the
                        // first voice frame of a call, accumulate levels +
                        // record while keyed, summarize and close on unkey.
                        if !had_voice_in_call {
                            current_dmr_stream_id = dmr_stream_id;
                            agc_out_recorder = pcm_utils::wav::open_call_recorder(
                                pcm_record_dir.as_deref(),
                                "dmr_to_fm_agc_out",
                                dmr_stream_id.map_or(0, StreamId::as_u32),
                            );
                        }
                        agc_out_levels.add_frame(&samples);
                        if let Some(rec) = agc_out_recorder.as_mut()
                            && let Err(e) = rec.write(&samples)
                        {
                            warn!("agc_out wav write: {e}");
                            agc_out_recorder = None;
                        }
                        had_voice_in_call = true;
                        (true, Some(samples))
                    }
                    AudioFrame::Unkey { .. } => {
                        pacer.reset();
                        // Reset the chain on unkey so each new call starts
                        // neutral.  The per-call summary is drained in
                        // finalize_agc_out_call (reset() leaves it intact).
                        chain.reset();
                        finalize_agc_out_call(
                            &mut agc_out_levels,
                            &mut agc_out_recorder,
                            &mut current_dmr_stream_id,
                            &mut had_voice_in_call,
                            &mut chain,
                        );
                        (false, None)
                    }
                };

                let frame = Frame {
                    seq,
                    keyup,
                    talkgroup,
                    frame_type: FrameType::Voice,
                    audio: samples,
                    text: None,
                };
                seq = seq.wrapping_add(1);
                let buf = frame.serialize(byte_swap);
                debug!(seq = frame.seq, keyup = frame.keyup, "USRP tx");
                if let Err(e) = socket.send_to(&buf, remote).await {
                    warn!("USRP tx: send error: {e}");
                }
            }
            _ = sleep_until(drain_deadline.unwrap_or_else(Instant::now)),
                if drain_deadline.is_some() => {
                warn!("USRP tx: shutdown drain timed out after {drain_budget:?}");
                finalize_agc_out_call(
                    &mut agc_out_levels,
                    &mut agc_out_recorder,
                    &mut current_dmr_stream_id,
                    &mut had_voice_in_call,
                    &mut chain,
                );
                return Ok(());
            }
        }
    }
}

/// Absolute-deadline pacer for one stream of voice frames.
///
/// Deadlines advance by `interval` from the previous deadline, not
/// from the send time, so scheduler wake-up jitter does not accumulate
/// into drift and a slightly late frame is made up by sending the next
/// sooner.  The first frame of a stream waits `prefill` so the
/// queue holds a cushion against burst jitter (DMR delivers 3 frames
/// per 60 ms burst).  A frame more than one interval late (a stall)
/// re-anchors the schedule at now instead of bursting the backlog out
/// back-to-back.
struct Pacer {
    /// Spacing between voice frames.
    interval: Duration,
    /// Hold before a stream's first frame.
    prefill: Duration,
    /// Deadline for the next voice frame; `None` at stream start.
    next: Option<Instant>,
}

impl Pacer {
    fn new(interval: Duration, prefill_frames: u32) -> Self {
        Self {
            interval,
            prefill: interval * prefill_frames,
            next: None,
        }
    }

    /// Send time for the next voice frame, given the current time.
    fn schedule(&mut self, now: Instant) -> Instant {
        let deadline = match self.next {
            None => now + self.prefill,
            Some(next) if now.saturating_duration_since(next) > self.interval => now,
            Some(next) => next,
        };
        self.next = Some(deadline + self.interval);
        deadline
    }

    /// End of stream: the next voice frame starts a new one.
    fn reset(&mut self) {
        self.next = None;
    }
}

/// Emit the per-call agc_out level + chain summaries and reset the
/// in-flight recorder/accumulator state.  No-op when no voice was
/// observed in the current call (both unkey paths and idle
/// close-outs).
fn finalize_agc_out_call(
    levels: &mut LevelAccumulator,
    recorder: &mut Option<WavRecorder>,
    dmr_stream_id: &mut Option<StreamId>,
    had_voice: &mut bool,
    chain: &mut Chain,
) {
    if !*had_voice {
        return;
    }
    let sid = dmr_stream_id.map_or(0, StreamId::as_u32);
    let (peak, rms, voiced_rms) = levels.summary();
    info!(
        "call_levels dir=dmr_to_fm point=agc_out stream_id={sid} \
         peak={} rms={} voiced_rms={}",
        fmt_dbfs(peak),
        fmt_dbfs(rms),
        fmt_dbfs(voiced_rms),
    );
    emit_call_chain("dmr_to_fm", Some(sid), chain);
    *levels = LevelAccumulator::default();
    *recorder = None;
    *dmr_stream_id = None;
    *had_voice = false;
}

/// Emit the FM->DMR chain summaries and reset the chain so the next
/// talker starts neutral.  No-op when no voice was observed in the
/// current call.
fn finalize_fm_in_call(chain: &mut Chain, had_voice: &mut bool) {
    if !*had_voice {
        return;
    }
    emit_call_chain("fm_to_dmr", None, chain);
    chain.reset();
    *had_voice = false;
}

/// Drain a chain's per-call summary and emit one INFO line per stage
/// that keeps one, plus `call_clip` when the exit quantizer clamped.
/// `stream_id` is `Some` on directions where the bridge knows the DMR
/// stream id (DMR->FM); `None` on FM->DMR ingress, where stream id is
/// assigned later by the voice task.
fn emit_call_chain(dir: &str, stream_id: Option<u32>, chain: &mut Chain) {
    let s = chain.take_summary();
    if s.samples == 0 {
        return;
    }
    let stream_id = match stream_id {
        Some(sid) => format!(" stream_id={sid}"),
        None => String::new(),
    };
    for stage in &s.stages {
        match stage {
            StageSummary::Agc(agc) => emit_call_agc(dir, &stream_id, agc),
            StageSummary::Limiter(lim) => emit_call_limiter(dir, &stream_id, lim),
        }
    }
    if s.clipped_samples > 0 {
        info!(
            "call_clip dir={dir}{stream_id} clipped={}/{}",
            s.clipped_samples, s.samples
        );
    }
}

/// Emit `call_agc dir=<dir> ...` for one call's `AgcSummary`.
/// `stream_id` is the preformatted ` stream_id=N` suffix (or empty).
fn emit_call_agc(dir: &str, stream_id: &str, s: &AgcSummary) {
    if s.samples == 0 {
        return;
    }
    let frozen_pct = (s.frozen_samples as f64 * 100.0) / s.samples as f64;
    info!(
        "call_agc dir={dir}{stream_id} samples={} \
         frozen={}/{} ({:.1}%) gain_min={} gain_mean={} \
         gain_max={} peak_in={} peak_out={}",
        s.samples,
        s.frozen_samples,
        s.samples,
        frozen_pct,
        fmt_db(s.gain_min.unwrap_or(1.0)),
        fmt_db(s.gain_mean()),
        fmt_db(s.gain_max.unwrap_or(1.0)),
        fmt_dbfs(linear_to_dbfs(f64::from(s.peak_in))),
        fmt_dbfs(linear_to_dbfs(f64::from(s.peak_out))),
    );
}

/// Emit `call_limiter dir=<dir> ...` for one call's `LimiterSummary`.
/// `gr_min` is the deepest gain reduction applied; "0.0 dB" when the
/// limiter never engaged.
fn emit_call_limiter(dir: &str, stream_id: &str, s: &LimiterSummary) {
    if s.samples == 0 {
        return;
    }
    let limited_pct = (s.limited_samples as f64 * 100.0) / s.samples as f64;
    info!(
        "call_limiter dir={dir}{stream_id} limited={}/{} ({:.1}%) \
         gr_min={} peak_out={}",
        s.limited_samples,
        s.samples,
        limited_pct,
        fmt_db(s.gr_min.unwrap_or(1.0)),
        fmt_dbfs(linear_to_dbfs(f64::from(s.peak_out))),
    );
}

/// Format a linear gain factor as a dB string with one decimal.
fn fmt_db(linear: f32) -> String {
    if linear <= 0.0 {
        "-inf dB".to_string()
    } else {
        format!("{:.1} dB", 20.0 * linear.log10())
    }
}

/// Linear amplitude in [0, 1] -> dBFS.  Zero maps to -inf so
/// `fmt_dbfs` renders silence as "-infdBFS".
fn linear_to_dbfs(linear: f64) -> f64 {
    if linear > 0.0 {
        20.0 * linear.log10()
    } else {
        f64::NEG_INFINITY
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use usrp_wire::VOICE_SAMPLES;

    use super::*;

    /// `rx_task` idle-gap reset threshold for tests.
    const TEST_FM_IDLE_TIMEOUT: Duration = Duration::from_millis(500);
    /// `tx_task` prefill for tests.
    const TEST_PREFILL_FRAMES: u32 = 2;

    #[tokio::test(start_paused = true)]
    async fn pacer_prefills_stream_start() {
        let mut pacer = Pacer::new(VOICE_FRAME_INTERVAL, TEST_PREFILL_FRAMES);
        let start = Instant::now();
        let first = pacer.schedule(start);
        assert_eq!(first, start + VOICE_FRAME_INTERVAL * TEST_PREFILL_FRAMES);
        // A burst of frames arriving together goes out one interval
        // apart after the prefill.
        assert_eq!(pacer.schedule(start), first + VOICE_FRAME_INTERVAL);
        assert_eq!(pacer.schedule(start), first + VOICE_FRAME_INTERVAL * 2);
        // A control frame ends the stream; the next one prefills again.
        pacer.reset();
        tokio::time::advance(Duration::from_secs(1)).await;
        let restart = Instant::now();
        assert_eq!(
            pacer.schedule(restart),
            restart + VOICE_FRAME_INTERVAL * TEST_PREFILL_FRAMES
        );
    }

    #[tokio::test(start_paused = true)]
    async fn pacer_absorbs_small_lateness_and_reanchors_after_stall() {
        let mut pacer = Pacer::new(VOICE_FRAME_INTERVAL, 0);
        let start = Instant::now();
        assert_eq!(pacer.schedule(start), start);
        // Half an interval late: keep the absolute schedule (send now,
        // the next one catches up).
        tokio::time::advance(VOICE_FRAME_INTERVAL + VOICE_FRAME_INTERVAL / 2).await;
        assert_eq!(pacer.schedule(Instant::now()), start + VOICE_FRAME_INTERVAL);
        // Stall: several intervals late.  Re-anchor at now rather than
        // bursting the backlog back-to-back.
        tokio::time::advance(VOICE_FRAME_INTERVAL * 5).await;
        let resumed = Instant::now();
        assert_eq!(pacer.schedule(resumed), resumed);
        assert_eq!(pacer.schedule(resumed), resumed + VOICE_FRAME_INTERVAL);
    }

    #[tokio::test(start_paused = true)]
    async fn tx_task_holds_first_frame_for_prefill() {
        const TALKGROUP: u32 = 9;
        const RECV_TIMEOUT: Duration = Duration::from_secs(5);

        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let peer = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(1);
        let (_metadata_tx, metadata_rx) = mpsc::channel::<MetaEvent>(1);
        let cancel = tokio_util::sync::CancellationToken::new();
        let task = tokio::spawn(tx_task(
            socket,
            audio_rx,
            metadata_rx,
            peer.local_addr().unwrap(),
            TALKGROUP,
            false,
            Chain::new(Vec::new()),
            TEST_PREFILL_FRAMES,
            None,
            RECV_TIMEOUT,
            cancel.clone(),
        ));
        let sent = Instant::now();
        audio_tx
            .send(AudioFrame::Voice {
                samples: make_voice_frame().audio.unwrap(),
                dmr_stream_id: None,
            })
            .await
            .unwrap();
        let mut buf = [0u8; PACKET_SIZE + RECV_SLACK];
        tokio::time::timeout(RECV_TIMEOUT, peer.recv_from(&mut buf))
            .await
            .expect("voice frame never sent")
            .unwrap();
        assert!(sent.elapsed() >= VOICE_FRAME_INTERVAL * TEST_PREFILL_FRAMES);
        drop(audio_tx);
        task.await.unwrap().unwrap();
    }

    fn make_voice_frame() -> Frame {
        let mut audio = [0i16; VOICE_SAMPLES];
        for (i, sample) in audio.iter_mut().enumerate() {
            *sample = i as i16 * 100;
        }
        Frame {
            seq: 42,
            keyup: true,
            talkgroup: 2,
            frame_type: FrameType::Voice,
            audio: Some(audio),
            text: None,
        }
    }

    #[tokio::test]
    async fn rx_task_drops_when_channel_full() {
        const SENT_FRAMES: usize = 4;

        // Full voice channel must drop and keep looping, never block
        // or exit, and report each drop to stats.
        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let listen_addr = socket.local_addr().unwrap();
        let (tx, mut rx) = mpsc::channel::<AudioFrame>(1);
        let (stats_tx, mut stats_rx) = mpsc::channel::<StatsEvent>(SENT_FRAMES);
        let cancel = tokio_util::sync::CancellationToken::new();

        let sender = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let sender_addr = sender.local_addr().unwrap();
        let task = tokio::spawn(rx_task(
            socket.clone(),
            tx,
            Some(stats_tx),
            sender_addr,
            false,
            Chain::new(Vec::new()),
            TEST_FM_IDLE_TIMEOUT,
            cancel.clone(),
        ));

        let buf = make_voice_frame().serialize(false);
        for _ in 0..SENT_FRAMES {
            sender.send_to(&buf, listen_addr).await.unwrap();
        }

        tokio::time::sleep(Duration::from_millis(50)).await;

        let mut drained = 0;
        while let Ok(Some(_)) = tokio::time::timeout(Duration::from_millis(10), rx.recv()).await {
            drained += 1;
        }
        assert!(
            (1..=SENT_FRAMES).contains(&drained),
            "expected >=1 frame drained, got {drained}"
        );

        cancel.cancel();
        task.await.unwrap().unwrap();

        let mut drops = 0;
        while let Ok(evt) = stats_rx.try_recv() {
            let StatsEvent::Drop {
                dir: CallDirection::FmToDmr,
                frames,
            } = evt
            else {
                panic!("unexpected stats event {evt:?}");
            };
            drops += usize::try_from(frames).unwrap();
        }
        assert_eq!(
            drained + drops,
            SENT_FRAMES,
            "every frame drained or reported dropped"
        );
    }

    #[tokio::test]
    async fn rx_task_never_drops_unkey_when_channel_full() {
        const VOICE_FRAMES: usize = 3;
        const SETTLE: Duration = Duration::from_millis(50);
        const RECV_TIMEOUT: Duration = Duration::from_secs(5);

        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let listen_addr = socket.local_addr().unwrap();
        let (tx, mut rx) = mpsc::channel::<AudioFrame>(1);
        let cancel = tokio_util::sync::CancellationToken::new();
        let sender = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let task = tokio::spawn(rx_task(
            socket,
            tx,
            None,
            sender.local_addr().unwrap(),
            false,
            Chain::new(Vec::new()),
            TEST_FM_IDLE_TIMEOUT,
            cancel.clone(),
        ));

        // Fill the channel with voice, then unkey while it is full.
        let voice = make_voice_frame().serialize(false);
        for _ in 0..VOICE_FRAMES {
            sender.send_to(&voice, listen_addr).await.unwrap();
        }
        let unkey = Frame {
            keyup: false,
            audio: None,
            ..make_voice_frame()
        }
        .serialize(false);
        sender.send_to(&unkey, listen_addr).await.unwrap();
        tokio::time::sleep(SETTLE).await;

        loop {
            let frame = tokio::time::timeout(RECV_TIMEOUT, rx.recv())
                .await
                .expect("unkey never arrived")
                .unwrap();
            if matches!(frame, AudioFrame::Unkey { .. }) {
                break;
            }
        }
        cancel.cancel();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn rx_task_drops_header_only_keyup() {
        const RECV_TIMEOUT: Duration = Duration::from_secs(5);

        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let listen_addr = socket.local_addr().unwrap();
        let (tx, mut rx) = mpsc::channel::<AudioFrame>(4);
        let cancel = tokio_util::sync::CancellationToken::new();
        let sender = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let task = tokio::spawn(rx_task(
            socket,
            tx,
            None,
            sender.local_addr().unwrap(),
            false,
            Chain::new(Vec::new()),
            TEST_FM_IDLE_TIMEOUT,
            cancel.clone(),
        ));
        let keyup = Frame {
            audio: None,
            ..make_voice_frame()
        }
        .serialize(false);
        sender.send_to(&keyup, listen_addr).await.unwrap();
        let voice = make_voice_frame().serialize(false);
        sender.send_to(&voice, listen_addr).await.unwrap();
        let first = tokio::time::timeout(RECV_TIMEOUT, rx.recv())
            .await
            .expect("voice never arrived")
            .unwrap();
        assert!(matches!(first, AudioFrame::Voice { .. }), "{first:?}");
        cancel.cancel();
        task.await.unwrap().unwrap();
    }

    /// Chain stage that counts `reset` calls.
    struct ResetCounter(Arc<std::sync::atomic::AtomicUsize>);

    impl dsp::chain::PcmStage for ResetCounter {
        fn process(&mut self, _frame: &mut [f32]) {}
        fn reset(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn rx_task_resets_chain_after_idle_gap() {
        // Keyed voice resuming after more than fm_idle_timeout is a new
        // call (its unkey was lost): the chain must start neutral.
        const IDLE: Duration = Duration::from_millis(20);
        const GAP: Duration = Duration::from_millis(100);
        const RECV_TIMEOUT: Duration = Duration::from_secs(5);

        let resets = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let listen_addr = socket.local_addr().unwrap();
        let (tx, mut rx) = mpsc::channel::<AudioFrame>(4);
        let cancel = tokio_util::sync::CancellationToken::new();
        let sender = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let task = tokio::spawn(rx_task(
            socket,
            tx,
            None,
            sender.local_addr().unwrap(),
            false,
            Chain::new(vec![Box::new(ResetCounter(resets.clone()))]),
            IDLE,
            cancel.clone(),
        ));
        let voice = make_voice_frame().serialize(false);
        for _ in 0..2 {
            sender.send_to(&voice, listen_addr).await.unwrap();
            tokio::time::timeout(RECV_TIMEOUT, rx.recv())
                .await
                .expect("voice never arrived")
                .unwrap();
            tokio::time::sleep(GAP).await;
        }
        assert_eq!(resets.load(std::sync::atomic::Ordering::SeqCst), 1);
        cancel.cancel();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn tx_task_sends_queued_unkey_after_cancel() {
        const VOICE_FRAMES: usize = 3;
        const TALKGROUP: u32 = 9;
        const RECV_TIMEOUT: Duration = Duration::from_secs(5);

        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let peer = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(VOICE_FRAMES + 1);
        let (metadata_tx, metadata_rx) = mpsc::channel::<MetaEvent>(1);
        let cancel = tokio_util::sync::CancellationToken::new();

        // What voice_task leaves behind: tail of a call plus the
        // on_shutdown unkey, queued after cancel, then senders dropped.
        cancel.cancel();
        for _ in 0..VOICE_FRAMES {
            audio_tx
                .send(AudioFrame::Voice {
                    samples: make_voice_frame().audio.unwrap(),
                    dmr_stream_id: None,
                })
                .await
                .unwrap();
        }
        audio_tx
            .send(AudioFrame::Unkey {
                dmr_stream_id: None,
            })
            .await
            .unwrap();
        drop(audio_tx);
        drop(metadata_tx);

        tokio::time::timeout(
            RECV_TIMEOUT,
            tx_task(
                socket,
                audio_rx,
                metadata_rx,
                peer.local_addr().unwrap(),
                TALKGROUP,
                false,
                Chain::new(Vec::new()),
                TEST_PREFILL_FRAMES,
                None,
                RECV_TIMEOUT,
                cancel,
            ),
        )
        .await
        .expect("tx_task must exit once its input closes")
        .unwrap();

        let mut buf = [0u8; PACKET_SIZE + RECV_SLACK];
        let mut keyups = Vec::new();
        for _ in 0..=VOICE_FRAMES {
            let (len, _) = tokio::time::timeout(RECV_TIMEOUT, peer.recv_from(&mut buf))
                .await
                .expect("peer recv timed out")
                .unwrap();
            keyups.push(Frame::parse(&buf[..len], false).unwrap().keyup);
        }
        let mut expected = vec![true; VOICE_FRAMES];
        expected.push(false);
        assert_eq!(keyups, expected, "voice tail then unkey");
    }

    /// Decoder whose `flush` blocks far past any shutdown budget, like
    /// a wedged ThumbDV.
    struct StuckFlushDecoder;

    /// How long `StuckFlushDecoder::flush` blocks its thread.
    const STUCK_FLUSH: Duration = Duration::from_secs(10);

    impl ambe::Decoder for StuckFlushDecoder {
        fn decode(
            &mut self,
            _ambe: Option<&dmr_types::AmbeFrame>,
        ) -> Result<dmr_types::PcmFrame, ambe::VocoderError> {
            Ok([0i16; VOICE_SAMPLES])
        }
        fn flush(&mut self) -> Result<Vec<dmr_types::PcmFrame>, ambe::VocoderError> {
            std::thread::sleep(STUCK_FLUSH);
            Ok(Vec::new())
        }
        fn set_gain(&mut self, _out_db: dsp::dB) -> Result<(), ambe::VocoderError> {
            Ok(())
        }
    }

    /// Encoder half for `StuckFlushDecoder`'s codec; never used.
    struct NullEncoder;

    impl ambe::Encoder for NullEncoder {
        fn encode(
            &mut self,
            _pcm: &dmr_types::PcmFrame,
        ) -> Result<dmr_types::AmbeFrame, ambe::VocoderError> {
            Ok(dmr_types::AmbeFrame::default())
        }
        fn set_gain(&mut self, _in_db: dsp::dB) -> Result<(), ambe::VocoderError> {
            Ok(())
        }
    }

    fn inbound_dmrd(burst: dmr_wire::dmrd::Burst, talkgroup: u32) -> dmr_wire::dmrd::Dmrd {
        dmr_wire::dmrd::Dmrd {
            seq: 0,
            src_id: dmr_types::SubscriberId::try_from(1).unwrap(),
            destination: dmr_types::Destination::Group(
                dmr_types::Talkgroup::try_from(talkgroup).unwrap(),
            ),
            repeater_id: dmr_types::DmrId::try_from(1).unwrap(),
            slot: dmr_types::Slot::One,
            burst,
            stream_id: StreamId::from(0x5150),
            dmr_data: [0u8; dmr_wire::dmrd::DMR_DATA_SIZE],
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unkey_reaches_peer_when_codec_wedged_at_shutdown() {
        // Scaled-down codec budget; the real margin on top.
        const CODEC_BUDGET: Duration = Duration::from_millis(200);
        const TALKGROUP: u32 = 9;
        const RECV_TIMEOUT: Duration = Duration::from_secs(5);
        const CHANNEL_DEPTH: usize = 16;

        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let peer = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (dmrd_in_tx, dmrd_in_rx) = mpsc::channel(CHANNEL_DEPTH);
        let (_audio_in_tx, audio_in_rx) = mpsc::channel(CHANNEL_DEPTH);
        let (_control_tx, control_rx) = mpsc::channel(CHANNEL_DEPTH);
        let (audio_out_tx, audio_out_rx) = mpsc::channel(CHANNEL_DEPTH);
        let (dmrd_out_tx, _dmrd_out_rx) = dmr_wire::voice::outbound::channel(CHANNEL_DEPTH);
        let (metadata_tx, metadata_rx) = mpsc::channel(CHANNEL_DEPTH);
        let cancel = tokio_util::sync::CancellationToken::new();
        let voice_config = dmr_wire::voice::VoiceConfig {
            gateway: dmr_wire::voice::Direction::Both,
            slot: dmr_types::Slot::One,
            destination: dmr_types::Destination::Group(
                dmr_types::Talkgroup::try_from(TALKGROUP).unwrap(),
            ),
            hang_time: Duration::from_millis(500),
            stream_timeout: Duration::from_secs(10),
            tx_timeout: Duration::from_secs(180),
            fm_idle_timeout: Duration::from_millis(500),
            tx_lockout_max: Duration::from_secs(600),
            shutdown_drain: CODEC_BUDGET,
            repeater_id: dmr_types::DmrId::try_from(2).unwrap(),
            src_id: dmr_types::SubscriberId::try_from(2).unwrap(),
            color_code: dmr_types::ColorCode::try_from(1).unwrap(),
            callsign: String::new(),
        };
        let io = dmr_wire::voice::VoiceIo {
            dmrd_in: dmrd_in_rx,
            audio_in: audio_in_rx,
            control_in: control_rx,
            outputs: dmr_wire::voice::VoiceOutputs {
                audio: audio_out_tx,
                dmrd: dmrd_out_tx,
                metadata: metadata_tx,
                stats: None,
            },
        };
        let voice = tokio::spawn(dmr_wire::voice::voice_task(
            io,
            None,
            ambe::Codec::split(Box::new(NullEncoder), Box::new(StuckFlushDecoder)),
            voice_config,
            dmr_wire::voice::PttDiagnostics::default(),
            cancel.clone(),
        ));
        let tx = tokio::spawn(tx_task(
            socket,
            audio_out_rx,
            metadata_rx,
            peer.local_addr().unwrap(),
            TALKGROUP,
            false,
            Chain::new(Vec::new()),
            TEST_PREFILL_FRAMES,
            None,
            CODEC_BUDGET + crate::SHUTDOWN_DRAIN_MARGIN,
            cancel.clone(),
        ));

        // Get voice_task into Rx so on_shutdown flushes the decoder.
        dmrd_in_tx
            .send(inbound_dmrd(
                dmr_wire::dmrd::Burst::Data(dmr_wire::dmrd::DataType::VoiceLcHeader),
                TALKGROUP,
            ))
            .await
            .unwrap();
        dmrd_in_tx
            .send(inbound_dmrd(
                dmr_wire::dmrd::Burst::Voice(dmr_wire::dmrd::VoiceSeq::A),
                TALKGROUP,
            ))
            .await
            .unwrap();
        let mut buf = [0u8; PACKET_SIZE + RECV_SLACK];
        let mut keyups = Vec::new();
        loop {
            let (len, _) = tokio::time::timeout(RECV_TIMEOUT, peer.recv_from(&mut buf))
                .await
                .expect("peer recv timed out")
                .unwrap();
            let frame = Frame::parse(&buf[..len], false).unwrap();
            if frame.frame_type != FrameType::Voice {
                continue;
            }
            keyups.push(frame.keyup);
            if keyups.len() == 1 {
                // First voice frame out: the burst is in flight.
                cancel.cancel();
            }
            if !frame.keyup {
                break;
            }
        }
        assert_eq!(keyups.last(), Some(&false), "unkey reached the peer");
        tokio::time::timeout(RECV_TIMEOUT, voice)
            .await
            .unwrap()
            .unwrap()
            .expect("clean exit");
        tokio::time::timeout(RECV_TIMEOUT, tx)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}
