use super::*;
use crate::outbound;
use crate::outbound::DmrdOutReceiver;
use crate::outbound::Outbound;
use crate::ptt::PttMachine;
use crate::ptt::PttState;
use crate::ptt::STREAM_LOCK;
use crate::ptt::SUPERFRAME_BURSTS;
use crate::ptt::TX_HEADERS;
use crate::ptt::TX_VOICE_BACKLOG;
use ambe::Decoder;
use ambe::Encoder;
use dmr_events::CallDirection;
use dmr_events::TerminationReason;
use dmr_types::AMBE_FRAME_SIZE;
use dmr_types::AmbeFrame;
use dmr_types::ColorCode;
use dmr_types::Destination;
use dmr_types::DmrId;
use dmr_types::PCM_SAMPLES;
use dmr_types::PcmFrame;
use dmr_types::StreamId;
use dmr_types::SubscriberId;
use dmr_types::Talkgroup;
use dmr_wire::bptc::build_voice_lc_body;
use dmr_wire::dmrd::DataType;
use dmr_wire::dmrd::PACKET_SIZE;
use dmr_wire::dmrd::VoiceSeq;
use dmr_wire::embedded_lc::build_fragments;
use dmr_wire::frame::extract_ambe;
use dmr_wire::talker_alias::encode_talker_alias_lcs;
use tokio::time::Instant;

struct StubVocoder;

impl Encoder for StubVocoder {
    fn encode(&mut self, _pcm: &PcmFrame) -> Result<AmbeFrame, ambe::VocoderError> {
        Ok([0xAA; AMBE_FRAME_SIZE])
    }
    fn set_gain(&mut self, _in_db: dsp::dB) -> Result<(), ambe::VocoderError> {
        Ok(())
    }
}

impl Decoder for StubVocoder {
    fn decode(&mut self, _ambe: Option<&AmbeFrame>) -> Result<PcmFrame, ambe::VocoderError> {
        Ok([1000i16; VOICE_SAMPLES])
    }
    fn set_gain(&mut self, _out_db: dsp::dB) -> Result<(), ambe::VocoderError> {
        Ok(())
    }
}

/// Encodes by panicking, simulating an FFI-side panic in a real
/// vocoder.  Used to exercise the fatal-vocoder cancel path.
struct PanickingEncoder;

impl Encoder for PanickingEncoder {
    fn encode(&mut self, _pcm: &PcmFrame) -> Result<AmbeFrame, ambe::VocoderError> {
        panic!("simulated vocoder panic")
    }
    fn set_gain(&mut self, _in_db: dsp::dB) -> Result<(), ambe::VocoderError> {
        Ok(())
    }
}

/// Sample value of every PCM frame `TailDecoder::flush` returns.
const TAIL_SAMPLE: i16 = -777;
/// Frames of lookahead `TailDecoder` holds, like the neural decoders.
const TAIL_FRAMES: usize = 2;
/// AMBE frame `TailEncoder::flush` returns.
const TAIL_AMBE: AmbeFrame = [0x55; AMBE_FRAME_SIZE];

/// Stub decoder with a fixed lookahead tail for `flush`.
struct TailDecoder;

impl Decoder for TailDecoder {
    fn decode(&mut self, _ambe: Option<&AmbeFrame>) -> Result<PcmFrame, ambe::VocoderError> {
        Ok([1000i16; VOICE_SAMPLES])
    }
    fn flush(&mut self) -> Result<Vec<PcmFrame>, ambe::VocoderError> {
        Ok(vec![[TAIL_SAMPLE; VOICE_SAMPLES]; TAIL_FRAMES])
    }
    fn set_gain(&mut self, _out_db: dsp::dB) -> Result<(), ambe::VocoderError> {
        Ok(())
    }
}

/// Stub encoder whose `flush` returns one buffered frame.
struct TailEncoder;

impl Encoder for TailEncoder {
    fn encode(&mut self, _pcm: &PcmFrame) -> Result<AmbeFrame, ambe::VocoderError> {
        Ok([0xAA; AMBE_FRAME_SIZE])
    }
    fn flush(&mut self) -> Result<Vec<AmbeFrame>, ambe::VocoderError> {
        Ok(vec![TAIL_AMBE])
    }
    fn set_gain(&mut self, _in_db: dsp::dB) -> Result<(), ambe::VocoderError> {
        Ok(())
    }
}

/// `encoder` for TX, `StubVocoder` for RX.
fn with_encoder(encoder: impl Encoder + 'static) -> Codec {
    Codec::split(Box::new(encoder), Box::new(StubVocoder))
}

type TestMachine = (
    PttMachine,
    mpsc::Receiver<AudioFrame>,
    DmrdOutReceiver,
    mpsc::Receiver<MetaEvent>,
);

/// Next queued DMRD packet regardless of class.
fn next_packet(rx: &mut DmrdOutReceiver) -> Option<[u8; PACKET_SIZE]> {
    rx.try_recv().map(|out| *out.packet())
}

/// Assert `out` is one complete TX stream in wire order:
/// `TX_HEADERS` control headers, one or more voice bursts, control
/// terminator, all on one stream_id.
fn assert_tx_stream_order(out: &[Outbound]) {
    let (headers, rest) = out.split_at(TX_HEADERS.min(out.len()));
    let [voice @ .., last] = rest else {
        panic!("expected headers + terminator, got {} packets", out.len());
    };
    let hdr = assert_tx_headers(headers);
    assert!(!voice.is_empty(), "expected at least one voice burst");
    for v in voice {
        assert!(matches!(v, Outbound::Voice(_)), "mid-stream: {v:?}");
        let dmrd = Dmrd::parse(v.packet()).unwrap();
        assert!(matches!(dmrd.burst, Burst::Voice(_) | Burst::VoiceSync));
        assert_eq!(dmrd.stream_id, hdr.stream_id);
    }
    assert!(matches!(last, Outbound::Control(_)), "last: {last:?}");
    let term = Dmrd::parse(last.packet()).unwrap();
    assert_eq!(term.burst, Burst::Data(DataType::TerminatorWithLc));
    assert_eq!(term.stream_id, hdr.stream_id);
}

/// Assert `out` is exactly the `TX_HEADERS` control voice LC headers
/// that start a TX call: one stream_id, consecutive DMRD seqs.
/// Returns the first.
fn assert_tx_headers(out: &[Outbound]) -> Dmrd {
    assert_eq!(out.len(), TX_HEADERS, "header count");
    let hdrs: Vec<Dmrd> = out
        .iter()
        .map(|o| {
            assert!(matches!(o, Outbound::Control(_)), "header: {o:?}");
            Dmrd::parse(o.packet()).unwrap()
        })
        .collect();
    for h in &hdrs {
        assert_eq!(h.burst, Burst::Data(DataType::VoiceLcHeader));
        assert_eq!(h.stream_id, hdrs[0].stream_id);
    }
    for pair in hdrs.windows(2) {
        assert_eq!(pair[1].seq, pair[0].seq.wrapping_add(1));
    }
    hdrs.into_iter().next().expect("TX_HEADERS > 0")
}

/// Release the paced TX packets, then pop the next `TX_HEADERS`
/// packets and assert they start a TX call.
async fn next_tx_headers(m: &mut PttMachine, rx: &mut DmrdOutReceiver) -> Dmrd {
    release_paced(m).await;
    let out: Vec<_> = std::iter::from_fn(|| rx.try_recv())
        .take(TX_HEADERS)
        .collect();
    assert_tx_headers(&out)
}

fn tg91() -> Destination {
    Destination::Group(Talkgroup::try_from(91).unwrap())
}

fn test_voice_config() -> VoiceConfig {
    VoiceConfig {
        gateway: Direction::Both,
        slot: Slot::One,
        destination: tg91(),
        hang_time: Duration::from_millis(500),
        stream_timeout: Duration::from_secs(10),
        tx_timeout: Duration::from_secs(180),
        fm_idle_timeout: Duration::from_millis(500),
        tx_lockout_max: Duration::from_secs(600),
        shutdown_drain: Duration::from_secs(1),
        repeater_id: DmrId::try_from(12345).unwrap(),
        src_id: SubscriberId::try_from(12345).unwrap(),
        color_code: ColorCode::try_from(1).unwrap(),
        callsign: String::new(),
    }
}

/// Standard test rig: a PttMachine plus the receive ends of all
/// outbound channels so tests can assert on emitted frames.  No
/// callsign lookup configured (the JSON omits `call`/`name`).
fn make_machine() -> TestMachine {
    make_machine_with_lookup(None)
}

fn make_machine_with_lookup(callsign_lookup: Option<CallsignLookup>) -> TestMachine {
    make_machine_with_codec(Codec::joint(StubVocoder), callsign_lookup)
}

fn make_machine_with_codec(codec: Codec, callsign_lookup: Option<CallsignLookup>) -> TestMachine {
    make_machine_with_config(codec, callsign_lookup, test_voice_config())
}

fn make_machine_with_config(
    codec: Codec,
    callsign_lookup: Option<CallsignLookup>,
    cfg: VoiceConfig,
) -> TestMachine {
    let (audio_tx, audio_rx) = mpsc::channel(16);
    let (dmrd_out, dmrd_out_rx) = outbound::channel(16);
    let (metadata_tx, metadata_rx) = mpsc::channel(16);
    let m = PttMachine::new(
        cfg,
        PttDiagnostics::default(),
        codec,
        VoiceOutputs {
            audio: audio_tx,
            dmrd: dmrd_out,
            metadata: metadata_tx,
            stats: None,
        },
        callsign_lookup,
        CancellationToken::new(),
    );
    (m, audio_rx, dmrd_out_rx, metadata_rx)
}

fn voice_dmrd(stream_id: u32) -> Dmrd {
    Dmrd {
        seq: 0,
        src_id: dmr_types::SubscriberId::try_from(12345).unwrap(),
        destination: tg91(),
        repeater_id: dmr_types::DmrId::try_from(12345).unwrap(),
        slot: Slot::One,
        burst: Burst::Voice(VoiceSeq::A),
        stream_id: StreamId::from(stream_id),
        dmr_data: [0u8; DMR_DATA_SIZE],
    }
}

fn header_dmrd(stream_id: u32) -> Dmrd {
    Dmrd {
        seq: 0,
        src_id: dmr_types::SubscriberId::try_from(12345).unwrap(),
        destination: tg91(),
        repeater_id: dmr_types::DmrId::try_from(12345).unwrap(),
        slot: Slot::One,
        burst: Burst::Data(DataType::VoiceLcHeader),
        stream_id: StreamId::from(stream_id),
        dmr_data: [0u8; DMR_DATA_SIZE],
    }
}

fn terminator_dmrd(stream_id: u32) -> Dmrd {
    Dmrd {
        seq: 0,
        src_id: dmr_types::SubscriberId::try_from(12345).unwrap(),
        destination: tg91(),
        repeater_id: dmr_types::DmrId::try_from(12345).unwrap(),
        slot: Slot::One,
        burst: Burst::Data(DataType::TerminatorWithLc),
        stream_id: StreamId::from(stream_id),
        dmr_data: [0u8; DMR_DATA_SIZE],
    }
}

/// Back-date the active RX stream's last voice past `STREAM_LOCK`,
/// so another stream may take over.
fn silence_active_rx(m: &mut PttMachine) {
    let PttState::Rx(rx) = &mut m.state else {
        panic!("expected Rx");
    };
    rx.last_voice -= STREAM_LOCK;
}

fn voice_audio() -> AudioFrame {
    AudioFrame::Voice {
        samples: [1000i16; PCM_SAMPLES],
        dmr_stream_id: None,
    }
}

fn unkey_audio() -> AudioFrame {
    AudioFrame::Unkey {
        dmr_stream_id: None,
    }
}

fn is_voice(f: &AudioFrame) -> bool {
    matches!(f, AudioFrame::Voice { .. })
}

fn stream_of(f: &AudioFrame) -> Option<StreamId> {
    match f {
        AudioFrame::Voice { dmr_stream_id, .. } | AudioFrame::Unkey { dmr_stream_id } => {
            *dmr_stream_id
        }
    }
}

fn samples_of(f: &AudioFrame) -> Option<PcmFrame> {
    match f {
        AudioFrame::Voice { samples, .. } => Some(*samples),
        AudioFrame::Unkey { .. } => None,
    }
}

// matches_config: group calls match on dst_id == talkgroup, but
// private calls invert -- inbound dst_id is *our* src_id, since the
// remote peer addressed us.  A naive dst_id == talkgroup check
// (where talkgroup means "TX target") drops every private reply.

fn unit(id: u32) -> Destination {
    Destination::Unit(SubscriberId::try_from(id).unwrap())
}

#[test]
fn matches_config_group_dst_eq_talkgroup() {
    let cfg = test_voice_config();
    let pkt = voice_dmrd(1);
    assert!(matches_config(&pkt, &cfg));
}

#[test]
fn matches_config_private_dst_eq_our_src_id() {
    let mut cfg = test_voice_config();
    cfg.destination = unit(9990);
    cfg.src_id = SubscriberId::try_from(1234567).unwrap();
    let mut pkt = voice_dmrd(1);
    pkt.destination = unit(1234567);
    pkt.src_id = SubscriberId::try_from(9990).unwrap();
    assert!(matches_config(&pkt, &cfg));
}

#[test]
fn matches_config_private_dst_eq_talkgroup_rejects() {
    let mut cfg = test_voice_config();
    cfg.destination = unit(9990);
    cfg.src_id = SubscriberId::try_from(1234567).unwrap();
    let mut pkt = voice_dmrd(1);
    pkt.destination = unit(9990);
    assert!(!matches_config(&pkt, &cfg));
}

#[test]
fn matches_config_call_type_mismatch_rejects() {
    let cfg = test_voice_config();
    let mut pkt = voice_dmrd(1);
    pkt.destination = unit(91);
    assert!(!matches_config(&pkt, &cfg));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_header_starts_rx() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xAA)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0xAA)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_voice_produces_usrp() {
    // Each of the 3 AMBE codewords in the voice burst feeds StubVocoder,
    // which emits the constant `[1000i16; VOICE_SAMPLES]`.  Asserting
    // that every voice frame carries that exact constant catches a
    // bug where the audio path passes the wrong samples through (e.g.
    // a vocoder-output mix-up, sample-buffer reuse, or a silent-frame
    // substitution).
    let (mut m, mut audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xBB)).await;
    m.on_dmrd(&voice_dmrd(0xBB)).await;
    let mut count = 0;
    while let Ok(frame) = audio_rx.try_recv() {
        count += 1;
        let samples = samples_of(&frame).expect("voice frame must carry PCM samples");
        assert!(
            samples.iter().all(|&s| s == 1000),
            "frame {count} samples don't match StubVocoder output: {:?}...",
            &samples[..4]
        );
    }
    assert_eq!(count, 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_seq_gap_counts_dropped_ambe_frames() {
    const HEADER_SEQ: u8 = 250;
    const FIRST_VOICE_SEQ: u8 = 254;
    const LOST_PACKETS: u8 = 2;
    let (audio_tx, _audio_rx) = mpsc::channel(16);
    let (dmrd_out, _dmrd_out_rx) = outbound::channel(16);
    let (metadata_tx, _metadata_rx) = mpsc::channel(16);
    let (stats_tx, mut stats_rx) = mpsc::channel(64);
    let mut m = PttMachine::new(
        test_voice_config(),
        PttDiagnostics::default(),
        Codec::joint(StubVocoder),
        VoiceOutputs {
            audio: audio_tx,
            dmrd: dmrd_out,
            metadata: metadata_tx,
            stats: Some(stats_tx),
        },
        None,
        CancellationToken::new(),
    );
    // Header seq is not a gap baseline: the jump to the first voice
    // seq must not count.  The second voice seq wraps past 255.
    m.on_dmrd(&Dmrd {
        seq: HEADER_SEQ,
        ..header_dmrd(0xBB)
    })
    .await;
    m.on_dmrd(&Dmrd {
        seq: FIRST_VOICE_SEQ,
        ..voice_dmrd(0xBB)
    })
    .await;
    m.on_dmrd(&Dmrd {
        seq: FIRST_VOICE_SEQ.wrapping_add(1 + LOST_PACKETS),
        ..voice_dmrd(0xBB)
    })
    .await;
    let mut dropped = 0;
    while let Ok(evt) = stats_rx.try_recv() {
        if let StatsEvent::Drop { dir, frames } = evt {
            assert_eq!(dir, CallDirection::DmrToFm);
            dropped += usize::try_from(frames).unwrap();
        }
    }
    assert_eq!(dropped, FRAMES_PER_BURST * usize::from(LOST_PACKETS));
}

/// Feed voice bursts on one stream with the given seqs; return the
/// audio frames and the dropped-frame count reported to stats.
async fn rx_voice_seqs(seqs: &[u8]) -> (Vec<AudioFrame>, usize) {
    let (mut m, mut audio_rx, mut stats_rx) = make_machine_with_stats();
    let mut frames = Vec::new();
    for &seq in seqs {
        m.on_dmrd(&Dmrd {
            seq,
            ..voice_dmrd(0x71)
        })
        .await;
        frames.extend(std::iter::from_fn(|| audio_rx.try_recv().ok()));
    }
    let dropped = std::iter::from_fn(|| stats_rx.try_recv().ok())
        .map(|e| match e {
            StatsEvent::Drop { frames, .. } => usize::try_from(frames).unwrap(),
            _ => 0,
        })
        .sum();
    (frames, dropped)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_reordered_voice_dropped_without_rewind() {
    // s, s+2, s+1, s+3: s+2 fills one lost burst; late s+1 is dropped
    // and does not rewind last_seq, so s+3 is in order (no 2nd gap).
    const S: u8 = 254;
    let (frames, dropped) =
        rx_voice_seqs(&[S, S.wrapping_add(2), S.wrapping_add(1), S.wrapping_add(3)]).await;
    assert_eq!(dropped, FRAMES_PER_BURST);
    assert_eq!(frames.len(), FRAMES_PER_BURST * 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_duplicate_voice_dropped() {
    let (frames, dropped) = rx_voice_seqs(&[5, 5, 6]).await;
    assert_eq!(dropped, 0);
    assert_eq!(frames.len(), FRAMES_PER_BURST * 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_terminator_enters_hang() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xCC)).await;
    m.on_dmrd(&terminator_dmrd(0xCC)).await;
    assert!(matches!(m.state, PttState::RxHang(_)));
}

/// Helper: assert the next event is `Call(meta)` and return `meta`.
fn expect_call(rx: &mut mpsc::Receiver<MetaEvent>) -> dmr_events::CallMetadata {
    match rx.try_recv().expect("expected metadata frame") {
        MetaEvent::Call(meta) => meta,
        other => panic!("expected Call, got {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_header_uses_callsign_lookup_when_provided() {
    let lookup: CallsignLookup = std::sync::Arc::new(|id| {
        if id.as_u32() == 12345 {
            Some(("N0CALL".to_string(), "Test".to_string()))
        } else {
            None
        }
    });
    let (mut m, _audio_rx, _dmrd_out_rx, mut metadata_rx) = make_machine_with_lookup(Some(lookup));
    m.on_dmrd(&header_dmrd(0xAA)).await;
    let meta = expect_call(&mut metadata_rx);
    assert_eq!(meta.call.as_deref(), Some("N0CALL"));
    assert_eq!(meta.name.as_deref(), Some("Test"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_header_omits_call_name_on_lookup_miss() {
    let lookup: CallsignLookup = std::sync::Arc::new(|_| None);
    let (mut m, _audio_rx, _dmrd_out_rx, mut metadata_rx) = make_machine_with_lookup(Some(lookup));
    m.on_dmrd(&header_dmrd(0xAA)).await;
    let meta = expect_call(&mut metadata_rx);
    assert!(meta.call.is_none());
    assert!(meta.name.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_header_emits_call_metadata() {
    let (mut m, _audio_rx, _dmrd_out_rx, mut metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xAA)).await;
    let meta = expect_call(&mut metadata_rx);
    // src_id 12345, dst_id 91 from header_dmrd; slot 1, cc 1 from
    // test_voice_config.
    assert_eq!(meta.dmr_id.as_u32(), 12345);
    assert_eq!(meta.destination, tg91());
    assert_eq!(meta.slot, Slot::One);
    assert_eq!(meta.cc.value(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_terminator_clears_metadata() {
    // Header emits a populated Call; terminator emits Clear so a
    // downstream consumer that latches knows to clear.
    let (mut m, _audio_rx, _dmrd_out_rx, mut metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xBE)).await;
    let _hdr = expect_call(&mut metadata_rx);
    m.on_dmrd(&terminator_dmrd(0xBE)).await;
    assert!(matches!(metadata_rx.try_recv(), Ok(MetaEvent::Clear)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_during_rxhang_does_not_double_clear() {
    // Terminator emits Clear and parks the machine in RxHang.
    // A subsequent shutdown while still in RxHang must not emit
    // a second Clear -- a downstream consumer that latches on
    // Clear would log the call twice or, worse, report an
    // active call cleared after it had already ended.
    let (mut m, _audio_rx, _dmrd_out_rx, mut metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xCC)).await;
    let _ = expect_call(&mut metadata_rx);
    m.on_dmrd(&terminator_dmrd(0xCC)).await;
    assert!(matches!(metadata_rx.try_recv(), Ok(MetaEvent::Clear)));
    assert!(matches!(m.state, PttState::RxHang(_)));
    m.on_shutdown().await;
    let extra = metadata_rx.try_recv();
    assert!(
        extra.is_err(),
        "unexpected metadata event after RxHang shutdown: {extra:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_stream_change_emits_new_metadata() {
    // Mid-Rx, a voice frame for a new stream_id clears the old
    // call's metadata, then emits fresh metadata so the consumer
    // learns about the new talker.
    let (mut m, _audio_rx, _dmrd_out_rx, mut metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0x111)).await;
    let _first = expect_call(&mut metadata_rx);
    silence_active_rx(&mut m);
    let mut second = voice_dmrd(0x222);
    second.src_id = SubscriberId::try_from(67890).unwrap();
    m.on_dmrd(&second).await;
    assert!(matches!(metadata_rx.try_recv(), Ok(MetaEvent::Clear)));
    let meta = expect_call(&mut metadata_rx);
    assert_eq!(meta.dmr_id.as_u32(), 67890);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_stream_change_emits_unkey_for_prior_stream() {
    // The audio_tx consumer (usrp::tx_task) keys per-call diagnostic
    // recorders off keyup transitions; a stream change must surface
    // as unkey(prior_sid) -> keyup(new_sid).
    let (mut m, mut audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&voice_dmrd(0x111)).await;
    while let Ok(f) = audio_rx.try_recv() {
        assert_eq!(stream_of(&f), Some(StreamId::from(0x111)));
        assert!(is_voice(&f));
    }
    silence_active_rx(&mut m);
    m.on_dmrd(&voice_dmrd(0x222)).await;
    let unkey = audio_rx
        .try_recv()
        .expect("expected unkey for prior stream");
    assert!(
        !is_voice(&unkey),
        "first frame after stream change must be unkey"
    );
    assert_eq!(stream_of(&unkey), Some(StreamId::from(0x111)));
    let next = audio_rx.try_recv().expect("expected new-stream voice");
    assert!(is_voice(&next));
    assert_eq!(stream_of(&next), Some(StreamId::from(0x222)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_hang_blocks_tx() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.state = PttState::RxHang(Instant::now() + Duration::from_secs(10));
    m.on_audio(&voice_audio()).await;
    assert!(matches!(m.state, PttState::RxHang(_)));
    assert!(dmrd_out_rx.try_recv().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_keyup_sends_headers() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    assert!(matches!(m.state, PttState::Tx(_)));
    next_tx_headers(&mut m, &mut dmrd_out_rx).await;
    assert!(
        dmrd_out_rx.try_recv().is_none(),
        "only headers before voice"
    );
}

/// make_machine with a custom callsign so the TX-entry path
/// builds the corresponding TA header LC into lc_rotation.
fn make_machine_with_callsign(callsign: &str) -> TestMachine {
    let mut cfg = test_voice_config();
    cfg.callsign = callsign.to_string();
    let (audio_tx, audio_rx) = mpsc::channel(16);
    let (dmrd_out, dmrd_out_rx) = outbound::channel(16);
    let (metadata_tx, metadata_rx) = mpsc::channel(16);
    let m = PttMachine::new(
        cfg,
        PttDiagnostics::default(),
        Codec::joint(StubVocoder),
        VoiceOutputs {
            audio: audio_tx,
            dmrd: dmrd_out,
            metadata: metadata_tx,
            stats: None,
        },
        None,
        CancellationToken::new(),
    );
    (m, audio_rx, dmrd_out_rx, metadata_rx)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_with_short_callsign_includes_ta_in_rotation() {
    // Configured callsign fits TA Header (<=7 ASCII chars), so
    // lc_rotation is [voice_lc, ta_header].
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine_with_callsign("N0CALL");
    m.on_audio(&voice_audio()).await;
    let PttState::Tx(tx) = &m.state else {
        unreachable!()
    };
    assert_eq!(tx.lc_rotation.len(), 2, "voice + TA expected");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_with_empty_callsign_omits_ta() {
    // No callsign -> no TA -> single-entry rotation, voice LC
    // every superframe (existing behavior preserved).
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine_with_callsign("");
    m.on_audio(&voice_audio()).await;
    let PttState::Tx(tx) = &m.state else {
        unreachable!()
    };
    assert_eq!(tx.lc_rotation.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_with_long_callsign_includes_ta_blocks() {
    // 15-char alias -> header + 1 block -> rotation = V, H, V, B1.
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) =
        make_machine_with_callsign("N0CALL Operator");
    m.on_audio(&voice_audio()).await;
    let PttState::Tx(tx) = &m.state else {
        unreachable!()
    };
    assert_eq!(tx.lc_rotation.len(), 4, "V, H, V, B1 expected");
}

/// Longest alias (header + 3 blocks): the voice LC interleaves with
/// each TA LC in turn, V, H, V, B1, V, B2, V, B3.
const MAX_ALIAS: &str = "N0CALL Operator N0CALL Operator";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lc_rotation_interleaves_voice_with_each_ta_lc() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine_with_callsign(MAX_ALIAS);
    m.on_audio(&voice_audio()).await;
    let PttState::Tx(tx) = &m.state else {
        unreachable!()
    };
    let cfg = test_voice_config();
    let voice = build_fragments(&build_voice_lc_body(cfg.destination, cfg.src_id));
    let ta = encode_talker_alias_lcs(MAX_ALIAS);
    assert_eq!(ta.len(), 4, "header + 3 blocks");
    let expected: Vec<_> = ta
        .iter()
        .flat_map(|bits| [voice, build_fragments(bits)])
        .collect();
    assert_eq!(tx.lc_rotation, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_voice_lc_airs_every_other_superframe() {
    // On the wire: the embedded LC in bursts B-E repeats the voice LC
    // on even superframes; odd ones carry four distinct TA LCs.
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine_with_callsign(MAX_ALIAS);
    let rotation = 2 * encode_talker_alias_lcs(MAX_ALIAS).len();
    let superframe_pcm = FRAMES_PER_BURST * usize::try_from(SUPERFRAME_BURSTS).unwrap();
    let mut embedded: Vec<Vec<[u8; 6]>> = Vec::new();
    for _ in 0..rotation {
        feed_audio(&mut m, superframe_pcm).await;
        // Drain per superframe to stay within the voice budget.
        let superframe = std::iter::from_fn(|| next_packet(&mut dmrd_out_rx))
            .map(|pkt| Dmrd::parse(&pkt).unwrap())
            .filter(|d| {
                matches!(
                    d.burst,
                    Burst::Voice(VoiceSeq::B | VoiceSeq::C | VoiceSeq::D | VoiceSeq::E)
                )
            })
            .map(|d| dmr_wire::frame::extract_sync_section(&d.dmr_data))
            .collect();
        embedded.push(superframe);
    }
    let (voice, ta): (Vec<_>, Vec<_>) = embedded.iter().enumerate().partition(|(i, _)| i % 2 == 0);
    assert!(voice.iter().all(|(_, e)| *e == voice[0].1));
    for (i, (_, a)) in ta.iter().enumerate() {
        assert_ne!(*a, voice[0].1, "TA superframe carries voice LC");
        for (_, b) in &ta[i + 1..] {
            assert_ne!(a, b, "TA LCs repeat");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_with_oversized_callsign_omits_ta() {
    // >31 chars -> TA encoder returns empty -> voice-only rotation.
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) =
        make_machine_with_callsign("THIRTYTWOCHARTHIRTYTWOCHARTHIRTY2");
    m.on_audio(&voice_audio()).await;
    let PttState::Tx(tx) = &m.state else {
        unreachable!()
    };
    assert_eq!(tx.lc_rotation.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_superframe_idx_advances_on_vseq_wrap() {
    // Send one full superframe worth of audio (6 bursts * 3 PCM
    // frames = 18 frames) and verify superframe_idx incremented.
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine_with_callsign("N0CALL");
    // 18 voice frames -> 6 bursts (one per FRAMES_PER_BURST=3
    // pcm frames) -> superframe_idx = 1 after wrap.
    for _ in 0..18 {
        m.on_audio(&voice_audio()).await;
    }
    let PttState::Tx(tx) = &m.state else {
        unreachable!()
    };
    assert!(
        tx.superframe_idx >= 1,
        "expected superframe_idx>=1 after one superframe, got {}",
        tx.superframe_idx
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lc_rotation_alternates_across_superframes() {
    // With voice + TA configured (rotation len 2), the embedded
    // LC fragment carried in a given vseq slot must differ
    // between consecutive superframes.  A rotation that gets
    // stuck on index 0 would emit the voice LC every superframe
    // and never put TA on air -- silent regression we'd only
    // notice with a DMR receiver.  Keying off vseq=1 (fragment 0)
    // since fragment 0 has the LCSS=1 distinct LC payload.
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine_with_callsign("N0CALL");
    // 36 PCM frames -> 12 bursts -> 2 full superframes.
    feed_audio(&mut m, 36).await;
    next_tx_headers(&mut m, &mut dmrd_out_rx).await;
    let mut frag0: Vec<[u8; 4]> = Vec::new();
    while let Some(pkt) = next_packet(&mut dmrd_out_rx) {
        let dmrd = Dmrd::parse(&pkt).unwrap();
        if dmrd.burst == Burst::Voice(VoiceSeq::B) {
            let emb = dmr_wire::frame::extract_sync_section(&dmrd.dmr_data);
            frag0.push([emb[1], emb[2], emb[3], emb[4]]);
        }
    }
    assert!(
        frag0.len() >= 2,
        "expected >= 2 superframes; got {}",
        frag0.len()
    );
    assert_ne!(frag0[0], frag0[1], "LC rotation did not advance");
}

/// Release every paced TX packet (call or tail) at once, as the
/// select loop would over successive `BURST_INTERVAL`s.
async fn release_paced(m: &mut PttMachine) {
    loop {
        match &mut m.state {
            PttState::Tx(tx) if tx.pacer.deadline().is_some() => {
                tx.pacer.next_send = Instant::now();
            }
            PttState::TxTail(tail) => tail.pacer.next_send = Instant::now(),
            _ => return,
        }
        m.on_timeout().await;
    }
}

/// Feed `frames` keyed FM frames, releasing paced packets after each
/// so no burst waits on the voice backlog.
async fn feed_audio(m: &mut PttMachine, frames: usize) {
    for _ in 0..frames {
        m.on_audio(&voice_audio()).await;
        release_paced(m).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_unkey_sends_terminator() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    m.on_audio(&unkey_audio()).await;
    release_paced(&mut m).await;
    assert!(matches!(m.state, PttState::Idle));
    let mut last = None;
    while let Some(pkt) = next_packet(&mut dmrd_out_rx) {
        last = Some(pkt);
    }
    let dmrd = Dmrd::parse(last.as_ref().unwrap()).unwrap();
    assert_eq!(dmrd.burst, Burst::Data(DataType::TerminatorWithLc));
}

/// Assert the decoder tail reaches FM on `stream_id` immediately
/// before its unkey, i.e. ahead of the next stream's audio.
fn assert_tail_precedes_unkey(audio_rx: &mut mpsc::Receiver<AudioFrame>, stream_id: u32) {
    let frames: Vec<_> = std::iter::from_fn(|| audio_rx.try_recv().ok()).collect();
    let unkey = frames
        .iter()
        .position(|f| !is_voice(f) && stream_of(f) == Some(StreamId::from(stream_id)))
        .expect("expected unkey");
    assert!(unkey >= TAIL_FRAMES, "tail missing before unkey");
    for f in &frames[unkey - TAIL_FRAMES..unkey] {
        assert!(is_voice(f));
        assert_eq!(stream_of(f), Some(StreamId::from(stream_id)));
        let samples = samples_of(f).expect("tail frame carries PCM");
        assert!(samples.iter().all(|&s| s == TAIL_SAMPLE), "not tail PCM");
    }
}

/// RX call with a voice burst through a decoder that holds a tail.
async fn rx_with_tail() -> (PttMachine, mpsc::Receiver<AudioFrame>) {
    let (mut m, audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine_with_codec(
        Codec::split(Box::new(StubVocoder), Box::new(TailDecoder)),
        None,
    );
    m.on_dmrd(&header_dmrd(0x31)).await;
    m.on_dmrd(&voice_dmrd(0x31)).await;
    (m, audio_rx)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_terminator_flushes_decoder_before_unkey() {
    let (mut m, mut audio_rx) = rx_with_tail().await;
    m.on_dmrd(&terminator_dmrd(0x31)).await;
    assert_tail_precedes_unkey(&mut audio_rx, 0x31);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_timeout_flushes_decoder_before_unkey() {
    let (mut m, mut audio_rx) = rx_with_tail().await;
    m.on_timeout().await;
    assert_tail_precedes_unkey(&mut audio_rx, 0x31);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_stream_change_flushes_decoder_before_unkey() {
    let (mut m, mut audio_rx) = rx_with_tail().await;
    silence_active_rx(&mut m);
    m.on_dmrd(&voice_dmrd(0x32)).await;
    assert_tail_precedes_unkey(&mut audio_rx, 0x31);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_new_stream_header_ends_old_call_first() {
    // A header for a new stream mid-Rx ends the old call exactly like
    // a stream change on voice: tail, unkey, CallEnd, then the new call.
    let (audio_tx, mut audio_rx) = mpsc::channel(16);
    let (dmrd_out, _dmrd_out_rx) = outbound::channel(16);
    let (metadata_tx, mut metadata_rx) = mpsc::channel(16);
    let (stats_tx, mut stats_rx) = mpsc::channel(64);
    let mut m = PttMachine::new(
        test_voice_config(),
        PttDiagnostics::default(),
        Codec::split(Box::new(StubVocoder), Box::new(TailDecoder)),
        VoiceOutputs {
            audio: audio_tx,
            dmrd: dmrd_out,
            metadata: metadata_tx,
            stats: Some(stats_tx),
        },
        None,
        CancellationToken::new(),
    );
    m.on_dmrd(&header_dmrd(0x31)).await;
    m.on_dmrd(&voice_dmrd(0x31)).await;
    let _ = expect_call(&mut metadata_rx);
    // No silence needed: a header takes over a live stream at once.
    m.on_dmrd(&header_dmrd(0x32)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x32)));
    assert_tail_precedes_unkey(&mut audio_rx, 0x31);
    assert!(matches!(metadata_rx.try_recv(), Ok(MetaEvent::Clear)));
    assert_eq!(expect_call(&mut metadata_rx).dmr_id.as_u32(), 12345);
    let boundaries: Vec<_> = std::iter::from_fn(|| stats_rx.try_recv().ok())
        .filter(|e| matches!(e, StatsEvent::CallStart { .. } | StatsEvent::CallEnd { .. }))
        .collect();
    assert!(
        matches!(
            boundaries[..],
            [
                StatsEvent::CallStart { .. },
                StatsEvent::CallEnd {
                    dir: CallDirection::DmrToFm,
                    reason: TerminationReason::Normal,
                },
                StatsEvent::CallStart { .. },
            ]
        ),
        "got {boundaries:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_gap_boundary_plays_out_decoder_tail() {
    // A gap past GAP_BOUNDARY_PACKETS resets the decoder mid-stream;
    // the pre-gap tail plays out first, with no unkey (same stream).
    // rx_with_tail left last_seq = 0; continue in order.
    const FIRST_SEQ: u8 = 1;
    const BOUNDARY_GAP: u8 = 10;
    let (mut m, mut audio_rx) = rx_with_tail().await;
    m.on_dmrd(&Dmrd {
        seq: FIRST_SEQ,
        ..voice_dmrd(0x31)
    })
    .await;
    let _ = std::iter::from_fn(|| audio_rx.try_recv().ok()).count();
    m.on_dmrd(&Dmrd {
        seq: FIRST_SEQ + BOUNDARY_GAP,
        ..voice_dmrd(0x31)
    })
    .await;
    let frames: Vec<_> = std::iter::from_fn(|| audio_rx.try_recv().ok()).collect();
    assert_eq!(
        frames.len(),
        TAIL_FRAMES + FRAMES_PER_BURST,
        "got {frames:?}"
    );
    assert!(frames.iter().all(is_voice), "no unkey mid-stream");
    for f in &frames[..TAIL_FRAMES] {
        assert!(samples_of(f).unwrap().iter().all(|&s| s == TAIL_SAMPLE));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_shutdown_flushes_decoder_before_unkey() {
    let (mut m, mut audio_rx) = rx_with_tail().await;
    m.on_shutdown().await;
    assert_tail_precedes_unkey(&mut audio_rx, 0x31);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_unkey_flushes_encoder_tail_before_terminator() {
    // One full burst, then unkey: the encoder tail goes out as one
    // more burst (tail + AMBE silence padding) ahead of the terminator.
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) =
        make_machine_with_codec(with_encoder(TailEncoder), None);
    for _ in 0..FRAMES_PER_BURST {
        m.on_audio(&voice_audio()).await;
    }
    m.on_audio(&unkey_audio()).await;
    release_paced(&mut m).await;
    let out: Vec<_> = std::iter::from_fn(|| dmrd_out_rx.try_recv()).collect();
    assert_tx_stream_order(&out);
    assert_eq!(
        out.len(),
        TX_HEADERS + 3,
        "headers + burst + tail burst + term"
    );
    let tail = Dmrd::parse(out[TX_HEADERS + 1].packet()).unwrap();
    assert_eq!(
        extract_ambe(&tail.dmr_data),
        [TAIL_AMBE, *ambe::SILENCE_FRAME, *ambe::SILENCE_FRAME]
    );
}

/// Key up and send one full burst plus one leftover PCM frame, so
/// the TX-end path has a partial burst to flush before the
/// terminator.
async fn tx_with_partial_burst() -> (PttMachine, DmrdOutReceiver) {
    let (mut m, _audio_rx, dmrd_out_rx, _metadata_rx) = make_machine();
    for _ in 0..=FRAMES_PER_BURST {
        m.on_audio(&voice_audio()).await;
    }
    (m, dmrd_out_rx)
}

/// The final flushed voice burst must be queued before the
/// terminator on every TX-end path, or BM sees voice after
/// end-of-call.
fn assert_flush_precedes_terminator(mut rx: DmrdOutReceiver) {
    let out: Vec<_> = std::iter::from_fn(|| rx.try_recv()).collect();
    assert_tx_stream_order(&out);
    assert_eq!(
        out.len(),
        TX_HEADERS + 3,
        "headers + full burst + flushed burst + term"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_unkey_terminator_follows_flushed_voice() {
    let (mut m, rx) = tx_with_partial_burst().await;
    m.on_audio(&unkey_audio()).await;
    release_paced(&mut m).await;
    assert_flush_precedes_terminator(rx);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_timeout_terminator_follows_flushed_voice() {
    let (mut m, rx) = tx_with_partial_burst().await;
    if let PttState::Tx(ref mut tx) = m.state {
        tx.started = Instant::now() - test_voice_config().tx_timeout - Duration::from_secs(1);
    }
    m.on_timeout().await;
    release_paced(&mut m).await;
    assert_flush_precedes_terminator(rx);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_shutdown_terminator_follows_flushed_voice() {
    let (mut m, rx) = tx_with_partial_burst().await;
    m.on_shutdown().await;
    assert_flush_precedes_terminator(rx);
}

/// Key up, send one full burst plus one leftover frame through
/// `TailEncoder`, then unkey: the tail holds the partial burst, one
/// encoder-tail burst and the terminator.
async fn tx_in_tail() -> (PttMachine, DmrdOutReceiver) {
    let (mut m, _audio_rx, dmrd_out_rx, _metadata_rx) =
        make_machine_with_codec(with_encoder(TailEncoder), None);
    feed_audio(&mut m, FRAMES_PER_BURST + 1).await;
    m.on_audio(&unkey_audio()).await;
    assert!(matches!(m.state, PttState::TxTail(_)));
    (m, dmrd_out_rx)
}

/// Packets of the tail above: partial burst, encoder tail, terminator.
const TAIL_PACKETS: usize = 3;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_tail_paced_one_packet_per_burst_interval() {
    let (mut m, mut rx) = tx_in_tail().await;
    // Headers + the one full burst; the tail waits for its slots.
    assert_eq!(std::iter::from_fn(|| rx.try_recv()).count(), TX_HEADERS + 1);
    m.on_timeout().await;
    assert!(rx.try_recv().is_none(), "released before its slot");
    let mut released = Vec::new();
    while matches!(m.state, PttState::TxTail(_)) {
        let due = m.deadline();
        tokio::time::sleep_until(due).await;
        m.on_timeout().await;
        let out: Vec<_> = std::iter::from_fn(|| rx.try_recv()).collect();
        assert_eq!(out.len(), 1, "one packet per slot");
        released.extend(out);
        if matches!(m.state, PttState::TxTail(_)) {
            assert_eq!(m.deadline(), due + BURST_INTERVAL);
        }
    }
    assert_eq!(released.len(), TAIL_PACKETS);
    assert!(matches!(
        released[..],
        [Outbound::Voice(_), Outbound::Voice(_), Outbound::Control(_)]
    ));
    assert!(matches!(m.state, PttState::Idle));
}

/// One FM (USRP) frame period.
const FM_FRAME: Duration = Duration::from_millis(20);

/// An emitted DMRD packet and when it was queued, relative to key-up.
type Timed = (Duration, Dmrd);

/// Drive `m` as `voice_task` would on paused time: `frames` keyed FM
/// frames one per `FM_FRAME` from now, then `end` (if any) one
/// `FM_FRAME` later, firing `on_timeout` at each deadline, until
/// `until` past key-up.  Returns what reached the outbound queue.
async fn run_paced(
    m: &mut PttMachine,
    rx: &mut DmrdOutReceiver,
    frames: u32,
    end: Option<AudioFrame>,
    until: Duration,
) -> Vec<Timed> {
    let t0 = Instant::now();
    let mut out = Vec::new();
    let mut fed = 0;
    let mut end = end;
    loop {
        let now = Instant::now();
        let at = now - t0;
        if now >= t0 + FM_FRAME * fed {
            if fed < frames {
                m.on_audio(&voice_audio()).await;
                fed += 1;
            } else if let Some(frame) = end.take() {
                m.on_audio(&frame).await;
            }
        }
        if Instant::now() >= m.deadline() {
            m.on_timeout().await;
        }
        out.extend(
            std::iter::from_fn(|| rx.try_recv()).map(|o| (at, Dmrd::parse(o.packet()).unwrap())),
        );
        if at >= until {
            return out;
        }
        let next_audio = t0 + FM_FRAME * fed;
        let next = if fed < frames || end.is_some() {
            next_audio.min(m.deadline())
        } else {
            m.deadline()
        };
        tokio::time::sleep_until(next.min(t0 + until)).await;
    }
}

fn is_header(d: &Dmrd) -> bool {
    d.burst == Burst::Data(DataType::VoiceLcHeader)
}

fn is_voice_burst(d: &Dmrd) -> bool {
    matches!(d.burst, Burst::Voice(_) | Burst::VoiceSync)
}

/// Assert `out` is sent one packet per burst slot from key-up, in
/// consecutive DMRD seq order.
fn assert_one_per_slot(out: &[Timed]) {
    for (i, (at, d)) in out.iter().enumerate() {
        assert_eq!(
            *at,
            BURST_INTERVAL * u32::try_from(i).unwrap(),
            "packet {i}: {d:?}"
        );
        assert_eq!(usize::from(d.seq), i, "seq order");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn tx_headers_paced_then_voice_follows_last_header() {
    // Keyed FM for 6 bursts: the headers take slots 0-2; voice held
    // behind them goes right after the last one, later voice as soon
    // as it is encoded.  None lost, all in seq order.
    const BURSTS: u32 = 6;
    let (mut m, _audio_rx, mut rx, _metadata_rx) = make_machine();
    let per_burst = u32::try_from(FRAMES_PER_BURST).unwrap();
    let frames = BURSTS * per_burst;
    let until = BURST_INTERVAL * BURSTS;
    let out = run_paced(&mut m, &mut rx, frames, None, until).await;
    assert_eq!(
        out.len(),
        TX_HEADERS + usize::try_from(BURSTS).unwrap(),
        "{out:?}"
    );
    let (headers, voice) = out.split_at(TX_HEADERS);
    assert!(headers.iter().all(|(_, d)| is_header(d)));
    assert!(voice.iter().all(|(_, d)| is_voice_burst(d)));
    assert_eq!(voice[0].1.burst, Burst::VoiceSync);
    assert_one_per_slot(headers);
    let last_header = headers[TX_HEADERS - 1].0;
    for (k, (at, _)) in (0u32..).zip(voice) {
        // Burst k is encoded when its last FM frame arrives.
        let ready = FM_FRAME * (per_burst * (k + 1) - 1);
        assert_eq!(*at, ready.max(last_header), "voice burst {k}");
    }
    for (i, (_, d)) in out.iter().enumerate() {
        assert_eq!(usize::from(d.seq), i, "seq order");
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn tx_unkey_during_headers_keeps_order_and_pacing() {
    // Unkey before the last header: the remaining headers, the
    // flushed burst and the terminator still go one per slot.
    let (mut m, _audio_rx, mut rx, _metadata_rx) = make_machine();
    let until = BURST_INTERVAL * u32::try_from(TX_HEADERS + 2).unwrap();
    let out = run_paced(&mut m, &mut rx, 1, Some(unkey_audio()), until).await;
    assert!(matches!(m.state, PttState::Idle));
    assert_eq!(out.len(), TX_HEADERS + 2, "{out:?}");
    assert!(out[..TX_HEADERS].iter().all(|(_, d)| is_header(d)));
    assert!(is_voice_burst(&out[TX_HEADERS].1));
    assert_eq!(
        out[TX_HEADERS + 1].1.burst,
        Burst::Data(DataType::TerminatorWithLc)
    );
    assert_one_per_slot(&out);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn tx_shutdown_during_headers_releases_unpaced_in_order() {
    let (mut m, _audio_rx, mut rx, _metadata_rx) = make_machine();
    for _ in 0..FRAMES_PER_BURST {
        m.on_audio(&voice_audio()).await;
    }
    assert_eq!(
        std::iter::from_fn(|| rx.try_recv()).count(),
        1,
        "one header at once"
    );
    m.on_shutdown().await;
    let out: Vec<_> = std::iter::from_fn(|| rx.try_recv()).collect();
    assert_eq!(out.len(), TX_HEADERS - 1 + 2, "headers + burst + term");
    let parsed: Vec<_> = out
        .iter()
        .map(|o| Dmrd::parse(o.packet()).unwrap())
        .collect();
    assert!(parsed[..TX_HEADERS - 1].iter().all(is_header));
    assert!(is_voice_burst(&parsed[TX_HEADERS - 1]));
    assert_eq!(
        parsed[TX_HEADERS].burst,
        Burst::Data(DataType::TerminatorWithLc)
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn network_reset_during_headers_drops_queued_packets() {
    let (mut m, _audio_rx, mut rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    let _ = std::iter::from_fn(|| rx.try_recv()).count();
    m.on_control(ControlEvent::NetworkReset).await;
    tokio::time::advance(BURST_INTERVAL * u32::try_from(TX_HEADERS).unwrap()).await;
    m.on_timeout().await;
    assert!(
        rx.try_recv().is_none(),
        "old call's headers reached new session"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_voice_backlog_bounded() {
    // FM audio far faster than real time: past the backlog the
    // oldest held bursts are dropped, so the newest go out.
    let (mut m, _audio_rx, mut rx, _metadata_rx) = make_machine();
    for _ in 0..FRAMES_PER_BURST * (TX_VOICE_BACKLOG + 2) {
        m.on_audio(&voice_audio()).await;
    }
    release_paced(&mut m).await;
    let voice: Vec<_> = std::iter::from_fn(|| rx.try_recv())
        .filter(|o| matches!(o, Outbound::Voice(_)))
        .map(|o| Dmrd::parse(o.packet()).unwrap())
        .collect();
    assert_eq!(voice.len(), TX_VOICE_BACKLOG);
    // Bursts A and B were dropped; C is the oldest kept.
    assert_eq!(voice[0].burst, Burst::Voice(VoiceSeq::C));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_keyup_during_tail_releases_tail_then_starts_new_call() {
    let (mut m, mut rx) = tx_in_tail().await;
    m.on_audio(&voice_audio()).await;
    let PttState::Tx(ref tx) = m.state else {
        panic!("expected a new Tx call");
    };
    let new_stream = tx.stream_id;
    release_paced(&mut m).await;
    let out: Vec<_> = std::iter::from_fn(|| rx.try_recv()).collect();
    let (old, new) = out.split_at(out.len().saturating_sub(TX_HEADERS));
    assert_tx_stream_order(old);
    assert_eq!(old.len(), TX_HEADERS + 1 + TAIL_PACKETS);
    assert_eq!(assert_tx_headers(new).stream_id, new_stream);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_shutdown_during_tail_releases_unpaced() {
    let (mut m, mut rx) = tx_in_tail().await;
    m.on_shutdown().await;
    assert!(matches!(m.state, PttState::Idle));
    let out: Vec<_> = std::iter::from_fn(|| rx.try_recv()).collect();
    assert_tx_stream_order(&out);
    assert_eq!(out.len(), TX_HEADERS + 1 + TAIL_PACKETS);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_blocked_during_tx_tail() {
    let (mut m, _rx) = tx_in_tail().await;
    m.on_dmrd(&header_dmrd(0xEF)).await;
    assert!(matches!(m.state, PttState::TxTail(_)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn network_reset_drops_tx_tail() {
    let (mut m, mut rx) = tx_in_tail().await;
    let _ = std::iter::from_fn(|| rx.try_recv()).count();
    m.on_control(ControlEvent::NetworkReset).await;
    assert!(matches!(m.state, PttState::Idle));
    m.on_timeout().await;
    assert!(rx.try_recv().is_none(), "stale tail reached new session");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn network_reset_keeps_rx() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0x99)).await;
    m.on_control(ControlEvent::NetworkReset).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x99)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_blocked_during_rx() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xDD)).await;
    assert!(matches!(m.state, PttState::Rx(_)));
    m.on_audio(&voice_audio()).await;
    assert!(matches!(m.state, PttState::Rx(_)));
    assert!(dmrd_out_rx.try_recv().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_blocked_during_tx() {
    let (mut m, mut audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    assert!(matches!(m.state, PttState::Tx(_)));
    m.on_dmrd(&header_dmrd(0xEE)).await;
    assert!(matches!(m.state, PttState::Tx(_)));
    assert!(audio_rx.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_during_hang_restarts_rx() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.state = PttState::RxHang(Instant::now() + Duration::from_secs(10));
    m.on_dmrd(&header_dmrd(0xFF)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0xFF)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_timeout_emits_unkey_and_enters_hang() {
    // Simulate an Rx state whose last_voice is old enough that
    // the outer select would have fired sleep_until.  Calling
    // on_timeout unconditionally processes the state.
    let (mut m, mut audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0x11)).await;
    let _ = audio_rx.try_recv(); // drain anything from header
    m.on_timeout().await;
    let f = audio_rx.try_recv().expect("expected unkey on timeout");
    assert!(!is_voice(&f));
    assert!(matches!(m.state, PttState::RxHang(_)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_hang_timeout_returns_to_idle() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.state = PttState::RxHang(Instant::now());
    m.on_timeout().await;
    assert!(matches!(m.state, PttState::Idle));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_timeout_emits_terminator() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await; // enter Tx, emits header
    let _ = next_packet(&mut dmrd_out_rx); // drain header
    // Back-date started so tx_timeout has elapsed.
    if let PttState::Tx(ref mut tx) = m.state {
        tx.started = Instant::now() - Duration::from_secs(181);
    }
    m.on_timeout().await;
    release_paced(&mut m).await;
    let mut saw_term = false;
    while let Some(pkt) = next_packet(&mut dmrd_out_rx) {
        let dmrd = Dmrd::parse(&pkt).unwrap();
        if dmrd.burst == Burst::Data(DataType::TerminatorWithLc) {
            saw_term = true;
        }
    }
    assert!(saw_term, "expected terminator after TX timeout");
}

/// Drive a TX call past `tx_timeout` while FM stays keyed; returns
/// the control packets emitted so far (voice bursts are discarded).
async fn run_stuck_key_past_timeout(
    m: &mut PttMachine,
    dmrd_out_rx: &mut DmrdOutReceiver,
) -> Vec<Dmrd> {
    m.on_audio(&voice_audio()).await;
    if let PttState::Tx(ref mut tx) = m.state {
        tx.started = Instant::now() - Duration::from_secs(181);
    }
    m.on_timeout().await;
    release_paced(m).await;
    for _ in 0..(3 * FRAMES_PER_BURST) {
        m.on_audio(&voice_audio()).await;
    }
    std::iter::from_fn(|| dmrd_out_rx.try_recv())
        .filter_map(|out| match out {
            Outbound::Control(pkt) => Some(Dmrd::parse(&pkt).unwrap()),
            Outbound::Voice(_) => None,
        })
        .collect()
}

fn count_burst(pkts: &[Dmrd], burst: Burst) -> usize {
    pkts.iter().filter(|d| d.burst == burst).count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_timeout_locks_out_stuck_key() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    let pkts = run_stuck_key_past_timeout(&mut m, &mut dmrd_out_rx).await;
    assert_eq!(
        count_burst(&pkts, Burst::Data(DataType::VoiceLcHeader)),
        TX_HEADERS
    );
    assert_eq!(
        count_burst(&pkts, Burst::Data(DataType::TerminatorWithLc)),
        1
    );
    assert!(matches!(m.state, PttState::Idle));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lockout_cleared_by_unkey() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    run_stuck_key_past_timeout(&mut m, &mut dmrd_out_rx).await;
    m.on_audio(&unkey_audio()).await;
    assert!(
        dmrd_out_rx.try_recv().is_none(),
        "unkey in lockout must not emit a terminator"
    );
    m.on_audio(&voice_audio()).await;
    assert!(matches!(m.state, PttState::Tx(_)));
    next_tx_headers(&mut m, &mut dmrd_out_rx).await;
}

/// Back-date a TX call's last keyed audio past `fm_idle_timeout`, as
/// if the unkey was lost.
fn lose_unkey(m: &mut PttMachine) {
    let PttState::Tx(ref mut tx) = m.state else {
        panic!("expected Tx");
    };
    tx.last_audio = Instant::now() - test_voice_config().fm_idle_timeout;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_deadline_tracks_fm_idle() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    release_paced(&mut m).await;
    let PttState::Tx(ref tx) = m.state else {
        panic!("expected Tx");
    };
    assert_eq!(
        m.deadline(),
        tx.last_audio + test_voice_config().fm_idle_timeout
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lost_unkey_ends_after_fm_idle_without_lockout() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    for _ in 0..=FRAMES_PER_BURST {
        m.on_audio(&voice_audio()).await;
    }
    lose_unkey(&mut m);
    m.on_timeout().await;
    release_paced(&mut m).await;
    assert!(matches!(m.state, PttState::Idle));
    assert!(m.tx_lockout.is_none(), "FM idle must not lock out");
    let out: Vec<_> = std::iter::from_fn(|| dmrd_out_rx.try_recv()).collect();
    assert_tx_stream_order(&out);
    // The next over starts a fresh call.
    m.on_audio(&voice_audio()).await;
    assert!(matches!(m.state, PttState::Tx(_)));
    next_tx_headers(&mut m, &mut dmrd_out_rx).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_timeout_before_fm_idle_still_locks_out() {
    // Both limits passed: tx_timeout wins, so a stuck key locks out.
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    lose_unkey(&mut m);
    if let PttState::Tx(ref mut tx) = m.state {
        tx.started = Instant::now() - test_voice_config().tx_timeout;
    }
    m.on_timeout().await;
    assert!(m.tx_lockout.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lockout_cleared_by_fm_idle() {
    // Stuck key released but its unkey lost: the next over, arriving
    // after an FM-idle gap, must not be swallowed by the lockout.
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    run_stuck_key_past_timeout(&mut m, &mut dmrd_out_rx).await;
    let lockout = m.tx_lockout.as_mut().expect("locked out");
    lockout.last_audio = Instant::now() - test_voice_config().fm_idle_timeout;
    m.on_audio(&voice_audio()).await;
    assert!(m.tx_lockout.is_none());
    assert!(matches!(m.state, PttState::Tx(_)));
    next_tx_headers(&mut m, &mut dmrd_out_rx).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lockout_expires_after_max_while_keyed() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    run_stuck_key_past_timeout(&mut m, &mut dmrd_out_rx).await;
    // Still keyed just short of the max: stays locked out.
    let max = test_voice_config().tx_lockout_max;
    m.tx_lockout.as_mut().expect("locked out").since = Instant::now() - max / 2;
    m.on_audio(&voice_audio()).await;
    assert!(m.tx_lockout.is_some());
    assert!(dmrd_out_rx.try_recv().is_none());
    // Past the max: keyed audio starts a new call.
    m.tx_lockout.as_mut().expect("locked out").since = Instant::now() - max;
    m.on_audio(&voice_audio()).await;
    assert!(m.tx_lockout.is_none());
    assert!(matches!(m.state, PttState::Tx(_)));
    next_tx_headers(&mut m, &mut dmrd_out_rx).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lockout_max_zero_is_unbounded() {
    let cfg = VoiceConfig {
        tx_lockout_max: Duration::ZERO,
        ..test_voice_config()
    };
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) =
        make_machine_with_config(Codec::joint(StubVocoder), None, cfg);
    run_stuck_key_past_timeout(&mut m, &mut dmrd_out_rx).await;
    m.tx_lockout.as_mut().expect("locked out").since =
        Instant::now() - test_voice_config().tx_lockout_max;
    m.on_audio(&voice_audio()).await;
    assert!(m.tx_lockout.is_some());
    assert!(dmrd_out_rx.try_recv().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_lockout_survives_network_reset() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    run_stuck_key_past_timeout(&mut m, &mut dmrd_out_rx).await;
    m.on_control(ControlEvent::NetworkReset).await;
    assert!(m.tx_lockout.is_some());
    m.on_audio(&voice_audio()).await;
    assert!(dmrd_out_rx.try_recv().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_timeout_enforced_on_audio_backlog() {
    // Keyed audio past tx_timeout ends the call even if the
    // select-loop timeout never got to run.
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    if let PttState::Tx(ref mut tx) = m.state {
        tx.started = Instant::now() - test_voice_config().tx_timeout;
    }
    m.on_audio(&voice_audio()).await;
    release_paced(&mut m).await;
    assert!(matches!(m.state, PttState::Idle));
    assert!(m.tx_lockout.is_some());
    let pkts: Vec<_> = std::iter::from_fn(|| dmrd_out_rx.try_recv())
        .map(|out| Dmrd::parse(out.packet()).unwrap())
        .collect();
    assert_eq!(
        count_burst(&pkts, Burst::Data(DataType::TerminatorWithLc)),
        1
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_allowed_during_tx_lockout() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    run_stuck_key_past_timeout(&mut m, &mut dmrd_out_rx).await;
    m.on_dmrd(&header_dmrd(0x77)).await;
    assert!(matches!(m.state, PttState::Rx(_)));
    // RX ending (terminator, then hang expiry) must not clear the
    // lockout: a still-stuck key stays blocked once back in Idle.
    m.on_audio(&voice_audio()).await;
    m.on_dmrd(&terminator_dmrd(0x77)).await;
    assert!(matches!(m.state, PttState::RxHang(_)));
    while matches!(m.state, PttState::RxHang(_)) {
        tokio::time::sleep(FM_FRAME).await;
        m.on_audio(&voice_audio()).await;
        if Instant::now() >= m.deadline() {
            m.on_timeout().await;
        }
    }
    assert!(matches!(m.state, PttState::Idle));
    m.on_audio(&voice_audio()).await;
    assert!(matches!(m.state, PttState::Idle));
    assert!(m.tx_lockout.is_some());
    assert!(dmrd_out_rx.try_recv().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_timeout_is_noop() {
    let (mut m, mut audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_timeout().await;
    assert!(matches!(m.state, PttState::Idle));
    assert!(audio_rx.try_recv().is_err());
    assert!(dmrd_out_rx.try_recv().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_voice_for_different_stream_switches_stream_id() {
    // Mid-Rx, a voice frame for a new stream_id re-homes Rx onto
    // the new stream rather than dropping or starting a parallel
    // state.  Covers the `"RX stream change"` branch.
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xAAA1)).await;
    silence_active_rx(&mut m);
    m.on_dmrd(&voice_dmrd(0xAAA2)).await;
    let PttState::Rx(rx) = &m.state else {
        panic!("expected Rx, got something else");
    };
    assert_eq!(rx.stream_id, StreamId::from(0xAAA2));
}

/// Count CallStart events drained from `stats_rx`.
fn count_call_starts(stats_rx: &mut mpsc::Receiver<StatsEvent>) -> usize {
    std::iter::from_fn(|| stats_rx.try_recv().ok())
        .filter(|e| matches!(e, StatsEvent::CallStart { .. }))
        .count()
}

/// Machine with stats enabled; audio channel sized for `RX_BURSTS`.
fn make_machine_with_stats() -> (
    PttMachine,
    mpsc::Receiver<AudioFrame>,
    mpsc::Receiver<StatsEvent>,
) {
    let (audio_tx, audio_rx) = mpsc::channel(FRAMES_PER_BURST * RX_BURSTS * 2);
    let (dmrd_out, _dmrd_out_rx) = outbound::channel(16);
    let (metadata_tx, _metadata_rx) = mpsc::channel(64);
    let (stats_tx, stats_rx) = mpsc::channel(256);
    let m = PttMachine::new(
        test_voice_config(),
        PttDiagnostics::default(),
        Codec::joint(StubVocoder),
        VoiceOutputs {
            audio: audio_tx,
            dmrd: dmrd_out,
            metadata: metadata_tx,
            stats: Some(stats_tx),
        },
        None,
        CancellationToken::new(),
    );
    (m, audio_rx, stats_rx)
}

/// Voice bursts per stream in the interleave tests.
const RX_BURSTS: usize = 6;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_interleaved_streams_do_not_thrash() {
    // Two live streams interleaved burst by burst: the first one
    // holds the call; the other is ignored, with no unkey.
    let (mut m, mut audio_rx, mut stats_rx) = make_machine_with_stats();
    for seq in 0..u8::try_from(RX_BURSTS).unwrap() {
        m.on_dmrd(&Dmrd {
            seq,
            ..voice_dmrd(0x51)
        })
        .await;
        m.on_dmrd(&Dmrd {
            seq,
            ..voice_dmrd(0x52)
        })
        .await;
    }
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x51)));
    assert_eq!(count_call_starts(&mut stats_rx), 1);
    let frames: Vec<_> = std::iter::from_fn(|| audio_rx.try_recv().ok()).collect();
    assert_eq!(frames.len(), FRAMES_PER_BURST * RX_BURSTS);
    assert!(
        frames
            .iter()
            .all(|f| is_voice(f) && stream_of(f) == Some(StreamId::from(0x51)))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_other_stream_takes_over_after_silence() {
    let (mut m, _audio_rx, mut stats_rx) = make_machine_with_stats();
    m.on_dmrd(&voice_dmrd(0x51)).await;
    m.on_dmrd(&voice_dmrd(0x52)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x51)));
    silence_active_rx(&mut m);
    m.on_dmrd(&voice_dmrd(0x52)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x52)));
    assert_eq!(count_call_starts(&mut stats_rx), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_other_stream_header_takes_over_live_stream() {
    // One switch, then the old stream's voice is locked out.
    let (mut m, _audio_rx, mut stats_rx) = make_machine_with_stats();
    m.on_dmrd(&voice_dmrd(0x51)).await;
    m.on_dmrd(&header_dmrd(0x52)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x52)));
    m.on_dmrd(&voice_dmrd(0x51)).await;
    m.on_dmrd(&voice_dmrd(0x52)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x52)));
    assert_eq!(count_call_starts(&mut stats_rx), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_ended_stream_header_ignored() {
    let (mut m, _audio_rx, mut stats_rx) = make_machine_with_stats();
    m.on_dmrd(&header_dmrd(0x61)).await;
    m.on_dmrd(&terminator_dmrd(0x61)).await;
    m.on_dmrd(&header_dmrd(0x61)).await;
    assert!(matches!(m.state, PttState::RxHang(_)));
    assert_eq!(count_call_starts(&mut stats_rx), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_late_voice_after_terminator_ignored() {
    // Voice reordered behind its terminator must not re-key FM,
    // in RxHang or after it expires.
    let (mut m, mut audio_rx, mut stats_rx) = make_machine_with_stats();
    m.on_dmrd(&header_dmrd(0x61)).await;
    m.on_dmrd(&terminator_dmrd(0x61)).await;
    let _ = std::iter::from_fn(|| audio_rx.try_recv().ok()).count();
    m.on_dmrd(&voice_dmrd(0x61)).await;
    assert!(matches!(m.state, PttState::RxHang(_)));
    m.on_timeout().await;
    m.on_dmrd(&voice_dmrd(0x61)).await;
    assert!(matches!(m.state, PttState::Idle));
    assert!(audio_rx.try_recv().is_err());
    assert_eq!(count_call_starts(&mut stats_rx), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rx_new_stream_after_terminator_starts_call() {
    let (mut m, _audio_rx, mut stats_rx) = make_machine_with_stats();
    m.on_dmrd(&header_dmrd(0x61)).await;
    m.on_dmrd(&terminator_dmrd(0x61)).await;
    m.on_dmrd(&voice_dmrd(0x62)).await;
    assert!(matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0x62)));
    assert_eq!(count_call_starts(&mut stats_rx), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unkey_usrp_during_rx_does_not_drop_state() {
    // A stray USRP unkey arriving while we're decoding DMR
    // (Rx) must NOT clobber the call to Idle.  Earlier code
    // unconditionally take_state'd in the unkey branch and
    // silently lost the Rx context (and the hang timer that
    // would have followed terminator).
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xBEEF)).await;
    assert!(matches!(m.state, PttState::Rx(_)));
    m.on_audio(&unkey_audio()).await;
    assert!(
        matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0xBEEF)),
        "unkey USRP must not affect non-Tx state, got {:?}",
        std::mem::discriminant(&m.state)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unkey_usrp_during_rxhang_does_not_drop_state() {
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.state = PttState::RxHang(Instant::now() + Duration::from_secs(10));
    m.on_audio(&unkey_audio()).await;
    assert!(matches!(m.state, PttState::RxHang(_)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn terminator_for_other_stream_keeps_rx() {
    // Terminator with a stream_id different from the current Rx
    // is ignored (no transition to RxHang).
    let (mut m, _audio_rx, _dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_dmrd(&header_dmrd(0xAAA1)).await;
    m.on_dmrd(&terminator_dmrd(0xAAA2)).await;
    assert!(
        matches!(m.state, PttState::Rx(ref rx) if rx.stream_id == StreamId::from(0xAAA1)),
        "terminator for other stream should not end Rx on current stream"
    );
}

// --- Integration tests: spawn the real voice_task and drive it
// --- through actual mpsc channels, so the select-loop dispatch,
// --- codec thread, cancel plumbing, and channel-close shutdown
// --- all exercise alongside the per-handler unit tests above.

struct Rig {
    dmrd_in: mpsc::Sender<Dmrd>,
    audio_in: mpsc::Sender<AudioFrame>,
    control_in: mpsc::Sender<ControlEvent>,
    audio_out: mpsc::Receiver<AudioFrame>,
    dmrd_out: DmrdOutReceiver,
    cancel: CancellationToken,
    handle: tokio::task::JoinHandle<Result<(), VocoderFailed>>,
}

impl Rig {
    fn start() -> Self {
        Self::start_with(Codec::joint(StubVocoder), test_voice_config())
    }

    fn start_with(codec: Codec, cfg: VoiceConfig) -> Self {
        let (dmrd_in, dmrd_rx) = mpsc::channel(16);
        let (audio_in, audio_rx) = mpsc::channel(16);
        let (control_in, control_rx) = mpsc::channel(16);
        let (audio_tx, audio_out) = mpsc::channel(16);
        let (dmrd_out_tx, dmrd_out) = outbound::channel(16);
        let (metadata_tx, _metadata_out) = mpsc::channel(16);
        let cancel = CancellationToken::new();
        let io = VoiceIo {
            dmrd_in: dmrd_rx,
            audio_in: audio_rx,
            control_in: control_rx,
            outputs: VoiceOutputs {
                audio: audio_tx,
                dmrd: dmrd_out_tx,
                metadata: metadata_tx,
                stats: None,
            },
        };
        let handle = tokio::spawn(voice_task(
            io,
            None,
            codec,
            cfg,
            PttDiagnostics::default(),
            cancel.clone(),
        ));
        Self {
            dmrd_in,
            audio_in,
            control_in,
            audio_out,
            dmrd_out,
            cancel,
            handle,
        }
    }

    async fn shutdown(self) {
        self.cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(1), self.handle).await;
    }

    /// Drain emitted frames until the producer goes idle.  Uses
    /// a per-item `timeout` rather than a fixed `sleep`, so a
    /// slow CI box doesn't truncate the drain and a fast one
    /// doesn't over-wait.
    async fn drain_audio(&mut self) -> Vec<AudioFrame> {
        drain_with_idle_timeout(&mut self.audio_out).await
    }

    /// Like `drain_audio`, but the idle bound also covers a paced TX
    /// tail's `BURST_INTERVAL` spacing.
    async fn drain_dmrd_out(&mut self) -> Vec<Outbound> {
        let mut out = Vec::new();
        while let Ok(Some(item)) =
            tokio::time::timeout(BURST_INTERVAL + DRAIN_IDLE, self.dmrd_out.recv()).await
        {
            out.push(item);
        }
        out
    }
}

/// Producer silence that marks the end of a drain.  Big enough to
/// absorb scheduler jitter on CI, small enough that tests stay under
/// a second even when they drain multiple bursts.
const DRAIN_IDLE: Duration = Duration::from_millis(50);

async fn drain_with_idle_timeout<T>(rx: &mut mpsc::Receiver<T>) -> Vec<T> {
    let mut out = Vec::new();
    while let Ok(Some(item)) = tokio::time::timeout(DRAIN_IDLE, rx.recv()).await {
        out.push(item);
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integration_full_rx_call() {
    let mut rig = Rig::start();

    // Header -> voice burst -> terminator.
    rig.dmrd_in.send(header_dmrd(0x1234)).await.unwrap();
    rig.dmrd_in.send(voice_dmrd(0x1234)).await.unwrap();
    rig.dmrd_in.send(terminator_dmrd(0x1234)).await.unwrap();

    let frames = rig.drain_audio().await;
    // 3 voice frames from the voice burst + 1 unkey from terminator.
    assert_eq!(frames.len(), 4, "got {} frames", frames.len());
    assert!(
        frames[..3]
            .iter()
            .all(|f| is_voice(f) && samples_of(f).is_some()),
        "expected 3 voice frames"
    );
    assert!(!is_voice(&frames[3]), "expected final unkey");

    // No DMRD emitted in RX-only direction.
    assert!(rig.drain_dmrd_out().await.is_empty());
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integration_full_tx_call() {
    let mut rig = Rig::start();

    // Keyup + 3 voice frames + unkey.  After 3 PCM frames the
    // PttMachine flushes a DMRD voice burst; unkey adds the
    // terminator.
    rig.audio_in.send(voice_audio()).await.unwrap();
    rig.audio_in.send(voice_audio()).await.unwrap();
    rig.audio_in.send(voice_audio()).await.unwrap();
    rig.audio_in.send(unkey_audio()).await.unwrap();

    let out = rig.drain_dmrd_out().await;
    assert_tx_stream_order(&out);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integration_shutdown_in_rx_emits_unkey() {
    let mut rig = Rig::start();

    rig.dmrd_in.send(header_dmrd(0x4242)).await.unwrap();
    rig.dmrd_in.send(voice_dmrd(0x4242)).await.unwrap();
    // Drain the voice frames before shutdown so we can see the
    // cancel-path unkey in isolation.
    let _ = rig.drain_audio().await;

    rig.cancel.cancel();
    // Collect whatever the shutdown path emits.
    let mut tail = Vec::new();
    while let Ok(Some(f)) =
        tokio::time::timeout(Duration::from_millis(100), rig.audio_out.recv()).await
    {
        tail.push(f);
    }
    // on_shutdown emits a single unkey when state is Rx.
    assert_eq!(tail.len(), 1);
    assert!(!is_voice(&tail[0]));
    let _ = tokio::time::timeout(Duration::from_secs(1), rig.handle).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integration_shutdown_in_tx_emits_terminator() {
    let mut rig = Rig::start();

    // Get into Tx with a keyup + voice frame.
    rig.audio_in.send(voice_audio()).await.unwrap();
    let _ = rig.drain_dmrd_out().await; // consume header

    rig.cancel.cancel();
    let mut tail = Vec::new();
    while let Ok(Some(out)) =
        tokio::time::timeout(Duration::from_millis(200), rig.dmrd_out.recv()).await
    {
        tail.push(out);
    }
    // on_shutdown flushes any partial burst then sends a terminator.
    let parsed: Vec<_> = tail
        .iter()
        .map(|out| Dmrd::parse(out.packet()).unwrap())
        .collect();
    assert!(
        parsed
            .iter()
            .any(|p| p.burst == Burst::Data(DataType::TerminatorWithLc)),
        "shutdown should emit terminator; got {parsed:?}"
    );
    let _ = tokio::time::timeout(Duration::from_secs(1), rig.handle).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tx_network_reset_drops_active_call() {
    let (mut m, _audio_rx, mut dmrd_out_rx, _metadata_rx) = make_machine();
    m.on_audio(&voice_audio()).await;
    let hdr = next_tx_headers(&mut m, &mut dmrd_out_rx).await;

    m.on_audio(&voice_audio()).await;
    m.on_control(ControlEvent::NetworkReset).await;
    assert!(matches!(m.state, PttState::Idle));

    m.on_audio(&voice_audio()).await;
    let restarted = next_tx_headers(&mut m, &mut dmrd_out_rx).await;
    assert_ne!(restarted.stream_id, hdr.stream_id);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integration_network_reset_restarts_tx_with_fresh_header() {
    let mut rig = Rig::start();

    rig.audio_in.send(voice_audio()).await.unwrap();
    let first = rig.drain_dmrd_out().await;
    let first_hdr = Dmrd::parse(first.first().unwrap().packet()).unwrap();
    assert_eq!(first_hdr.burst, Burst::Data(DataType::VoiceLcHeader));

    rig.audio_in.send(voice_audio()).await.unwrap();
    rig.control_in
        .send(ControlEvent::NetworkReset)
        .await
        .unwrap();
    rig.audio_in.send(voice_audio()).await.unwrap();

    let resumed = rig.drain_dmrd_out().await;
    let parsed: Vec<_> = resumed
        .iter()
        .map(|out| Dmrd::parse(out.packet()).unwrap())
        .collect();
    let hdr = parsed
        .iter()
        .find(|p| p.burst == Burst::Data(DataType::VoiceLcHeader))
        .expect("expected fresh header after network reset");
    assert_ne!(hdr.stream_id, first_hdr.stream_id);

    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vocoder_panic_cancels_voice_task() {
    let cancel = CancellationToken::new();
    let (audio_tx, _audio_rx) = mpsc::channel(16);
    let (dmrd_out, _dmrd_out_rx) = outbound::channel(16);
    let (metadata_tx, _metadata_rx) = mpsc::channel(16);
    let mut m = PttMachine::new(
        test_voice_config(),
        PttDiagnostics::default(),
        with_encoder(PanickingEncoder),
        VoiceOutputs {
            audio: audio_tx,
            dmrd: dmrd_out,
            metadata: metadata_tx,
            stats: None,
        },
        None,
        cancel.clone(),
    );
    for _ in 0..FRAMES_PER_BURST {
        m.on_audio(&voice_audio()).await;
    }
    assert!(
        cancel.is_cancelled(),
        "vocoder panic must cancel the task for orderly shutdown"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vocoder_panic_makes_voice_task_fail() {
    let rig = Rig::start_with(with_encoder(PanickingEncoder), test_voice_config());
    for _ in 0..FRAMES_PER_BURST {
        rig.audio_in.send(voice_audio()).await.unwrap();
    }
    let result = tokio::time::timeout(Duration::from_secs(1), rig.handle)
        .await
        .expect("voice_task exits")
        .unwrap();
    assert!(result.is_err(), "codec panic must surface as an error exit");
}

/// Per-call stall of `SlowDecoder` / `StuckFlushDecoder`.
const CODEC_STALL: Duration = Duration::from_millis(100);

/// Decoder that blocks its thread on every call, like a ThumbDV
/// waiting out a serial timeout.
struct SlowDecoder;

impl Decoder for SlowDecoder {
    fn decode(&mut self, _ambe: Option<&AmbeFrame>) -> Result<PcmFrame, ambe::VocoderError> {
        std::thread::sleep(CODEC_STALL);
        Ok([1000i16; VOICE_SAMPLES])
    }
    fn set_gain(&mut self, _out_db: dsp::dB) -> Result<(), ambe::VocoderError> {
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn blocking_decode_does_not_stall_runtime() {
    // One runtime thread: if a decode blocked it, this task could not
    // tick until the whole burst was decoded.
    const TICK: Duration = Duration::from_millis(5);
    let mut rig = Rig::start_with(
        Codec::split(Box::new(StubVocoder), Box::new(SlowDecoder)),
        test_voice_config(),
    );
    rig.dmrd_in.send(header_dmrd(0x51)).await.unwrap();
    rig.dmrd_in.send(voice_dmrd(0x51)).await.unwrap();
    let mut ticks = 0u32;
    let mut frames = 0;
    while frames < FRAMES_PER_BURST {
        tokio::time::sleep(TICK).await;
        ticks += 1;
        while rig.audio_out.try_recv().is_ok() {
            frames += 1;
        }
    }
    // Burst takes FRAMES_PER_BURST * CODEC_STALL = 300 ms = ~60 ticks.
    assert!(ticks >= 20, "runtime stalled during decode: {ticks} ticks");
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integration_cancel_flushes_rx_tail_before_unkey() {
    let mut rig = Rig::start_with(
        Codec::split(Box::new(StubVocoder), Box::new(TailDecoder)),
        test_voice_config(),
    );
    rig.dmrd_in.send(header_dmrd(0x61)).await.unwrap();
    rig.dmrd_in.send(voice_dmrd(0x61)).await.unwrap();
    // Let the burst decode so cancel lands in Rx, not mid-handler.
    let mut frames = Vec::new();
    while frames.len() < FRAMES_PER_BURST {
        frames.push(rig.audio_out.recv().await.unwrap());
    }
    rig.cancel.cancel();
    tokio::time::timeout(Duration::from_secs(1), rig.handle)
        .await
        .expect("voice_task exits")
        .unwrap()
        .expect("clean exit");
    assert_tail_precedes_unkey(&mut rig.audio_out, 0x61);
}

/// Decoder whose `flush` blocks past any shutdown budget.
struct StuckFlushDecoder;

impl Decoder for StuckFlushDecoder {
    fn decode(&mut self, _ambe: Option<&AmbeFrame>) -> Result<PcmFrame, ambe::VocoderError> {
        Ok([1000i16; VOICE_SAMPLES])
    }
    fn flush(&mut self) -> Result<Vec<PcmFrame>, ambe::VocoderError> {
        std::thread::sleep(CODEC_STALL * 20);
        Ok(vec![[TAIL_SAMPLE; VOICE_SAMPLES]; TAIL_FRAMES])
    }
    fn set_gain(&mut self, _out_db: dsp::dB) -> Result<(), ambe::VocoderError> {
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_flush_bounded_by_shutdown_drain() {
    let cfg = VoiceConfig {
        shutdown_drain: CODEC_STALL,
        ..test_voice_config()
    };
    let mut rig = Rig::start_with(
        Codec::split(Box::new(StubVocoder), Box::new(StuckFlushDecoder)),
        cfg,
    );
    rig.dmrd_in.send(header_dmrd(0x71)).await.unwrap();
    rig.dmrd_in.send(voice_dmrd(0x71)).await.unwrap();
    let _ = rig.drain_audio().await;
    let t0 = Instant::now();
    rig.cancel.cancel();
    tokio::time::timeout(CODEC_STALL * 10, rig.handle)
        .await
        .expect("stuck flush must not outlast shutdown_drain")
        .unwrap()
        .expect("clean exit");
    assert!(t0.elapsed() >= CODEC_STALL, "budget not honored");
    // Tail abandoned, unkey still sent.
    let tail = drain_with_idle_timeout(&mut rig.audio_out).await;
    assert_eq!(tail.len(), 1, "got {tail:?}");
    assert!(!is_voice(&tail[0]));
}
