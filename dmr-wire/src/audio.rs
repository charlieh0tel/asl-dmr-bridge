//! Transport-agnostic audio frame for the seam between the DMR
//! voice task and any FM-side transport (USRP, simulated test rig,
//! future backends).  The DMR voice state machine consumes and emits
//! `AudioFrame`s; transport-specific framing (USRP seq, talkgroup,
//! FrameType, etc.) is the transport's responsibility.

use dmr_types::StreamId;

/// 8 kHz mono PCM frame, 20 ms == 160 samples.  Same shape as
/// `dmr_types::PcmFrame`; the dmr-wire crate owns its own
/// definition so transport users don't need to import the types
/// crate.
pub const VOICE_SAMPLES: usize = 160;

/// Audio events crossing the FM <-> DMR seam.
///
/// `dmr_stream_id` is set only on the DMR -> FM direction and
/// carries the originating DMR stream_id so the FM transport can
/// correlate frames with calls.  Always `None` on the FM -> DMR
/// direction; PttMachine assigns the stream_id when it opens the
/// outgoing DMR call.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "a voice frame per 20 ms is the common case; boxing it would allocate per frame"
)]
pub enum AudioFrame {
    /// One keyed frame of PCM.
    Voice {
        samples: [i16; VOICE_SAMPLES],
        dmr_stream_id: Option<StreamId>,
    },
    /// PTT released.
    Unkey { dmr_stream_id: Option<StreamId> },
}
