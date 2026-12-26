//! Parse Homebrew-wire DMRD packets (53 bytes).
//!
//! Layout per DESIGN.md "Voice Frame -- DMRD":
//! ```text
//!   0..4    b"DMRD"
//!   4       seq
//!   5..8    src_id (24-bit BE)
//!   8..11   dst_id (24-bit BE)
//!   11..15  repeater_id (32-bit BE)
//!   15      flags (slot | call_type | frame_type | dtype_vseq),
//!           see `Burst` for the low 6 bits
//!   16..20  stream_id (32-bit BE)
//!   20..53  dmr_data (ETSI Layer 2 burst, parsed separately)
//! ```
//!
//! The `dmr_data` payload is a Layer 2 burst; disassembly into AMBE
//! codewords and embedded signaling happens in sibling modules.

use dmr_types::CallType;
use dmr_types::Destination;
use dmr_types::DmrId;
use dmr_types::InvalidValue;
use dmr_types::Slot;
use dmr_types::StreamId;
use dmr_types::SubscriberId;

const MAGIC: &[u8; 4] = b"DMRD";
const HEADER_SIZE: usize = 20;
pub const DMR_DATA_SIZE: usize = 33;
pub const PACKET_SIZE: usize = HEADER_SIZE + DMR_DATA_SIZE;

// Flag byte bit layout.
const FLAG_SLOT: u8 = 0x80;
const FLAG_CALL_TYPE: u8 = 0x40;
const FLAG_FRAME_TYPE_MASK: u8 = 0x30;
const FLAG_FRAME_TYPE_SHIFT: u32 = 4;
const FLAG_DTYPE_VSEQ_MASK: u8 = 0x0F;

// frame_type values (flag bits 5:4); 0b11 is reserved.
const FRAME_TYPE_VOICE: u8 = 0;
const FRAME_TYPE_VOICE_SYNC: u8 = 1;
const FRAME_TYPE_DATA_SYNC: u8 = 2;

/// Position of a voice burst in its superframe: A (carries the voice
/// sync pattern) through F.  Wire `dtype_vseq` 0..=5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoiceSeq {
    A,
    B,
    C,
    D,
    E,
    F,
}

impl VoiceSeq {
    /// Zero-based position, A = 0 .. F = 5 (the wire value).
    pub fn index(self) -> u8 {
        match self {
            VoiceSeq::A => 0,
            VoiceSeq::B => 1,
            VoiceSeq::C => 2,
            VoiceSeq::D => 3,
            VoiceSeq::E => 4,
            VoiceSeq::F => 5,
        }
    }

    fn from_index(i: u8) -> Option<Self> {
        Some(match i {
            0 => VoiceSeq::A,
            1 => VoiceSeq::B,
            2 => VoiceSeq::C,
            3 => VoiceSeq::D,
            4 => VoiceSeq::E,
            5 => VoiceSeq::F,
            _ => return None,
        })
    }

    /// The following burst; F wraps to A (next superframe).
    pub fn next(self) -> Self {
        match self {
            VoiceSeq::A => VoiceSeq::B,
            VoiceSeq::B => VoiceSeq::C,
            VoiceSeq::C => VoiceSeq::D,
            VoiceSeq::D => VoiceSeq::E,
            VoiceSeq::E => VoiceSeq::F,
            VoiceSeq::F => VoiceSeq::A,
        }
    }
}

/// Data type of a data sync burst (ETSI TS 102 361-1 table 6.13; the
/// same 4-bit code as the burst's slot type field).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    PiHeader,
    VoiceLcHeader,
    TerminatorWithLc,
    Csbk,
    MbcHeader,
    MbcContinuation,
    DataHeader,
    RateHalfData,
    RateThreeQuarterData,
    Idle,
    RateOneData,
    UnifiedSingleBlockData,
    /// Reserved codes 12..=15, kept for pass-through.
    Reserved(ReservedDataType),
}

/// A reserved data type code (12..=15).  Only `DataType::from_nibble`
/// constructs one, so it never aliases a named variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReservedDataType(u8);

impl ReservedDataType {
    pub fn value(self) -> u8 {
        self.0
    }
}

impl DataType {
    /// Decode a 4-bit code; bits above the low nibble are ignored.
    pub(crate) fn from_nibble(n: u8) -> Self {
        match n & FLAG_DTYPE_VSEQ_MASK {
            0 => DataType::PiHeader,
            1 => DataType::VoiceLcHeader,
            2 => DataType::TerminatorWithLc,
            3 => DataType::Csbk,
            4 => DataType::MbcHeader,
            5 => DataType::MbcContinuation,
            6 => DataType::DataHeader,
            7 => DataType::RateHalfData,
            8 => DataType::RateThreeQuarterData,
            9 => DataType::Idle,
            10 => DataType::RateOneData,
            11 => DataType::UnifiedSingleBlockData,
            r => DataType::Reserved(ReservedDataType(r)),
        }
    }

    /// The 4-bit wire code.
    pub(crate) fn nibble(self) -> u8 {
        match self {
            DataType::PiHeader => 0,
            DataType::VoiceLcHeader => 1,
            DataType::TerminatorWithLc => 2,
            DataType::Csbk => 3,
            DataType::MbcHeader => 4,
            DataType::MbcContinuation => 5,
            DataType::DataHeader => 6,
            DataType::RateHalfData => 7,
            DataType::RateThreeQuarterData => 8,
            DataType::Idle => 9,
            DataType::RateOneData => 10,
            DataType::UnifiedSingleBlockData => 11,
            DataType::Reserved(r) => r.0,
        }
    }
}

/// What the burst in `dmr_data` is: the flag byte's frame_type (bits
/// 5:4) and dtype_vseq (bits 3:0) together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Burst {
    /// Voice burst carrying EMB (frame_type 0); dtype_vseq is the
    /// voice sequence.
    Voice(VoiceSeq),
    /// Voice burst carrying the voice sync pattern, i.e. burst A
    /// (frame_type 1).  Serialized with dtype_vseq 0; parse ignores
    /// the field.
    VoiceSync,
    /// Data sync burst (frame_type 2); dtype_vseq is the data type.
    Data(DataType),
}

impl Burst {
    /// Low 6 bits of the flag byte.
    fn flag_bits(self) -> u8 {
        let (frame_type, dtype_vseq) = match self {
            Burst::Voice(seq) => (FRAME_TYPE_VOICE, seq.index()),
            Burst::VoiceSync => (FRAME_TYPE_VOICE_SYNC, 0),
            Burst::Data(dt) => (FRAME_TYPE_DATA_SYNC, dt.nibble()),
        };
        (frame_type << FLAG_FRAME_TYPE_SHIFT) | dtype_vseq
    }

    fn from_flags(flags: u8) -> Result<Self, DmrdError> {
        let dtype_vseq = flags & FLAG_DTYPE_VSEQ_MASK;
        match (flags & FLAG_FRAME_TYPE_MASK) >> FLAG_FRAME_TYPE_SHIFT {
            FRAME_TYPE_VOICE => VoiceSeq::from_index(dtype_vseq)
                .map(Burst::Voice)
                .ok_or(DmrdError::InvalidVoiceSeq(dtype_vseq)),
            FRAME_TYPE_VOICE_SYNC => Ok(Burst::VoiceSync),
            FRAME_TYPE_DATA_SYNC => Ok(Burst::Data(DataType::from_nibble(dtype_vseq))),
            _ => Err(DmrdError::ReservedFrameType),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DmrdError {
    #[error("packet too short: {0} bytes (want {PACKET_SIZE})")]
    TooShort(usize),
    #[error("bad magic: {0:?}")]
    BadMagic([u8; 4]),
    #[error("reserved frame_type bits (0b11)")]
    ReservedFrameType,
    #[error("voice sequence {0} out of range (want 0-5)")]
    InvalidVoiceSeq(u8),
    #[error("invalid src_id: {0}")]
    InvalidSrcId(#[source] InvalidValue),
    #[error("invalid dst_id: {0}")]
    InvalidDstId(#[source] InvalidValue),
    #[error("invalid repeater_id: {0}")]
    InvalidRepeaterId(#[source] InvalidValue),
}

/// Parsed DMRD packet.
///
/// `src_id`, `destination` (wire `dst_id` + call-type flag) and
/// `repeater_id` are validated at parse time to range + non-zero (see
/// `dmr_types`), so `serialize` cannot fail.  `stream_id` is opaque
/// per-call random.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dmrd {
    pub seq: u8,
    pub src_id: SubscriberId,
    pub destination: Destination,
    pub repeater_id: DmrId,
    pub slot: Slot,
    pub burst: Burst,
    pub stream_id: StreamId,
    pub dmr_data: [u8; DMR_DATA_SIZE],
}

impl Dmrd {
    /// Serialize to a 53-byte DMRD packet.
    pub fn serialize(&self) -> [u8; PACKET_SIZE] {
        let mut buf = [0u8; PACKET_SIZE];
        buf[0..4].copy_from_slice(MAGIC);
        buf[4] = self.seq;
        buf[5..8].copy_from_slice(&self.src_id.to_be_bytes_3());
        buf[8..11].copy_from_slice(&self.destination.to_be_bytes_3());
        buf[11..15].copy_from_slice(&self.repeater_id.to_be_bytes());

        let mut flags: u8 = 0;
        if matches!(self.slot, Slot::Two) {
            flags |= FLAG_SLOT;
        }
        if self.destination.call_type() == CallType::Unit {
            flags |= FLAG_CALL_TYPE;
        }
        flags |= self.burst.flag_bits();
        buf[15] = flags;

        buf[16..20].copy_from_slice(&self.stream_id.as_u32().to_be_bytes());
        buf[HEADER_SIZE..].copy_from_slice(&self.dmr_data);
        buf
    }

    pub fn parse(buf: &[u8]) -> Result<Self, DmrdError> {
        if buf.len() < PACKET_SIZE {
            return Err(DmrdError::TooShort(buf.len()));
        }
        if &buf[0..4] != MAGIC {
            let mut m = [0u8; 4];
            m.copy_from_slice(&buf[0..4]);
            return Err(DmrdError::BadMagic(m));
        }

        // All fixed-offset indexing below is bounded by PACKET_SIZE,
        // checked at the top of the function; the try_into().expect()
        // calls cannot fail.
        let seq = buf[4];
        let src_id = SubscriberId::try_from(u32::from_be_bytes([0, buf[5], buf[6], buf[7]]))
            .map_err(DmrdError::InvalidSrcId)?;
        let repeater_id = DmrId::try_from(u32::from_be_bytes(
            buf[11..15]
                .try_into()
                .expect("buf len >= PACKET_SIZE checked above"),
        ))
        .map_err(DmrdError::InvalidRepeaterId)?;
        let flags = buf[15];
        let stream_id = StreamId::from(u32::from_be_bytes(
            buf[16..20]
                .try_into()
                .expect("buf len >= PACKET_SIZE checked above"),
        ));

        let slot = if flags & FLAG_SLOT != 0 {
            Slot::Two
        } else {
            Slot::One
        };
        let call_type = if flags & FLAG_CALL_TYPE != 0 {
            CallType::Unit
        } else {
            CallType::Group
        };
        let destination =
            Destination::new(call_type, u32::from_be_bytes([0, buf[8], buf[9], buf[10]]))
                .map_err(DmrdError::InvalidDstId)?;
        let burst = Burst::from_flags(flags)?;

        let mut dmr_data = [0u8; DMR_DATA_SIZE];
        dmr_data.copy_from_slice(&buf[HEADER_SIZE..HEADER_SIZE + DMR_DATA_SIZE]);

        Ok(Dmrd {
            seq,
            src_id,
            destination,
            repeater_id,
            slot,
            burst,
            stream_id,
            dmr_data,
        })
    }
}

#[cfg(test)]
mod tests {
    use dmr_types::Talkgroup;
    use proptest::prelude::Just;
    use proptest::prelude::Strategy;
    use proptest::prop_oneof;

    use super::*;

    /// Largest 24-bit on-air ID.
    const MAX_ID_24: u32 = 0x00FF_FFFF;
    /// Highest data type nibble.
    const MAX_DATA_TYPE: u8 = 0x0F;

    fn sample_packet(flags: u8) -> Vec<u8> {
        let mut buf = Vec::with_capacity(PACKET_SIZE);
        buf.extend_from_slice(MAGIC);
        buf.push(0x2A); // seq
        buf.extend_from_slice(&[0x01, 0x23, 0x45]); // src_id = 0x012345
        buf.extend_from_slice(&[0x00, 0x00, 0x09]); // dst_id = TG 9
        buf.extend_from_slice(&[0x00, 0x12, 0xD6, 0x87]); // repeater_id
        buf.push(flags);
        buf.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]); // stream_id
        buf.extend_from_slice(&[0xAA; DMR_DATA_SIZE]);
        buf
    }

    #[test]
    fn parse_voice_ts1_group() {
        // flags: slot=0 (TS1), call=0 (group), frame_type=0 (voice), vseq=3 (D)
        let buf = sample_packet(0b0000_0011);
        let d = Dmrd::parse(&buf).unwrap();
        assert_eq!(d.seq, 0x2A);
        assert_eq!(d.src_id.as_u32(), 0x0001_2345);
        assert_eq!(
            d.destination,
            Destination::Group(Talkgroup::try_from(9).unwrap())
        );
        assert_eq!(d.repeater_id.as_u32(), 1234567);
        assert_eq!(d.slot, Slot::One);
        assert_eq!(d.burst, Burst::Voice(VoiceSeq::D));
        assert_eq!(d.stream_id, StreamId::from(0xDEAD_BEEF));
        assert_eq!(d.dmr_data, [0xAA; DMR_DATA_SIZE]);
    }

    #[test]
    fn parse_data_sync_ts2_unit() {
        // flags: slot=1 (TS2), call=1 (unit), frame_type=2 (data_sync), dtype=1
        let buf = sample_packet(0b1110_0001);
        let d = Dmrd::parse(&buf).unwrap();
        assert_eq!(d.slot, Slot::Two);
        assert_eq!(d.destination.call_type(), CallType::Unit);
        assert_eq!(d.burst, Burst::Data(DataType::VoiceLcHeader));
    }

    #[test]
    fn parse_voice_sync() {
        // frame_type=1 (voice_sync)
        let buf = sample_packet(0b0001_0000);
        let d = Dmrd::parse(&buf).unwrap();
        assert_eq!(d.burst, Burst::VoiceSync);
    }

    #[test]
    fn parse_voice_sync_ignores_dtype_vseq() {
        let d = Dmrd::parse(&sample_packet(0b0001_0101)).unwrap();
        assert_eq!(d.burst, Burst::VoiceSync);
    }

    #[test]
    fn parse_rejects_voice_seq_past_f() {
        assert!(matches!(
            Dmrd::parse(&sample_packet(0b0000_0110)),
            Err(DmrdError::InvalidVoiceSeq(6))
        ));
    }

    #[test]
    fn data_type_nibble_round_trips() {
        for n in 0..=MAX_DATA_TYPE {
            assert_eq!(DataType::from_nibble(n).nibble(), n);
        }
        assert_eq!(DataType::from_nibble(2), DataType::TerminatorWithLc);
        assert!(matches!(
            DataType::from_nibble(12),
            DataType::Reserved(r) if r.value() == 12
        ));
    }

    #[test]
    fn voice_seq_next_cycles_a_to_f() {
        let mut seq = VoiceSeq::A;
        for i in 0..6 {
            assert_eq!(seq.index(), i);
            assert_eq!(VoiceSeq::from_index(i), Some(seq));
            seq = seq.next();
        }
        assert_eq!(seq, VoiceSeq::A);
    }

    #[test]
    fn parse_reserved_frame_type() {
        let buf = sample_packet(0b0011_0000);
        assert!(matches!(
            Dmrd::parse(&buf),
            Err(DmrdError::ReservedFrameType)
        ));
    }

    #[test]
    fn parse_bad_magic() {
        let mut buf = sample_packet(0);
        buf[0..4].copy_from_slice(b"NOPE");
        assert!(matches!(Dmrd::parse(&buf), Err(DmrdError::BadMagic(_))));
    }

    #[test]
    fn parse_too_short() {
        let buf = [0u8; 10];
        assert!(matches!(Dmrd::parse(&buf), Err(DmrdError::TooShort(10))));
    }

    #[test]
    fn parse_tolerates_oversized_buffer() {
        // Homebrew DMRD is fixed-size 53 bytes.  If a peer ever
        // appends trailing data, parse reads the first PACKET_SIZE
        // bytes (treating the rest as garbage to be dropped) rather
        // than rejecting.  Document the behavior with a test.
        let mut buf = sample_packet(0);
        buf.extend_from_slice(&[0xFF; 16]); // trailing junk
        let d = Dmrd::parse(&buf).expect("oversized buffer should parse");
        assert_eq!(d.seq, 0x2A);
    }

    #[test]
    fn serialize_round_trip() {
        let orig = Dmrd {
            seq: 0x2A,
            src_id: SubscriberId::try_from(0x0001_2345).unwrap(),
            destination: Destination::Unit(SubscriberId::try_from(9).unwrap()),
            repeater_id: DmrId::try_from(1234567).unwrap(),
            slot: Slot::Two,
            burst: Burst::Data(DataType::MbcContinuation),
            stream_id: StreamId::from(0xDEAD_BEEF),
            dmr_data: [0xBB; DMR_DATA_SIZE],
        };
        let buf = orig.serialize();
        assert_eq!(buf.len(), PACKET_SIZE);
        assert_eq!(&buf[0..4], MAGIC);

        assert_eq!(buf[15], 0b1110_0101);
        assert_eq!(Dmrd::parse(&buf).unwrap(), orig);
    }

    #[test]
    fn serialize_matches_sample_packet() {
        // Verify serialize produces the same bytes as our hand-built sample.
        let buf = sample_packet(0b0000_0011);
        let d = Dmrd::parse(&buf).unwrap();
        let serialized = d.serialize();
        assert_eq!(&serialized[..], &buf[..]);
    }

    #[test]
    fn parse_rejects_zero_dst_id() {
        let mut buf = sample_packet(0);
        buf[8..11].copy_from_slice(&[0, 0, 0]);
        assert!(matches!(Dmrd::parse(&buf), Err(DmrdError::InvalidDstId(_))));
    }

    #[test]
    fn parse_rejects_zero_src_id() {
        let mut buf = sample_packet(0);
        buf[5..8].copy_from_slice(&[0, 0, 0]);
        assert!(matches!(Dmrd::parse(&buf), Err(DmrdError::InvalidSrcId(_))));
    }

    #[test]
    fn parse_rejects_zero_repeater_id() {
        let mut buf = sample_packet(0);
        buf[11..15].copy_from_slice(&[0; 4]);
        assert!(matches!(
            Dmrd::parse(&buf),
            Err(DmrdError::InvalidRepeaterId(_))
        ));
    }

    fn destination() -> impl Strategy<Value = Destination> {
        prop_oneof![
            (1..=MAX_ID_24).prop_map(|id| Destination::Group(Talkgroup::try_from(id).unwrap())),
            (1..=MAX_ID_24).prop_map(|id| Destination::Unit(SubscriberId::try_from(id).unwrap())),
        ]
    }

    fn burst() -> impl Strategy<Value = Burst> {
        prop_oneof![
            (0u8..=5).prop_map(|i| Burst::Voice(VoiceSeq::from_index(i).unwrap())),
            Just(Burst::VoiceSync),
            (0..=MAX_DATA_TYPE).prop_map(|n| Burst::Data(DataType::from_nibble(n))),
        ]
    }

    fn dmrd() -> impl Strategy<Value = Dmrd> {
        (
            proptest::prelude::any::<u8>(),
            1..=MAX_ID_24,
            destination(),
            1..=u32::MAX,
            proptest::prelude::any::<bool>(),
            burst(),
            proptest::prelude::any::<u32>(),
            proptest::collection::vec(proptest::prelude::any::<u8>(), DMR_DATA_SIZE),
        )
            .prop_map(
                |(seq, src, destination, repeater, ts2, burst, stream, data)| Dmrd {
                    seq,
                    src_id: SubscriberId::try_from(src).unwrap(),
                    destination,
                    repeater_id: DmrId::try_from(repeater).unwrap(),
                    slot: if ts2 { Slot::Two } else { Slot::One },
                    burst,
                    stream_id: StreamId::from(stream),
                    dmr_data: data.try_into().unwrap(),
                },
            )
    }

    proptest::proptest! {
        /// Every representable `Dmrd` survives serialize -> parse.
        #[test]
        fn dmrd_round_trips(d in dmrd()) {
            proptest::prop_assert_eq!(Dmrd::parse(&d.serialize()).unwrap(), d);
        }

        /// Bytes that parse re-serialize unchanged, except the
        /// dtype_vseq of a voice sync burst, which parse drops.
        #[test]
        fn parsed_bytes_reserialize(
            bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), PACKET_SIZE)
        ) {
            let mut bytes = bytes;
            bytes[0..4].copy_from_slice(MAGIC);
            if let Ok(d) = Dmrd::parse(&bytes) {
                if d.burst == Burst::VoiceSync {
                    bytes[15] &= !FLAG_DTYPE_VSEQ_MASK;
                }
                proptest::prop_assert_eq!(&d.serialize()[..], &bytes[..]);
            }
        }
    }
}
