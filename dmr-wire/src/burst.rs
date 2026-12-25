//! DMR burst facade: builds the 33-byte `dmr_data` bursts a voice
//! call needs (voice LC header / terminator, voice bursts A-F with
//! sync or embedded LC) and takes inbound ones apart, so callers need
//! none of the FEC, sync or interleave internals.

use dmr_types::AmbeFrame;
use dmr_types::ColorCode;
use dmr_types::Destination;
use dmr_types::SubscriberId;

use crate::bptc;
use crate::dmrd::DMR_DATA_SIZE;
use crate::dmrd::DataType;
use crate::dmrd::VoiceSeq;
use crate::embedded_lc;
use crate::embedded_lc::FRAGMENT_BYTES;
use crate::frame;
use crate::rs::LC_HEADER_MASK;
use crate::rs::LC_TERMINATOR_MASK;
use crate::sync;
use crate::talker_alias;

/// AMBE frames carried by one voice burst.
pub(crate) const AMBE_PER_BURST: usize = 3;

/// Embedded LC fragments per superframe, carried by bursts B-E.
const FRAGMENTS: usize = 4;

/// A voice call's Full LC burst: the header that opens the call or
/// the terminator that ends it.  Selects the slot type data type and
/// the RS(12,9) parity mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceLcKind {
    Header,
    Terminator,
}

impl VoiceLcKind {
    /// Slot type data type of this burst.
    pub fn data_type(self) -> DataType {
        match self {
            VoiceLcKind::Header => DataType::VoiceLcHeader,
            VoiceLcKind::Terminator => DataType::TerminatorWithLc,
        }
    }

    pub(crate) fn rs_mask(self) -> &'static [u8; 3] {
        match self {
            VoiceLcKind::Header => &LC_HEADER_MASK,
            VoiceLcKind::Terminator => &LC_TERMINATOR_MASK,
        }
    }
}

/// Result of decoding a captured voice LC header / terminator burst
/// for log-only validation.  All fields are diagnostic, not
/// authoritative -- the DMRD header remains the source of truth.
pub struct DecodedVoiceLc {
    /// LC body src_id (bytes 6..8 packed big-endian, 24-bit).
    /// If RS correction succeeded, this is the corrected value.
    pub src_id: u32,
    /// LC body FLCO + dst_id (bytes 0 and 3..5).  `None` when the FLCO
    /// is not group / unit voice or the ID is out of range.
    pub destination: Option<Destination>,
    /// RS(12,9) syndromes BEFORE correction (all-zero means the
    /// original codeword was already valid; non-zero means either
    /// correction was applied or the error was uncorrectable).
    pub rs_syndromes: [u8; 3],
    /// Whether RS single-byte correction succeeded.  true if the
    /// codeword was already valid OR was corrected; false if >= 2
    /// byte errors were detected and the LC body may be wrong.
    pub rs_corrected: bool,
    /// Bits flipped by BPTC Hamming correction (row + column passes).
    /// 0 means the BPTC matrix was already valid; small counts are
    /// expected on noisy paths; high counts hint at miscorrection
    /// since row-pass Hamming(15,11,3) cannot detect multi-bit errors.
    pub bptc_corrected_bits: u8,
}

/// One superframe's embedded LC, pre-encoded: the four 32-bit
/// fragments voice bursts B-E carry, in that order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedLc([[u8; FRAGMENT_BYTES]; FRAGMENTS]);

impl EmbeddedLc {
    /// The call's voice LC (FLCO, destination, source).
    pub fn voice(destination: Destination, src_id: SubscriberId) -> Self {
        Self(embedded_lc::build_fragments(&bptc::build_voice_lc_body(
            destination,
            src_id,
        )))
    }

    /// Talker Alias LCs for `text`: header, then 0-3 blocks.  Empty
    /// if `text` is empty, non-ASCII or longer than 31 chars.
    pub fn talker_alias(text: &str) -> Vec<Self> {
        talker_alias::encode_talker_alias_lcs(text)
            .iter()
            .map(|lc| Self(embedded_lc::build_fragments(lc)))
            .collect()
    }
}

/// Voice LC header or terminator burst for a call from `src_id` to
/// `destination`.
pub fn voice_lc_burst(
    destination: Destination,
    src_id: SubscriberId,
    kind: VoiceLcKind,
    color_code: ColorCode,
) -> [u8; DMR_DATA_SIZE] {
    bptc::build_data_burst(
        &bptc::build_voice_lc(destination, src_id, kind),
        kind.data_type(),
        color_code.value(),
        &sync::BS_DATA_SYNC,
    )
}

/// Decode an inbound voice LC header / terminator burst, for
/// log-only validation.  `None` if the BPTC is uncorrectable.
pub fn decode_voice_lc_burst(
    burst: &[u8; DMR_DATA_SIZE],
    kind: VoiceLcKind,
) -> Option<DecodedVoiceLc> {
    bptc::decode_voice_lc_burst(burst, kind)
}

/// Voice burst `vseq` of a superframe: burst A carries the voice
/// sync, B-E fragments 0-3 of `lc` (LCSS first / continuation /
/// continuation / last, ETSI TS 102 361-1), F a null EMB.
pub fn voice_burst(
    ambe: &[AmbeFrame; AMBE_PER_BURST],
    vseq: VoiceSeq,
    lc: &EmbeddedLc,
    color_code: ColorCode,
) -> [u8; DMR_DATA_SIZE] {
    let cc = color_code.value();
    let center = match vseq {
        VoiceSeq::A => sync::BS_VOICE_SYNC,
        n @ (VoiceSeq::B | VoiceSeq::C | VoiceSeq::D | VoiceSeq::E) => {
            let fragment = usize::from(n.index() - VoiceSeq::B.index());
            sync::build_emb_section(
                cc,
                embedded_lc::lcss_for_fragment(fragment),
                &lc.0[fragment],
            )
        }
        VoiceSeq::F => sync::build_null_emb(cc),
    };
    frame::assemble_burst(ambe, &center)
}

/// The AMBE frames of an inbound voice burst.
pub fn voice_ambe(burst: &[u8; DMR_DATA_SIZE]) -> [AmbeFrame; AMBE_PER_BURST] {
    frame::extract_ambe(burst)
}

#[cfg(test)]
mod tests {
    use dmr_types::Talkgroup;

    use super::*;
    use crate::frame::extract_sync_section;

    fn cc1() -> ColorCode {
        ColorCode::try_from(1).unwrap()
    }

    fn tg91() -> Destination {
        Destination::Group(Talkgroup::try_from(91).unwrap())
    }

    fn src() -> SubscriberId {
        SubscriberId::try_from(3_151_238).unwrap()
    }

    #[test]
    fn voice_lc_header_matches_bm_capture() {
        // Same BM TG 91 capture as `bptc::compare_against_bm_capture`.
        let captured =
            hex::decode("018b0aec1234093072c00500446dff57d75df5de327414f832a00ac008c12f82b3")
                .unwrap();
        let burst = voice_lc_burst(tg91(), src(), VoiceLcKind::Header, cc1());
        assert_eq!(burst[..], captured[..]);
    }

    #[test]
    fn voice_lc_burst_round_trips() {
        for kind in [VoiceLcKind::Header, VoiceLcKind::Terminator] {
            let burst = voice_lc_burst(tg91(), src(), kind, cc1());
            let lc = decode_voice_lc_burst(&burst, kind).expect("BPTC decode");
            assert_eq!(lc.src_id, src().as_u32());
            assert_eq!(lc.destination, Some(tg91()));
            assert_eq!(lc.rs_syndromes, [0, 0, 0]);
        }
    }

    #[test]
    fn voice_burst_center_by_vseq() {
        let ambe = [[0x11; 9], [0x22; 9], [0x33; 9]];
        let lc = EmbeddedLc::voice(tg91(), src());
        let cc = cc1();
        let mut vseq = VoiceSeq::A;
        for _ in 0..6 {
            let burst = voice_burst(&ambe, vseq, &lc, cc);
            assert_eq!(voice_ambe(&burst), ambe);
            let expected = match vseq {
                VoiceSeq::A => sync::BS_VOICE_SYNC,
                VoiceSeq::F => sync::build_null_emb(cc.value()),
                n => {
                    let f = usize::from(n.index() - VoiceSeq::B.index());
                    sync::build_emb_section(cc.value(), embedded_lc::lcss_for_fragment(f), &lc.0[f])
                }
            };
            assert_eq!(extract_sync_section(&burst), expected, "{vseq:?}");
            vseq = vseq.next();
        }
    }

    #[test]
    fn talker_alias_rejects_unencodable_text() {
        assert!(EmbeddedLc::talker_alias("").is_empty());
        assert!(EmbeddedLc::talker_alias("THIRTYTWOCHARTHIRTYTWOCHARTHIRTY2").is_empty());
        assert_eq!(EmbeddedLc::talker_alias("N0CALL").len(), 1);
    }
}
