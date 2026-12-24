//! AMBE+2 channel coding for DMR voice frames: 49 raw codec bits <->
//! 72 channel-coded bits.
//!
//! The 9-byte channel-coded form is what a DVSI AMBE-3000R chip emits
//! per 20 ms voice frame in DMR rate (index 33), and what the bridge
//! puts into a DMR voice burst's AMBE block.  Internal layout of those
//! 9 bytes:
//!
//! - 36 dibits packed MSB-pair-first (4 dibits per byte, dibit 0 in
//!   bits 7..6 of byte 0).
//! - On-air interleave per ETSI TS 102 361-1 section 9.1: each dibit
//!   `i` writes its MSB to row `RW[i]` column `RX[i]` and its LSB to
//!   row `RY[i]` column `RZ[i]` of a 4-row source matrix.
//! - Row 0 (24 bits): 12 source bits (cols 23..12) + Golay(24,12)
//!   parity (cols 11..0).
//! - Row 1 (23 bits): 12 PN-whitened source bits (cols 22..11) +
//!   Golay(23,12) parity (cols 10..0).  Whitening seed is the 12
//!   row-0 source bits read MSB-first.
//! - Row 2 (11 bits): unprotected source bits (cols 10..0).
//! - Row 3 (14 bits): unprotected source bits (cols 13..0).
//!
//! Total source bits: 12 + 12 + 11 + 14 = 49.
//!
//! Decode corrects C0 and C1 (up to 3 bit errors each) and flags
//! frames with too many errors as erasures (`ChannelDecoded`).
//!
//! References: AMBE-3000R Users Manual, ETSI TS 102 361-1 section 9.1,
//! mbelib's `ambe3600x2450.c` (independent C implementation,
//! cross-checked at every step).

const GOLAY_23_12_GEN: u32 = 0xC75;

/// Pseudo-random whitening LCG: `pr_{i+1} = (mult * pr_i + inc) mod
/// modulus`; output bit is the high bit of the new state.  Matches
/// mbelib's `mbe_demodulateAmbe3600x2450Data`.
const PN_MULT: u32 = 173;
const PN_INC: u32 = 13849;
const PN_MOD: u32 = 0x10000;

const DIBITS_PER_FRAME: usize = 36;
pub const RAW_BYTES: usize = 7;
pub const CODED_BYTES: usize = 9;
pub const RAW_BITS: usize = 49;

/// `MBELIB_TO_CHIP[i]` is the chip's bit position (0..48) carrying the
/// codec source bit that mbelib calls `ambe_d[i]`.  The two orders are
/// the same multiset (mbelib's ambe_d[] reverse-engineered from the
/// chip; the chip's CHAND-format raw output uses a different
/// permutation).  Discovered empirically by cross-correlating 8208
/// chip-captured (mbelib-order, chip-order) bit-pairs across 12
/// utterances; every mbelib position mapped to a unique chip position.
const MBELIB_TO_CHIP: [usize; RAW_BITS] = [
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 41, 43, 45, 47, 1, 4, 7, 10, 13, 16, 19,
    22, 25, 28, 31, 34, 37, 40, 42, 44, 46, 48, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38,
];

/// Each on-air dibit `i` writes its MSB to `fr[RW[i]][RX[i]]`.
const RW: [u8; 36] = [
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2,
    0, 2, 0, 2,
];
const RX: [u8; 36] = [
    23, 10, 22, 9, 21, 8, 20, 7, 19, 6, 18, 5, 17, 4, 16, 3, 15, 2, 14, 1, 13, 0, 12, 10, 11, 9,
    10, 8, 9, 7, 8, 6, 7, 5, 6, 4,
];
/// Each on-air dibit `i` writes its LSB to `fr[RY[i]][RZ[i]]`.
const RY: [u8; 36] = [
    0, 2, 0, 2, 0, 2, 0, 2, 0, 3, 0, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3,
    1, 3, 1, 3,
];
const RZ: [u8; 36] = [
    5, 3, 4, 2, 3, 1, 2, 0, 1, 13, 0, 12, 22, 11, 21, 10, 20, 9, 19, 8, 18, 7, 17, 6, 16, 5, 15, 4,
    14, 3, 13, 2, 12, 1, 11, 0,
];

/// Golay(23,12) data bits per codeword.
const GOLAY_DATA_BITS: usize = 12;
/// Golay(23,12) parity bits per codeword (= syndrome width).
const GOLAY_PARITY_BITS: usize = 11;
/// Golay(23,12) codeword length.
const GOLAY_23_BITS: usize = GOLAY_DATA_BITS + GOLAY_PARITY_BITS;
/// Errors Golay(23,12) / (24,12) always corrects; (24,12) also
/// detects (but cannot correct) one more.
const GOLAY_CORRECTABLE: u32 = 3;

/// Most C0 + C1 bit errors a frame may carry and still be used.
/// More means the Golay decode likely landed on the wrong codeword,
/// so the frame is an erasure.  mbelib's threshold
/// (`mbe_processAmbe2450Dataf`: `errs2 > 3` repeats the last frame).
const MAX_FRAME_ERRORS: u32 = 3;

/// Golay(23,12) syndrome: `word` (23 bits) modulo the generator.
/// Zero for a valid codeword.
fn golay_23_12_syndrome(word: u32) -> u32 {
    debug_assert!(word < (1 << GOLAY_23_BITS), "word must fit in 23 bits");
    let mut remainder = word;
    for i in (GOLAY_PARITY_BITS..GOLAY_23_BITS).rev() {
        if remainder & (1 << i) != 0 {
            remainder ^= GOLAY_23_12_GEN << (i - GOLAY_PARITY_BITS);
        }
    }
    remainder
}

/// Golay(23,12) syndrome -> error pattern of weight <= 3.  The code
/// is perfect: the 2048 patterns of weight 0..=3 map one-to-one onto
/// the 2048 syndromes.
static GOLAY_23_12_ERRORS: std::sync::LazyLock<Box<[u32]>> = std::sync::LazyLock::new(|| {
    // Syndrome 0 -> no error is the zero-initialized entry.
    let mut table = vec![0u32; 1 << GOLAY_PARITY_BITS].into_boxed_slice();
    let mut insert = |pattern: u32| table[golay_23_12_syndrome(pattern) as usize] = pattern;
    for a in 0..GOLAY_23_BITS {
        let one = 1 << a;
        insert(one);
        for b in a + 1..GOLAY_23_BITS {
            let two = one | (1 << b);
            insert(two);
            for c in b + 1..GOLAY_23_BITS {
                insert(two | (1 << c));
            }
        }
    }
    table
});

/// Systematic Golay(23,12) encode: 12 data bits -> 23-bit codeword
/// with data in bits 22..11 (MSB-aligned) and parity in bits 10..0.
/// Generator polynomial `0xC75` (x^11 + x^10 + x^6 + x^5 + x^4 + x^2
/// + 1), the standard P25 / DMR variant.
pub(crate) fn golay_23_12_encode(data: u16) -> u32 {
    debug_assert!(data < (1 << GOLAY_DATA_BITS), "data must fit in 12 bits");
    let shifted = u32::from(data) << GOLAY_PARITY_BITS;
    shifted | golay_23_12_syndrome(shifted)
}

/// Golay(23,12) decode: correct up to 3 bit errors in a 23-bit word.
/// Returns the 12 data bits and the number of bits corrected.  Never
/// fails (the code is perfect); 4+ errors silently miscorrect.
fn golay_23_12_decode(word: u32) -> (u16, u32) {
    let error = GOLAY_23_12_ERRORS[golay_23_12_syndrome(word) as usize];
    let data = (word ^ error) >> GOLAY_PARITY_BITS;
    (data as u16, error.count_ones())
}

/// Extended Golay(24,12) encode: Golay(23,12) in bits 23..1 plus an
/// overall even-parity bit in bit 0.
pub(crate) fn golay_24_12_encode(data: u16) -> u32 {
    let cw23 = golay_23_12_encode(data);
    let parity = cw23.count_ones() & 1;
    (cw23 << 1) | parity
}

/// Extended Golay(24,12) decode: correct up to 3 bit errors, detect 4.
/// Returns the 12 data bits and the number of bits corrected, or
/// `None` when the word is uncorrectable.
fn golay_24_12_decode(word: u32) -> Option<(u16, u32)> {
    let (data, corrected) = golay_23_12_decode(word >> 1);
    // The corrected codeword's overall parity must match bit 0; a
    // mismatch is one more error (in bit 0, or uncorrectable).
    let parity_error = (golay_23_12_encode(data).count_ones() & 1) ^ (word & 1);
    let errors = corrected + parity_error;
    (errors <= GOLAY_CORRECTABLE).then_some((data, errors))
}

/// Generate `n` PN bits from a 12-bit seed.  Seed is the 12 row-0
/// source bits packed MSB-first (col 23 is the MSB).  Output bit `i`
/// is the high bit of state after the `i`-th LCG advance.
pub(crate) fn pn_sequence(seed_12: u16, n: usize) -> Vec<bool> {
    debug_assert!(seed_12 < (1 << 12), "seed must fit in 12 bits");
    let mut pr: u32 = u32::from(seed_12) * 16;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        pr = (PN_MULT * pr + PN_INC) % PN_MOD;
        out.push((pr >> 15) & 1 == 1);
    }
    out
}

/// Deinterleave 9 channel-coded bytes into the 4-row source matrix.
fn deinterleave(coded: &[u8; CODED_BYTES]) -> [[u8; 24]; 4] {
    let mut fr = [[0u8; 24]; 4];
    for i in 0..DIBITS_PER_FRAME {
        let byte = coded[i / 4];
        let dibit = (byte >> (6 - 2 * (i % 4))) & 0x03;
        fr[RW[i] as usize][RX[i] as usize] = (dibit >> 1) & 1;
        fr[RY[i] as usize][RZ[i] as usize] = dibit & 1;
    }
    fr
}

/// Inverse of `deinterleave`: pack a 4-row source matrix into 9 bytes
/// of dibits.
fn interleave(fr: &[[u8; 24]; 4]) -> [u8; CODED_BYTES] {
    let mut out = [0u8; CODED_BYTES];
    for i in 0..DIBITS_PER_FRAME {
        let msb = fr[RW[i] as usize][RX[i] as usize];
        let lsb = fr[RY[i] as usize][RZ[i] as usize];
        let dibit = (msb << 1) | lsb;
        let byte_idx = i / 4;
        let bit_off = 6 - 2 * (i % 4);
        out[byte_idx] |= dibit << bit_off;
    }
    out
}

/// Read the low `width` cols of a source-matrix row as a word,
/// col `width - 1` in the MSB.
fn row_word(row: &[u8; 24], width: usize) -> u32 {
    row[..width]
        .iter()
        .rev()
        .fold(0, |word, &bit| (word << 1) | u32::from(bit))
}

/// Pack `bits` (each 0 or 1) MSB-first into the high bits of a 7-byte
/// buffer.  Bit 0 of input becomes bit 7 of byte 0; bit 48 becomes bit
/// 1 of byte 6 (byte 6 bit 0 unused).
fn pack_msb_first(bits: &[u8; RAW_BITS]) -> [u8; RAW_BYTES] {
    let mut out = [0u8; RAW_BYTES];
    for (i, &b) in bits.iter().enumerate() {
        out[i / 8] |= (b & 1) << (7 - (i % 8));
    }
    out
}

/// Inverse of `pack_msb_first`: unpack 49 bits from the high bits of
/// a 7-byte buffer.
pub fn unpack_msb_first(packed: &[u8; RAW_BYTES]) -> [u8; RAW_BITS] {
    let mut out = [0u8; RAW_BITS];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (packed[i / 8] >> (7 - (i % 8))) & 1;
    }
    out
}

/// Convert 49 source bits packed in mbelib's `ambe_d[]` order
/// (MSB-first into 7 bytes, low 7 bits of byte 6 unused) to the
/// chip's natural rate-34 packing.  Useful when the producer thinks
/// in mbelib's bit numbering; pipe the result into `channel_encode`.
pub fn permute_mbelib_to_chip(mbelib_packed: &[u8; RAW_BYTES]) -> [u8; RAW_BYTES] {
    let mbelib_bits = unpack_msb_first(mbelib_packed);
    let mut chip_bits = [0u8; RAW_BITS];
    for (i, &b) in mbelib_bits.iter().enumerate() {
        chip_bits[MBELIB_TO_CHIP[i]] = b;
    }
    pack_msb_first(&chip_bits)
}

/// Inverse of `permute_mbelib_to_chip`: take chip-order packed bits
/// (e.g. `channel_decode` output) and rearrange to mbelib's `ambe_d[]`
/// order.
pub fn permute_chip_to_mbelib(chip_packed: &[u8; RAW_BYTES]) -> [u8; RAW_BYTES] {
    let chip_bits = unpack_msb_first(chip_packed);
    let mut mbelib_bits = [0u8; RAW_BITS];
    for (i, slot) in mbelib_bits.iter_mut().enumerate() {
        *slot = chip_bits[MBELIB_TO_CHIP[i]];
    }
    pack_msb_first(&mbelib_bits)
}

/// Row widths of the source matrix: C0 = Golay(24,12), C1 =
/// whitened Golay(23,12), C2 / C3 unprotected.
const C0_BITS: usize = 24;
const C1_BITS: usize = 23;
const C2_BITS: usize = 11;
const C3_BITS: usize = 14;

/// `channel_decode_checked` result: the Golay-corrected source bits
/// plus the FEC verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelDecoded {
    /// 49 source bits in chip order, MSB-packed; best effort (C0 as
    /// received) when C0 is uncorrectable.
    raw: [u8; RAW_BYTES],
    /// Bit errors corrected in C0 + C1.
    errors: u32,
    /// C0 had more errors than Golay(24,12) can correct.
    c0_uncorrectable: bool,
}

impl ChannelDecoded {
    #[must_use]
    pub fn raw(&self) -> [u8; RAW_BYTES] {
        self.raw
    }

    /// Bit errors corrected in C0 + C1.
    #[must_use]
    pub fn errors(&self) -> u32 {
        self.errors
    }

    /// The frame is too damaged to trust: C0 uncorrectable or more
    /// than `MAX_FRAME_ERRORS` errors corrected.  Treat like a lost
    /// frame.
    #[must_use]
    pub fn is_erasure(&self) -> bool {
        self.c0_uncorrectable || self.errors > MAX_FRAME_ERRORS
    }
}

/// Decode 9 channel-coded bytes into 49 raw codec bits, packed
/// MSB-first into 7 bytes in the chip's natural rate-34 output order
/// (the order an AMBE-3000R produces when configured for raw 2450
/// bps speech-only mode), with Golay error correction per mbelib's
/// `mbe_processAmbe3600x2450Framef`: correct C0 with Golay(24,12),
/// seed the PN sequence from the corrected C0 data, dewhiten C1 and
/// correct it with Golay(23,12); C2 and C3 are unprotected.
pub fn channel_decode_checked(coded: &[u8; CODED_BYTES]) -> ChannelDecoded {
    let fr = deinterleave(coded);

    let c0_word = row_word(&fr[0], C0_BITS);
    let (c0, c0_errors, c0_uncorrectable) = match golay_24_12_decode(c0_word) {
        Some((data, errors)) => (data, errors, false),
        None => ((c0_word >> (C0_BITS - GOLAY_DATA_BITS)) as u16, 0, true),
    };

    // Whitening covers the full C1 codeword; pr[0] pairs with col 22.
    let pn = pn_sequence(c0, C1_BITS)
        .iter()
        .fold(0u32, |word, &bit| (word << 1) | u32::from(bit));
    let (c1, c1_errors) = golay_23_12_decode(row_word(&fr[1], C1_BITS) ^ pn);

    // mbelib-order bits, in the order ambe_d[0..48] uses internally.
    let fields = [
        (u32::from(c0), GOLAY_DATA_BITS),
        (u32::from(c1), GOLAY_DATA_BITS),
        (row_word(&fr[2], C2_BITS), C2_BITS),
        (row_word(&fr[3], C3_BITS), C3_BITS),
    ];
    let mut mbelib_bits = [0u8; RAW_BITS];
    let mut idx = 0;
    for (value, width) in fields {
        for bit in (0..width).rev() {
            mbelib_bits[idx] = ((value >> bit) & 1) as u8;
            idx += 1;
        }
    }

    let mut chip_bits = [0u8; RAW_BITS];
    for (i, &b) in mbelib_bits.iter().enumerate() {
        chip_bits[MBELIB_TO_CHIP[i]] = b;
    }
    ChannelDecoded {
        raw: pack_msb_first(&chip_bits),
        errors: c0_errors + c1_errors,
        c0_uncorrectable,
    }
}

/// `channel_decode_checked` without the FEC verdict.
pub fn channel_decode(coded: &[u8; CODED_BYTES]) -> [u8; RAW_BYTES] {
    channel_decode_checked(coded).raw
}

/// Recover the 49 source bits in mbelib bit order, MSB-packed into
/// 7 bytes.  Same wire format as `parity_expected_49bit.bin`:
/// channel-decode the FEC-coded frame to chip-order, then permute to
/// mbelib order.  Useful for capture / cross-decoder analysis.
pub fn to_source_bits(coded: &[u8; CODED_BYTES]) -> [u8; RAW_BYTES] {
    let chip = channel_decode(coded);
    permute_chip_to_mbelib(&chip)
}

/// Encode 49 raw codec bits (packed MSB-first into 7 bytes in the
/// chip's natural rate-34 output order) into the 9-byte channel-coded
/// form.
///
/// Bit-exact against an AMBE-3000R chip: verified on 8208 chip-
/// captured frames across 12 utterances, every byte matches.  Uses
/// the standard P25 / DMR Golay generator polynomial (`0xC75`); the
/// chip applies whitening to the full 23-bit codeword AFTER Golay
/// encoding, not just the 12 data bits before.
pub fn channel_encode(raw: &[u8; RAW_BYTES]) -> [u8; CODED_BYTES] {
    let chip_bits = unpack_msb_first(raw);
    let mut bits = [0u8; RAW_BITS];
    for (i, slot) in bits.iter_mut().enumerate() {
        *slot = chip_bits[MBELIB_TO_CHIP[i]];
    }
    let mut fr = [[0u8; 24]; 4];

    // Row 0: 12 source bits (bits[0..12]) -> Golay(24,12) -> 24-bit
    // codeword in cols 23..0.  golay_24_12_encode returns codeword
    // with data in bits 23..12 and parity in bits 11..0.
    let mut row0_data = 0u16;
    for &b in &bits[0..12] {
        row0_data = (row0_data << 1) | u16::from(b);
    }
    let cw0 = golay_24_12_encode(row0_data);
    #[expect(
        clippy::needless_range_loop,
        reason = "col is used both as the matrix index and as the codeword shift amount"
    )]
    for col in 0..24 {
        fr[0][col] = ((cw0 >> col) & 1) as u8;
    }

    // Row 1: Golay(23,12) on the 12 source bits (bits[12..24]),
    // then PN-whiten the FULL 23-bit codeword (cols 22..0) bit-for-
    // bit with pr[0..22].  This matches the chip's wire form:
    // dewhitening the wire reverses the modulation and lands a
    // valid standard Golay codeword in cols 22..0 (verified
    // bit-for-bit on 8208 chip-captured frames).  Whitening just
    // the 12 data positions instead -- as nambe's encoder does --
    // produces a different wire form (data bits match, parity
    // bytes differ) that decodes to the same source bits but is
    // not what the chip would have emitted.
    let pr = pn_sequence(row0_data, 23);
    let mut data1 = 0u16;
    for &b in &bits[12..24] {
        data1 = (data1 << 1) | u16::from(b);
    }
    let cw1 = golay_23_12_encode(data1);
    for col in 0..23 {
        let bit = ((cw1 >> col) & 1) as u8;
        fr[1][col] = bit ^ u8::from(pr[22 - col]);
    }

    // Row 2: 11 unprotected source bits (bits[24..35]) at cols 10..0.
    for (i, &b) in bits[24..35].iter().enumerate() {
        fr[2][10 - i] = b;
    }

    // Row 3: 14 unprotected source bits (bits[35..49]) at cols 13..0.
    for (i, &b) in bits[35..49].iter().enumerate() {
        fr[3][13 - i] = b;
    }

    interleave(&fr)
}

/// Encode 49 source bits in mbelib `ambe_d[]` order to a 9-byte
/// channel-coded AMBE+2 frame.  Combines `pack_msb_first` +
/// `permute_mbelib_to_chip` + `channel_encode`; useful for callers
/// that produce 49 unpacked bits per frame (one byte per bit, 0/1).
pub fn encode_from_ambe_d(ambe_d: &[u8; RAW_BITS]) -> [u8; CODED_BYTES] {
    let mbelib_packed = pack_msb_first(ambe_d);
    let chip_packed = permute_mbelib_to_chip(&mbelib_packed);
    channel_encode(&chip_packed)
}

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    #[test]
    fn golay_23_12_known_zero() {
        assert_eq!(golay_23_12_encode(0), 0);
    }

    #[test]
    fn golay_23_12_systematic_data_position() {
        // Data goes into bits 22..11; for data = 0x801 (bits 11 + 0
        // set) the codeword's bits 22 and 11 are set.
        let cw = golay_23_12_encode(0x801);
        assert_eq!((cw >> 22) & 1, 1);
        assert_eq!((cw >> 11) & 1, 1);
    }

    #[test]
    fn golay_24_12_extended_parity_balances() {
        for data in 0u16..(1 << 12) {
            let cw = golay_24_12_encode(data);
            assert_eq!(
                cw.count_ones() % 2,
                0,
                "data={data:x}: codeword parity not even"
            );
        }
    }

    /// Flip `bits` (row, col) of the source matrix inside `coded`.
    fn flip(coded: &[u8; CODED_BYTES], bits: &[(usize, usize)]) -> [u8; CODED_BYTES] {
        let mut fr = deinterleave(coded);
        for &(row, col) in bits {
            fr[row][col] ^= 1;
        }
        interleave(&fr)
    }

    /// Arbitrary 49 raw bits with byte 6's unused low bits cleared.
    fn masked(raw: [u8; RAW_BYTES]) -> [u8; RAW_BYTES] {
        let mut masked = raw;
        masked[6] &= 0x80;
        masked
    }

    #[test]
    fn golay_23_12_table_covers_every_syndrome() {
        // Perfect code: every syndrome but 0 has a nonzero pattern.
        assert!(GOLAY_23_12_ERRORS[1..].iter().all(|&e| e != 0));
        assert!(GOLAY_23_12_ERRORS.iter().all(|&e| e.count_ones() <= 3));
    }

    #[test]
    fn golay_24_12_detects_four_errors() {
        let cw = golay_24_12_encode(0xA5C);
        assert_eq!(golay_24_12_decode(cw), Some((0xA5C, 0)));
        assert_eq!(golay_24_12_decode(cw ^ 0b1_0000_0001_0001_0001), None);
        assert_eq!(golay_24_12_decode(cw ^ 0b1111), None);
    }

    #[test]
    fn four_c0_errors_are_an_erasure() {
        let raw = masked([0x5A; RAW_BYTES]);
        let coded = flip(&channel_encode(&raw), &[(0, 23), (0, 17), (0, 9), (0, 0)]);
        assert!(channel_decode_checked(&coded).is_erasure());
    }

    #[test]
    fn errors_over_threshold_are_an_erasure() {
        // 2 + 2 errors: each row corrects, but the total is over
        // MAX_FRAME_ERRORS.
        let raw = masked([0xC3; RAW_BYTES]);
        let coded = flip(&channel_encode(&raw), &[(0, 23), (0, 1), (1, 22), (1, 0)]);
        let decoded = channel_decode_checked(&coded);
        assert_eq!(decoded.raw(), raw);
        assert_eq!(decoded.errors(), 4);
        assert!(decoded.is_erasure());
    }

    proptest! {
        #[test]
        fn golay_23_12_corrects_up_to_three(
            data in 0u16..(1 << GOLAY_DATA_BITS),
            positions in proptest::collection::btree_set(0..GOLAY_23_BITS, 0..=3),
        ) {
            let error: u32 = positions.iter().map(|&p| 1 << p).sum();
            let decoded = golay_23_12_decode(golay_23_12_encode(data) ^ error);
            prop_assert_eq!(decoded, (data, error.count_ones()));
        }

        #[test]
        fn golay_24_12_corrects_up_to_three(
            data in 0u16..(1 << GOLAY_DATA_BITS),
            positions in proptest::collection::btree_set(0..C0_BITS, 0..=3),
        ) {
            let error: u32 = positions.iter().map(|&p| 1 << p).sum();
            let decoded = golay_24_12_decode(golay_24_12_encode(data) ^ error);
            prop_assert_eq!(decoded, Some((data, error.count_ones())));
        }

        #[test]
        fn c0_errors_corrected(
            raw in any::<[u8; RAW_BYTES]>(),
            cols in proptest::collection::btree_set(0..C0_BITS, 1..=3),
        ) {
            let raw = masked(raw);
            let bits: Vec<_> = cols.iter().map(|&c| (0, c)).collect();
            let decoded = channel_decode_checked(&flip(&channel_encode(&raw), &bits));
            prop_assert_eq!(decoded.raw(), raw);
            prop_assert_eq!(decoded.errors() as usize, bits.len());
            prop_assert!(!decoded.is_erasure());
        }

        #[test]
        fn c1_errors_corrected(
            raw in any::<[u8; RAW_BYTES]>(),
            cols in proptest::collection::btree_set(0..C1_BITS, 1..=3),
        ) {
            let raw = masked(raw);
            let bits: Vec<_> = cols.iter().map(|&c| (1, c)).collect();
            let decoded = channel_decode_checked(&flip(&channel_encode(&raw), &bits));
            prop_assert_eq!(decoded.raw(), raw);
            prop_assert_eq!(decoded.errors() as usize, bits.len());
            prop_assert!(!decoded.is_erasure());
        }

        #[test]
        fn channel_encode_decode_round_trip(raw in any::<[u8; RAW_BYTES]>()) {
            // pack_msb_first packs bit i into byte i/8 at position
            // 7-(i%8), so bit 48 lands at byte 6 bit 7 and bits 6..0
            // of byte 6 are unused.  Mask those off so the round-trip
            // compares like-with-like.
            let mut masked = raw;
            masked[6] &= 0x80;
            let decoded = channel_decode_checked(&channel_encode(&masked));
            prop_assert_eq!(decoded.raw(), masked);
            prop_assert_eq!(decoded.errors(), 0);
        }

        #[test]
        fn permute_round_trip(raw in any::<[u8; RAW_BYTES]>()) {
            let mut masked = raw;
            masked[6] &= 0x80;
            prop_assert_eq!(permute_chip_to_mbelib(&permute_mbelib_to_chip(&masked)), masked);
            prop_assert_eq!(permute_mbelib_to_chip(&permute_chip_to_mbelib(&masked)), masked);
        }

        #[test]
        fn encode_from_ambe_d_round_trip(bits in any::<[bool; RAW_BITS]>()) {
            let ambe_d: [u8; RAW_BITS] = bits.map(u8::from);
            let coded = encode_from_ambe_d(&ambe_d);
            let chip_packed = channel_decode(&coded);
            let mbelib_packed = permute_chip_to_mbelib(&chip_packed);
            let recovered = unpack_msb_first(&mbelib_packed);
            prop_assert_eq!(recovered, ambe_d);
        }
    }

    #[test]
    fn to_source_bits_silence_frame() {
        // Silence frame: b0=124 (0b1111100), b1..b8=0.
        // b0 scatters to mbelib positions [0,1,2,3,37,38,39];
        // 124 = MSB-first 1111100, so positions [0,1,2,3,37] are set.
        // Packed into 7 bytes MSB-first:
        //   byte 0 bits 0-7:  1111_0000 = 0xF0
        //   bytes 1-3:        all zero
        //   byte 4 bits 32-39: bit 37 => position 2 => 0b0000_0100 = 0x04
        //   bytes 5-6:        all zero
        let expected: [u8; RAW_BYTES] = [0xF0, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00];
        assert_eq!(to_source_bits(&crate::SILENCE_FRAME), expected);
    }
}
