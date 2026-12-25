# asl-dmr-bridge -- ASL3 to DMR Bridge

Bridge an FM repeater (via AllStarLink / ASL3) to a DMR network by acting as a
Homebrew-variant DMR peer. Initial target is Brandmeister; `[network] profile`
is an enum matched in `bridge/src/network.rs`, so other networks (DMR+, TGIF)
can be added later.

---

## Physical Topology

```
FM Repeater --audio-->  ASL3 (Asterisk)
                          \- chan_usrp (UDP slin16)
                                |
                                v
                        [asl-dmr-bridge]
                         ambe crate <-> AMBE dongle
                                |
                                v BM Homebrew variant
                        DMR Network Master
                                |
                                v
                          DMR Repeater(s)
```

---

## Logical Architecture

```
ASL3 (Asterisk)
  \- chan_usrp (UDP slin16)
        |
        v
  [usrp]  <---------------------------------+
        |                                   |
        v                                   |
  [ambe crate]  <-> ThumbDV / AMBEserver    |
        |                                   |
        v                                   |
  [homebrew_client] <-> DMR Network           |
        |                                   |
        +-------- [ptt] ---------------------+
```

All components run concurrently as separate tokio tasks (USRP rx,
USRP tx, Homebrew session, voice_task, stats, timers) communicating
over `tokio::sync::mpsc` channels.  `main` spawns each branch with
`spawn_branch`: any branch exiting (Ok, Err or panic) trips the shared
cancel token, the siblings shut down through their cancel-aware
paths, and `join_branches` reports the first error in branch order
(a panic is re-raised after all branches finish).  The codec runs on
its own OS thread (see "Vocoder runs on its own thread" below).

### Crate Layout

Library crates are layered so the wire codecs stay pure and sync; the
async runtime sits on top of them.

```
dmr-types       IDs, Slot, ColorCode, Destination, repeater fields
                (Frequency, Callsign, Latitude, Longitude)
dmr-wire        DMRD, Homebrew framing (homebrew), burst facade
                (burst: voice LC / voice bursts, embedded LC; BPTC,
                FEC, sync kept private).  Pure sync: dmr-types, sha2,
                thiserror only
dmr-events      call metadata, stats events, callsign lookup type
ambe            vocoder backends (neural, dynarmic, ThumbDV, AMBEserver)
dsp, pcm-utils  audio chain, WAV / PCM helpers
dmr-gateway     voice runtime: voice_task, PttMachine, codec thread,
                outbound DMRD queue, AudioFrame (tokio; uses all above)
usrp-wire       USRP packet codec
dmr-subscriber  subscriber DB
brandmeister-api  Halligan REST client
bridge          the asl-dmr-bridge binary: config, Homebrew session
                (homebrew_client), USRP transport, wiring
```

Other binaries: `ambe-tool`, `ambeserver`, `usrp-tool`, `bmcli`;
`dv3000-wire` is the DV3000 packet codec used by `ambe` and `ambeserver`.

---

## Talkgroup / Slot Assignment

The bridge operates on a single configured (slot, talkgroup) pair. Both
directions (ASL3 -> DMR and DMR -> ASL3) use the same pair. Inbound traffic on
any other (slot, talkgroup) is silently dropped.

Configured via `[dmr]` section: `slot` (TS1 or TS2), `talkgroup`.

---

## Prior Art and References

Reference material, not runtime dependencies.

| Project | URL | Used for |
|---|---|---|
| HBlink3 | https://github.com/HBLink-org/hblink3 | Homebrew DMR protocol reference; `hblink.py` for auth handshake and RPTC format; `dmr_utils.py` for frame assembly constants |
| DMRGateway | https://github.com/g4klx/DMRGateway | **Primary reference** for both the Homebrew wire protocol (RPTC format used by Pi-Star/WPSD) and for DMR Layer 2 burst handling in software: `DMRData.cpp` extracts the 108-bit payload halves from the 33-byte `dmr_data`; `DMRSlotType.cpp` decodes the slot-type field (header / terminator / voice A-F); `DMREMB.cpp` and `DMREmbeddedData.cpp` parse embedded signaling across voice superframes; `DMRFullLC.cpp` handles the LC in voice header/terminator.  Talks Homebrew DMRD on the peer side (our exact context), so its burst-handling code is isolated from radio timing.  Does not decode AMBE audio. |
| MMDVMHost | https://github.com/g4klx/MMDVMHost | MMDVM host process; defines local DMRC format (unrelated to the BM wire protocol).  `DMRSlot.cpp` is a cross-check for DMRGateway's burst disassembly (same author, same DMR Layer 2 classes, but tangled with modem IO).  `AMBEFEC.cpp` has the DMR_A/B/C_TABLE position tables and `regenerateDMR()` which runs Golay(24,12) + Hamming + PRNG whitening on voice codewords. |
| ambe-server | https://github.com/f4fxl/ambe-server | AMBE dongle daemon; provides PCM<->AMBE+2 transcoding (UDP, DV3000 packets) |
| serialDV | https://github.com/f4exb/serialDV | C++ reference for the AMBE3000 serial wire protocol (packet mode, encode/decode transactions) -- useful when reviewing `ambe/src/thumbdv.rs` / `ambe/src/dv3000.rs` against known-good behaviour. Scope is the codec chip only; no DMR burst disassembly. |
| AMBETools (G4KLX) | https://github.com/g4klx/AMBETools | `AMBE2WAV` / `WAV2AMBE` / `AMBE2DVTOOL` CLI utilities. Useful for cross-checking our `.amb` handling, confirming AMBE3000 per-mode RATEP/FEC settings, and producing reference WAVs from `.amb` captures (cross-decoder sanity, not ground truth). |
| OP25 | https://github.com/osmocom/op25/tree/master/op25/gr-op25_repeater/lib | Alternative AMBE+2 reference implementation (`ambe_encoder.cc`, `imbe_decoder.cc`, `software_imbe_decoder.cc`); `dmr_const.h` for DMR sync/EMB constants; `dmr_bs_tx_bb_impl.cc` is the TX (burst assembly) side -- symmetric to the RX disassembly we need. |
| ASL-Asterisk / chan_usrp | https://github.com/AllStarLink/ASL-Asterisk/blob/develop/asterisk/channels/ | Authoritative USRP protocol definition: `chan_usrp.h`, `chan_usrp.c` |
| ETSI TS 102 361-1 | https://www.etsi.org/deliver/etsi_ts/102300_102399/10236101/ | DMR Layer 2 framing spec; authoritative reference for dmr_data field layout |
| DSD (szechyjs) | https://github.com/szechyjs/dsd | Digital Speech Decoder (ISC license, same author as mbelib).  `dmr_const.h` has the rW/rX/rY/rZ deinterleave tables (36 entries each) that map 36 dibits from the DMR voice burst into the `ambe_fr[4][24]` structure.  `dmr_voice.c` shows the physical burst layout: Frame1(36 dibits) + Frame2a(18) + SYNC/EMB(24) + Frame2b(18) + Frame3(36) = 132 dibits = 264 bits = 33 bytes. |
| ok-dmrlib | https://github.com/OK-DMR/ok-dmrlib | Python DMR library (AGPL-3.0) with complete ETSI FEC implementations (Golay, Hamming, BPTC, QR, RS, Trellis), PCAP tools, and 95% test coverage.  `test_burst.py` has hex-encoded DMRD test packets with voice bursts A-F -- useful as test vectors.  Code cannot be ported (AGPL), but test data (captured RF) and algorithm understanding are fine. |
| MMDVM-Dissector | https://github.com/marrold/MMDVM-Dissector | Wireshark dissector for MMDVM protocol.  Includes `mmdvm_example.pcap` -- a captured packet trace that likely contains DMRD voice frames.  Useful for generating test vectors.  CC BY-NC-SA 4.0. |
| USRP2DMR (MMDVM_CM) | https://github.com/juribeparada/MMDVM_CM/tree/master/USRP2DMR | Another USRP-to-DMR bridge from the MMDVM_CM cross-mode suite (juribeparada).  Different lineage; useful for cross-checking Homebrew protocol behavior and call-handling shape. |
| kb9mwr AMBE notes | https://www.qsl.net/kb9mwr/projects/dv/codec/ambe.html | Background on AMBE+2 patent/licensing situation and links to open-source decoders. Not a bit-layout reference -- AMBE+2 internals are not publicly documented. |

---

## Component Specifications

### USRP Protocol (ASL3 Interface)

USRP is an AllStarLink-specific UDP audio protocol (unrelated to Ettus Research
USRP SDR hardware despite the shared name). The authoritative definition is
`chan_usrp.h` / `chan_usrp.c` in the ASL-Asterisk repo.

A packet is a 32-byte header followed by an optional audio payload. All u32
header fields are network byte order (big-endian, via htonl/ntohl in C).
Audio samples are native byte order (raw memcpy in C).

Header layout (`struct _chan_usrp_bufhdr`):
```
eye[4]        b"USRP"       magic / verification string
seq[4]        u32            sequence number (0 bypasses loss detection)
memory[4]     u32            memory ID (zero default)
keyup[4]      u32            PTT state: 1 = keyed, 0 = unkeyed
talkgroup[4]  u32            trunk TG id
type[4]       u32            0 = USRP_TYPE_VOICE, 1 = USRP_TYPE_DTMF, 2 = USRP_TYPE_TEXT
mpxid[4]      u32            reserved for future use
reserved[4]   u32            reserved for future use
```

Voice payload: 160 x i16 = 320 bytes (20 ms at 8 kHz slin16).

Unkey (PTT release): header-only packet with keyup=0, no audio payload.

Between the USRP tasks and `voice_task`, `dmr_gateway::audio::AudioFrame`
is either `Voice` (one 20 ms PCM frame) or `Unkey`.  `rx_task` drops a
header-only keyup: it carries no audio, and the first voice frame keys
the call.

No existing Rust crate implements this protocol. See `bridge/src/usrp.rs`.

DMR->FM pacing: `tx_task` sends voice frames on an absolute 20 ms
schedule.  Each stream's first frame waits `tx_prefill_frames`
intervals so the queue holds a cushion against DMR's 3-frames-per-
60-ms burst delivery; slight lateness is made up from the schedule,
but a frame more than one interval late (a stall) re-anchors the
schedule at now instead of bursting the backlog.  Control frames
(unkey) end the stream.  On shutdown pacing stops and the queue
drains unpaced.

Configuration: `local_host`, `local_port`, `remote_host`, `remote_port`,
`byte_swap` (for cross-endian peers), `tx_prefill_frames`.

---

### AMBE Transcoder

PCM <-> AMBE+2 transcoding. Implemented as a separate workspace crate (`ambe`)
that abstracts over four backends behind `Encoder` and `Decoder` traits.
Callers hold a `Codec`: either one backend serving both directions
(`Codec::joint`: chip, AMBEserver session, dynarmic) or an independent
encoder + decoder (`Codec::split`, e.g. neural encoder + dynarmic
decoder).  Backends:

- **ThumbDV** (serial): DVSI AMBE-3000 over USB-serial, DV3000 packet protocol.
- **AMBEserver** (UDP): network client for an existing AMBEserver daemon,
  same DV3000 packet protocol but over UDP (default port 2460).
- **dynarmic** (software, feature-gated, not in pre-built debs):
  MD380 firmware vocoder JIT-emulated by dynarmic; encode + decode.
- **neural** (feature-gated): tract-loaded ONNX encoder + configurable
  decoder.  Encoder and decoder are independently selected by
  `encoder_backend` / `decoder_backend` under `[vocoder.neural]`
  (defaults: both `neural`).  When
  `decoder_backend = "neural"`, a `[vocoder.neural.decoder]` sub-section
  specifies the model split directory, GRU weight directory, and step
  kernel (`native_gru` or `onnx`).  `warm_cache()` defers dynarmic JIT
  init until after tract model loading completes.

Backend selection is one type, `ambe::spec::CodecSpec`: `Joint(ChipSpec)`
(thumbdv / ambeserver / dynarmic) or `Split { EncoderSpec, DecoderSpec }`,
where each half is a `ChipSpec` half or neural (encoder model path;
decoder model dir + step kernel with its weights + sample temperature).
`open()` (on the codec or on either half) is the only place a selection
becomes a backend, and the shared defaults (AMBEserver port, ThumbDV
baud, sample temperature) are `ambe::spec` constants.  Every variant
exists in every build; one whose cargo feature is off fails
`check_compiled()` / `open()` with `VocoderError::NotCompiled`.  The
bridge parses `[vocoder]` straight into a `CodecSpec` (a missing
required sub-section, or a backend not compiled in, is a config error
at load); `ambe-tool`, `ambeserver` and the examples map `clap` flags
onto it via `ambe::cli`.

DV3000 packet format (shared by ThumbDV and AMBEserver):
- Start byte 0x61, 2-byte big-endian payload length, 1-byte type.
- Types: 0x00 control, 0x01 AMBE, 0x02 audio.
- AMBE+2 for DMR uses a specific RATEP (3600x2450) control configuration.
- No sequence numbers: ThumbDV / AMBEserver transports discard unread
  input before each request (so a late reply to a timed-out request
  can't pair with the next one), skip replies of the wrong kind
  (`dv3000_wire::is_reply_to`), and on serial resync past garbage by
  scanning for the start byte.  The serial side is one transport,
  `dv3000_wire::serial::SerialTransport`, used by the `ambe` ThumbDV
  backends and the `ambeserver` serial relay.  It lives in the wire
  crate (not `ambe`) because it is framing only, with no vocoder
  semantics, and both consumers already depend on the wire crate.

`Codec::reset()` is called at every PTT-up boundary so a new stream
doesn't inherit the previous stream's per-stream state.

Neural codecs have lookahead: decoders lag input by 2 frames and the
encoder by `context_lookahead` frames.  `Encoder::flush()` /
`Decoder::flush()` return that pending output at end of stream (default:
nothing), so the last ~40 ms of an over is played out instead of being
discarded by the next `reset()`.

Frame sizes:
- PCM: 160 samples x i16 = 320 bytes (20 ms at 8 kHz)
- AMBE+2: 9 bytes (72 bits)

---

### Audio Chain

Each direction runs PCM through one `dsp::chain::Chain`, built once
from config at startup (`bridge/src/audio.rs`) and owned by the USRP
task for that direction: `rx_task` (FM->DMR, before voice_task's
encoder) and `tx_task` (DMR->FM, after the decoder).  Stages, in
order, each left out when disabled:

1. Static trim, `[gain].*_db`.
2. FM->DMR only: voice-band filter (`[encode_filter]`): elliptic HP6
   (300 Hz passband edge, 0.2 dB ripple, >= 40 dB down across the
   67.0-254.1 Hz CTCSS band) + Butterworth LP4 @ 3.6 kHz (-0.35 dB at
   3.4 kHz).
3. AGC, `[agc.*]`: peak envelope follower cascaded with a gain
   smoother, each with its own attack/release; gain frozen while a
   ~2 ms short-term RMS is under `noise_gate_dbfs` (3 dB hysteresis).
   Does not bound its own output.
4. Look-ahead limiter, `[limiter.*]`: 2 ms look-ahead, gain reduction
   ramped in ahead of each peak and released smoothly across frames,
   configurable ceiling.  Always present when the AGC is enabled.

Trim first sets the level every later stage sees and cannot push past
the limiter; the HP ahead of the AGC keeps it from tracking CTCSS /
DC the encoder never hears; the limiter last bounds the output.
Stages work on normalized f32 with one rounded, saturating i16
quantization at the chain exit (any clamping logged per call as
`call_clip`).  An all-off chain is bit-exact.  Stage state resets at
call boundaries: unkey (both directions) and, FM->DMR, keyed voice
after an `fm_idle_timeout` gap (lost unkey).

Static gain is applied in software for every vocoder backend; the
codec's own gain (DV3000 GAIN) is pinned at 0 dB at startup, so
`[gain]` behaves identically on chip and software backends.

---

### Homebrew-Variant DMR Protocol (BM)

Packet framing (tags, RPTL/RPTK/RPTC/RPTPING/RPTCL builders, master
packet `classify`) is `dmr-wire/src/homebrew.rs`; the session (auth
retransmit, keepalive, reconnect) is `bridge/src/homebrew_client.rs`,
and the BM RPTC field values are `bridge/src/network.rs`.  Implements
the client side of the Homebrew-variant protocol used by
DMRGateway/WPSD/Pi-Star when connecting to Brandmeister.

BM uses Homebrew-style RPTL/RPTK/RPTC auth and RPTPING keepalive, but it is
NOT pure HBlink3 Homebrew -- BM validates the RPTC config content beyond
what HBlink3 requires. Default/placeholder values are rejected.

#### Auth Handshake

```
Client -> Server:  RPTL + repeater_id[4]
Server -> Client:  RPTACK + nonce[4]
Client -> Server:  RPTK + repeater_id[4] + SHA256(nonce + password)[32]
Server -> Client:  RPTACK  (or MSTNAK on failure)
Client -> Server:  RPTC + config_packet[302]
Server -> Client:  RPTACK  (or MSTNAK on failure)
```

Each stage's packet is resent every `AUTH_RETRANSMIT` (2 s) until
answered, all within the overall `AUTH_TIMEOUT` (10 s); one lost UDP
packet no longer costs the whole timeout plus reconnect backoff.

Auth hash is plain SHA256 (NOT HMAC). 4-byte raw nonce is prepended to the
password bytes, SHA256'd, 32-byte raw digest sent in RPTK.

#### RPTC Config Packet (302 bytes total)

Format matches DMRGateway's `getConfig()` sprintf:
`%8.8s%9.9s%9.9s%2.2s%2.2s%+08.4f%+09.4f%03d%-20.20s%-19.19s%c%-124.124s%40.40s%40.40s`

Fields (all fixed-width, left-aligned space-pad for strings, zero-pad for
numbers, except lat/lon which are %+0N.4f format with explicit sign):

```
RPTC            [4]   tag
repeater_id     [4]   big-endian u32
callsign        [8]   ASCII, space-padded
rx_freq         [9]   ASCII digits, e.g. "434000000"
tx_freq         [9]   ASCII digits, e.g. "439000000"
tx_power        [2]   ASCII digits, e.g. "01"
color_code      [2]   ASCII digits, e.g. "01"
latitude        [8]   e.g. "+00.0000"
longitude       [9]   e.g. "+000.0000"
height          [3]   ASCII digits, e.g. "000"
location        [20]  ASCII, space-padded
description     [19]  ASCII, space-padded
slots           [1]   ASCII digit ('1', '2', '3', or '4'; see below)
url             [124] ASCII, space-padded (may be empty)
software_id     [40]  ASCII, space-padded
package_id      [40]  ASCII, space-padded
```

**BM validates these fields more strictly than HBlink3.** Empirically
determined by bisection testing against a real BM master:
- `software_id`: must match `/YYYYMMDD_*/` (8-digit date prefix + `_`
  + anything).
- `package_id`: must start with `MMDVM`.
- `rx_freq` / `tx_freq`: must be non-zero 9-digit Hz values. Zero or
  obviously-fake values (e.g. `000000001`) trigger a "wrong configuration"
  warning; true zeros cause MSTCL (disconnect).
- `slots`: ASCII digit per MMDVMHost convention -- `'1'` (duplex,
  TS1 only), `'2'` (duplex, TS2 only), `'3'` (duplex, both), `'4'`
  (simplex hotspot).  This bridge runs single-slot, so the byte is
  derived from `[dmr] slot` and is always `'1'` or `'2'`.
  (Earlier docs claimed BM rejects anything but `'3'`; bisection
  testing 2026-05-01 against 3104.master.brandmeister.network
  showed `'1'` and `'2'` are both accepted -- prior claim was an
  over-generalization.)
- `longitude`: must include sign prefix (`+000.0000`).

Unchecked (any value accepted): description, location, url, power,
color_code, height.

#### Voice Frame -- DMRD (53 bytes)

```
b"DMRD"        [4]   magic
seq            [1]   0-255 wrapping
src_id         [3]   on-air talker subscriber ID (24-bit; from [peer].src_id)
dst_id         [3]   destination TG (group call) or addressee SID (private call)
repeater_id    [4]   Homebrew peer identity (from [peer].dmr_id; may exceed 24 bits)
flags          [1]   slot (bit 7), call type (bit 6), frame type, data type
stream_id      [4]   unique per transmission
dmr_data      [33]   assembled DMR voice frame (see DMR Frame Assembly)
```

`dmr_wire::dmrd::Dmrd` holds `dst_id` and the call-type flag together
as `dmr_types::Destination` (`Group(Talkgroup)` or
`Unit(SubscriberId)`), and the voice LC builders take the same type.
Parsing validates every ID (a zero or out-of-range `dst_id` is a parse
error), so serializing cannot fail.

#### Keepalive

Send `RPTPING + repeater_id` every 5 seconds. Expect `MSTPONG`. Track last pong
time; reconnect if `keepalive_missed_limit` consecutive intervals pass without
a pong.

#### Disconnect

Send `RPTCL + repeater_id` on clean shutdown, after forwarding any
DMRD voice_task queued during `on_shutdown` (see below).

---

### DMR Voice Burst Disassembly (DMR -> ASL3)

The `dmr_data` field is **not** raw AMBE+2 bytes. It is a fully-assembled DMR
Layer 2 frame following ETSI TS 102 361-1 Section 9.1, with AMBE+2 codec bits
interleaved with sync patterns and embedded signaling.

#### Physical layout (33 bytes = 264 bits = 132 dibits)

```
Frame1       Frame2a    SYNC/EMB     Frame2b    Frame3
36 dibits    18 dibits  24 dibits    18 dibits  36 dibits
72 bits      36 bits    48 bits      36 bits    72 bits
```

Frame2 straddles the SYNC/EMB gap (36 + 36 = 72 bits).

#### AmbeFrame: raw on-air dibit stream

Each 72-bit AMBE codeword arrives bit-interleaved for RF protection.
We do **not** deinterleave in the burst-extraction path; instead
`AmbeFrame` carries the 36 on-air dibits packed MSB-first, 4 dibits
per byte (dibit 0 in bits 7..6), matching the DVSI/dsdcc convention.
This is what the AMBE-3000 chip expects: it deinterleaves and runs
FEC internally.

Each 72-bit codeword = 49 source bits + 23 FEC bits:
- Row 0 (24 bits): Golay(24,12) -- 12 source (u0) + 12 parity
- Row 1 (23 bits): Golay(23,12) -- 12 source (u1) + 11 parity, PRNG whitened
- Rows 2-3 (25 bits): u2-u7 (25 source bits, unprotected)

No Golay error correction is performed in software.  Over UDP the
codeword bits are intact, and both Golay codes are systematic.  The
DV3000 chip does do FEC, and it's essential that we pass it the raw
on-air dibits so the FEC parity is correctly positioned -- passing a
deinterleaved codeword makes chip FEC fail and output silence.

#### Decode path

```
33-byte burst
  -> split around SYNC/EMB -> 3 x 36-dibit codewords
  -> pack raw dibits (pack_dibits) -> AmbeFrame [u8; 9]
  -> Decoder::decode() (ThumbDV, AMBEserver, dynarmic, or neural)
     - hardware backends pass bytes through; chip deinterleaves + FEC
     - dynarmic emulates the MD380 firmware vocoder over the same
       on-air bits
     - neural decoder runs ONNX frame-conditioning + native Rust GRU
       (native_gru step, default) or full tract step (onnx step)
```

#### Frame type cycle

A voice superframe is: voice LC header, then repeating A-F voice bursts
(each carrying 3 AMBE codewords = 60 ms of audio), ending with a voice
terminator.  The DMRD flag byte carries frame_type + dtype_vseq so we can
track position without decoding the embedded signaling.  `Dmrd` holds
the pair as `dmrd::Burst`: `Voice(VoiceSeq)` (A-F), `VoiceSync` (burst
A, dtype_vseq ignored on parse and sent as 0), or `Data(DataType)`
(ETSI data type, reserved codes kept).  A voice sequence past F is a
parse error.

#### Test data

See [docs/TEST-VECTORS.md](docs/TEST-VECTORS.md) for the current coverage
matrix: ETSI normative tables (RS(12,9) generator, BPTC interleave), Python
reference implementations (dmrpy, ok-dmrlib), and live Brandmeister wire
captures (headers + terminators for 6 source radios).

### DMR Frame Assembly (ASL3 -> DMR)

Implemented in `dmr-wire/src/{bptc,embedded_lc,rs,fec,sync,frame}.rs`,
all crate-private; `dmr-wire/src/burst.rs` is the public facade
(`voice_lc_burst`, `decode_voice_lc_burst`, `voice_burst`,
`voice_ambe`, `EmbeddedLc::{voice, talker_alias}`, `VoiceLcKind`):

- `fec.rs` -- Golay(20,8,7), Hamming(13,9,3), Hamming(15,11,3),
  Hamming(16,11,4), QR(16,7,6) encoders.  Tables and parity equations
  cross-checked against DMRGateway.
- `rs.rs` -- RS(12,9) over GF(256) for Full LC checksum, with
  `LC_HEADER_MASK = 0x969696` and `LC_TERMINATOR_MASK = 0x999999`.
- `bptc.rs` -- BPTC(196,96) encoder for voice LC header/terminator.
  Builds the 9x15 matrix, applies row + column Hamming, interleaves
  via `(i * 181) % 196`, packs 33-byte burst (Info1 + SlotType1 +
  SYNC + SlotType2 + Info2).  Encoder validated byte-for-byte against
  11 live Brandmeister bursts from 6 different source radios.
- `embedded_lc.rs` -- BPTC(128,77) for the embedded LC fragments
  carried in voice bursts B-E.  LCSS sequencing: B=1 (first), C=3
  (continuation), D=3, E=2 (last), F=0 (null / RC).  Cross-checked
  against dmrpy's ETSI B.2 worked example.
- `sync.rs` -- SYNC patterns (`BS_VOICE_SYNC`, `BS_DATA_SYNC`) and
  the 48-bit EMB section builder (QR-encoded 7-bit info + 32-bit LC
  fragment).
- `frame.rs` -- voice burst assembly (three AMBE codewords +
  SYNC/EMB into 33 bytes) and the inverse disassembly for RX.

### PTT State Machine

Implemented in `dmr-gateway/src/ptt.rs` as `PttMachine`; the
`voice_task` event-loop dispatcher lives in `dmr-gateway/src/lib.rs`.

States: `Idle` / `Rx(RxCall)` / `RxHang(deadline)` / `Tx(TxCall)` /
`TxTail(TxTail)`.  Half-duplex: RX and RxHang block TX; TX and
TxTail block RX.

**ASL3 -> DMR** (`on_usrp`):
- USRP `keyup=1` in Idle: create TxCall (new stream_id, precomputed
  embedded LC fragments), send `TX_HEADERS` (3, as BrandMeister
  sends) voice LC header DMRDs so one lost UDP packet still leaves a
  header, buffer first PCM.
- TX pacing (`TxPacer`): the headers take one burst slot
  (`BURST_INTERVAL`, 60 ms) each, at 0, 60 and 120 ms, as a radio
  keys them on air.  Voice encoded meanwhile is held behind them and
  goes back to back right after the last header; later voice goes as
  soon as it is encoded, so only the call start is delayed (first
  burst ready at 40 ms, sent at 120 ms), with no steady-state
  latency.  This matches MMDVMHost (`DMRSlot.cpp`): on a header it
  queues `NO_HEADERS_DUPLEX` (3) copies into the modem's slot queue
  ahead of the voice (`writeQueueRF` / `writeQueueNet`), and the
  modem sends one per slot.  The terminator stays single.  At most
  `TX_VOICE_BACKLOG` (6) voice bursts are held; past that the oldest
  is dropped, so FM audio arriving faster than real time cannot grow
  latency without bound.
- In Tx: append PCM; every 3 frames, encode to AMBE, assemble burst
  with SYNC (burst A) or EMB-with-LC-fragment (bursts B-E) or null
  EMB (burst F), send DMRD (held only behind headers).  With a
  Talker Alias configured, the embedded LC alternates voice LC with
  each TA LC in turn (V, H, V, B1, V, B2, V, B3): the voice LC,
  which late entry needs, airs every other superframe (720 ms)
  whatever the alias length.
- USRP `keyup=0` in Tx: encode the partial burst with silence padding,
  then any encoder lookahead tail (`Encoder::flush`) as further bursts
  padded with the AMBE silence frame, build the voice terminator, and
  enter TxTail.  Every TX end (unkey, FM idle, TX timeout) does this.
- In TxTail: the call's pacer carries on and now paces voice too,
  so anything still queued (headers, voice), then the flushed bursts,
  then the terminator go one per `BURST_INTERVAL`, starting one interval after the last
  packet sent, and the tail reaches BM at on-air rate; the
  terminator goes last, then Idle.
  Keyed FM audio during TxTail releases the rest unpaced and starts
  the next call (no audio dropped).  On shutdown the tail is released
  unpaced so the bounded drains finish.  A Homebrew session reset
  drops the tail (its header went to the old session).
- Ignored in Rx / RxHang.

**DMR -> ASL3** (`on_dmrd`):
- DMRD voice header on configured slot/TG/call_type: enter Rx state.
- DMRD voice (or implicit Rx start from Idle/RxHang): extract three
  AMBE codewords from the burst, decode each, emit USRP voice frames.
- DMRD terminator with matching stream_id: send the decoder's lookahead
  tail (`Decoder::flush`) as USRP voice, then USRP unkey, enter RxHang
  for configured `hang_time`.  Every RX end (terminator, stream timeout,
  stream change on a header or voice burst, shutdown) goes through
  `end_rx_call`: metadata Clear, call-end stats, decoder tail, unkey,
  in that order, before any new call starts.
- Stream lock: while in Rx, voice from another stream is ignored
  until the active stream has been silent for `STREAM_LOCK` (one
  superframe, 360 ms); then the new stream takes over.  Stops
  interleaved streams (contention, an old stream's late tail) from
  unkeying and restarting FM every burst.  A voice LC header from
  another stream takes over at once, so a call following a lost
  terminator loses no audio; contention costs one switch.  A stream that ended
  normally (terminator or takeover) has its late packets dropped for
  `ENDED_STREAM_HOLDOFF` (2 s), in any state, so voice reordered
  behind a terminator cannot start a phantom call.  Not after a
  stream timeout: a resumed stream is live.
- Voice behind the last seq (late or duplicate; wrapping delta >=
  `SEQ_BEHIND`, half the u8 space) is dropped, not decoded, and does
  not move `last_seq`, so a reordered burst cannot rewind it into a
  phantom gap.
- Seq gap past `GAP_BOUNDARY_PACKETS` within a stream: play out the
  decoder tail (no unkey; same stream), then reset the decoder.
- Ignored in Tx.

**Stream timeout** (`on_timeout`): if `stream_timeout` (default
1.5 s, MMDVMHost's DMR network watchdog) elapses in Rx without new
voice frames, send USRP unkey and enter RxHang.  Handles lost
terminators.  Longer than `STREAM_LOCK`, so another stream's voice
can take over a silent call before it times out.

**Hang timer**: `RxHang(deadline)` delays returning to Idle so brief
pauses in speech don't drop PTT.  TX attempts during hang are ignored.

**FM idle timeout**: `fm_idle_timeout` (default 500ms) ends a Tx
call normally (flush + terminator, reason `fm_idle_timeout`, no
lockout) when keyed FM audio stops without an unkey -- the unkey was
lost (UDP drop, ASL restart).  usrp rx_task never drops unkey frames
(it waits for room in voice_task's channel; only voice frames drop),
but loss upstream of the bridge still happens.  voice_task polls
timeouts after its inputs, so a backlog of queued audio after a codec
stall is handled before the call is judged idle.

**TX timeout**: `tx_timeout` (default 180s) forces Tx -> TxTail ->
Idle with terminator if a call runs too long, and sets a TX lockout: further
keyed FM audio is dropped (no new call) until the FM side unkeys, so
a stuck PTT can't re-key the network.  Given the FM idle timeout,
keyed audio is recent whenever `tx_timeout` fires, so only a truly
stuck key locks out.  Keyed audio arriving after an `fm_idle_timeout`
gap also clears the lockout (the key was released but its unkey
lost), so a lost unkey never swallows the next over.  The lockout
lasts at most `tx_lockout_max` (default 600s; "0s" = unbounded):
past it, keyed audio starts a new call (logged), so a stuck key
re-keys the network for at most `tx_timeout` per `tx_timeout +
tx_lockout_max` and a peer that never unkeys isn't muted forever.  A
Homebrew session reset does not clear the lockout: a stuck key is an
FM-side fault, and clearing it would let the key re-key the network
after every reconnect.  The lockout is a flag orthogonal to the
state; inbound DMR RX proceeds normally during it.  on_audio also enforces `tx_timeout`, since a steady audio
backlog can starve the select loop's timeout arm.

**Shutdown** (`on_shutdown`): on cancel, cleanly emit unkey (if Rx)
or terminator (if Tx) so the peer sees a graceful end.  The
consumers (Homebrew session, USRP tx) do not exit on cancel: they
keep forwarding, unpaced, until voice_task drops its senders or
`SHUTDOWN_DRAIN` elapses, so the terminator and unkey actually
reach the wire.  Codec calls keep running after cancel for
`CODEC_SHUTDOWN_BUDGET` (`VoiceConfig::shutdown_drain`, anchored no
later than on_shutdown), so the final partial TX burst, the encoder
tail and the RX decoder tail go out before the terminator / unkey;
past the budget they return `Cancelled` and the terminator / unkey
are sent without them.  `SHUTDOWN_DRAIN` is the codec budget plus
`SHUTDOWN_DRAIN_MARGIN`: with a wedged backend the terminator /
unkey are queued only as the codec budget expires, so the consumers
must outlast it.  `SHUTDOWN_TIMEOUT` is separate: it bounds the
runtime's wait for leftover blocking work after all branches return.

`voice_task` is an `async fn` that dispatches events
(on_dmrd / on_usrp / on_timeout / on_shutdown) to the PttMachine.
All per-frame errors (decode, send-drop) are logged and the loop
continues.  It returns `Err(VocoderFailed)` only if the codec died,
so the process exits non-zero after a clean shutdown.

---

## Configuration

`config.example.toml` is the canonical schema reference -- every
field is documented inline.  A coverage test
(`bridge/tests/config_example_coverage.rs`) parses `config.rs` with
syn and asserts every Config struct field appears in the example.

---

## Known Sharp Edges

**BM RPTC validation.** BM validates specific RPTC fields by format, not
whitelist.  See the RPTC Config Packet section above for the rules.

**BM reconnect lockout.** After a successful connection, BM keeps the hotspot
ID in "connected" state for some time. Immediate reconnection attempts are
rejected with MSTNAK until the state clears.

**DMR frame assembly** is the highest-risk remaining component. `dmr_data`
requires correct bit interleaving per ETSI TS 102 361-1. Wrong framing
produces garbled audio or silent discard at the network. Study HBlink3's
`dmr_utils.py` thoroughly before implementing.

**Voice superframe sequencing.** The A/B/C frame cycle must be correct and
the voice LC header must precede the first voice frame.

**DMR ID registration.** Register a dedicated hotspot ID at radioid.net. Do
not reuse an existing repeater or subscriber radio ID.

**AMBE vocoder mode.** For ThumbDV/AMBEserver, AMBE+2 for DMR requires
specific RATEP configuration (3600x2450).

**Vocoder runs on its own thread; half-duplex, head-of-line.** One
DV3000 chip serves both directions.  The `Codec` is owned by a
dedicated OS thread (`dmr-gateway/src/codec_thread.rs`);
`voice_task` posts each encode / decode / flush / reset as a job on a
FIFO and awaits a oneshot reply, so calls stay strictly ordered with
no lock and never block a tokio worker.  A stuck chip still stalls
`voice_task` -- BOTH ingress (DMR->FM) and egress (FM->DMR) -- until
the per-frame reply deadline (`VOICE_TIMEOUT`: 100 ms serial, 500 ms
AMBEserver UDP; control requests get 2 s) fails the call, but
USRP pacing, USRP receive and the Homebrew keepalive keep running
in their own tasks.  A panicking codec call kills the thread; the
next call sees it gone and cancels the bridge (`fatal_vocoder`);
the bridge then exits non-zero so systemd records a failure.

**`try_send` drop warnings are problem sentinels, not noise.** The
logs in `dmr-gateway/src/ptt.rs` ("audio tx channel full,
dropping voice burst" and "DMRD out voice budget full, dropping packet")
should never fire in steady state -- the channels have 16-64 slots of
headroom and pacers drain promptly.  If either appears in
production, the consumer (usrp::tx_task or homebrew_client) is
stalled.  Investigate before dismissing.

DMRD ingress is the same: `homebrew_client::keepalive_loop` hands
inbound DMRD to voice_task with `try_send` and drops on full ("DMRD
rx: voice_task channel full", warned once per run of consecutive
drops, with the run's count when it ends).  Blocking there would
stall MSTPONG handling and pings behind a stalled codec, and the
session would drop on missed pongs.  Each drop is counted as
`dmrd_in_drops` in the stats heartbeat / summary, apart from the
per-direction frame `drops` (a dropped mid-stream voice packet is
also counted there, via the RX seq gap it leaves).

Inbound DMRD that fails to parse (e.g. dst_id 0, voice sequence past
F) is counted as `dmrd_parse_errors` in the heartbeat / summary.  A
misbehaving peer can send it at the full packet rate, so the "DMRD
parse error" warn fires on the first one and then at most once per
`PARSE_ERROR_LOG_INTERVAL` (60 s), with the count suppressed since
the previous warn.

The audio-tx side uses `mpsc::Sender::try_reserve_many` to reserve
all three voice-burst slots atomically: a partial burst would
produce an audible 20 ms gap mid-60 ms, so we drop the whole burst
with one warning when the channel can't take all three.

The DMRD-side warning specifically fires when `homebrew_client::run`
is in reconnect backoff (no consumer draining `dmrd_out_rx`); that
is by design -- voice frames queued during disconnect would be
discarded on reconnect anyway, so we drop them at the producer with
a log line rather than stall voice_task.

**DMRD egress is one ordered FIFO with two backpressure classes**
(`dmr_gateway::outbound`).  A TX stream must hit the wire as
header -> voice bursts -> terminator; separate voice and control
queues let the consumer reorder them (a terminator overtaking the
final flushed burst makes BM see voice after end-of-call), so every
packet shares one queue tagged `Outbound::Voice` / `Outbound::Control`.
The class policies are enforced on the producer side:

- Voice is budgeted at 64 queued bursts (a semaphore permit rides
  with each queued burst and is released on dequeue).  Past that,
  voice drops at the producer -- the receiver fills the gap with
  silence or comfort noise.
- Control (voice LC header, terminator) is exempt from the budget
  and the FIFO is unbounded.  Control frames must land or the
  receiving peer never sees the call boundaries: a missed header
  looks like a stream-timeout-recovered call; a missed terminator
  strands the peer's RX in hang state.  A brief stall on the
  homebrew side queues control frames rather than dropping them,
  which costs a little memory but never corrupts call semantics.

**Shutdown abandons codec work past CODEC_SHUTDOWN_BUDGET.** A codec
call in flight at cancel (or issued by on_shutdown) is awaited until
the post-cancel budget expires, then voice_task stops waiting and sends
the terminator / unkey without it.  The codec thread is detached: a
backend still blocked in I/O at process exit is simply torn down.

**Considered and rejected dependencies.**
- `hmac`: BM uses plain SHA256, not HMAC.
- `uuid`: stream IDs are u32, no UUIDs on the wire.
- `bytes`: `Vec<u8>` and `&[u8]` suffice.
