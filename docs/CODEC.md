# Codec choices

The bridge transcodes PCM (USRP/ASL3) <-> AMBE+2 (DMR).  Three
backends; each has different licensing and quality implications.

## ThumbDV / AMBEserver

DVSI AMBE+2 silicon (DV3000), accessed over USB-serial
(`backend = "thumbdv"`) or remotely via an AMBEserver daemon
(`backend = "ambeserver"`).  Same hardware vocoder either way.
The licensed reference; encode and decode quality are the on-air
baseline.  **Recommended.**

## dynarmic (MD380 firmware)

Software vocoder via JIT-emulated AMBE+2 firmware extracted from a
Tytera MD380.  Available when built from source with the `dynarmic`
feature.  Usable standalone (`backend = "dynarmic"`) or as the decode
half of the neural backend (`decoder_backend = "dynarmic"` under
`[vocoder.neural]`).  **Not enabled in the pre-built `.deb`
artifacts.**  No legal advice offered -- operators are responsible
for the posture in their jurisdiction.

At bridge startup the backend runs ~1 s of synthetic speech plus
trailing silence through encode + decode so the JIT compiles the
voiced paths up front; otherwise the first real call stalls (hundreds
of ms on a Pi 4) and drops USRP frames.

**SIGSEGV on startup** with a backtrace in `oaknut` /
`A32AddressSpace` almost always means `MemoryDenyWriteExecute=yes`
is blocking the JIT's W+X mmap.  See the drop-in in
`docs/INSTALL.md`.

## neural

Tract-loaded ONNX encoder (`backend = "neural"`).  Encode and decode
are independently configured under `[vocoder.neural]`:

- `encoder_backend` (default `neural`): ONNX encoder selected by
  `encoder_model_path`.
- `decoder_backend` (default `neural`): decode path; one of
  `neural`, `dynarmic`, `thumbdv`, or `ambeserver`.

When `decoder_backend = "neural"` (the default), a
`[vocoder.neural.decoder]` sub-section is required:

```toml
[vocoder.neural.decoder]
step = "native_gru"    # native_gru (default) or onnx
split_dir = "..."      # directory with decoder_frame.onnx (+ decoder_step.onnx for onnx step)
weights_dir = "..."    # required for native_gru; bundled GRU weight files
```

The default decoder step (`native_gru`) runs the GRU synthesis loop
in native Rust (hand-written SIMD GEMVs via pulp).  This is the
recommended path for aarch64 (RPi4) deployments.  The `onnx` step runs the full decoder step
through tract.

**FEC and frame loss**: received frames are Golay-corrected (C0
Golay(24,12), C1 Golay(23,12), as mbelib).  A lost frame, a frame
with uncorrectable C0 or more than 3 corrected bit errors, or an
erasure code (b0 120-123) is concealed by repeating the last good
frame at falling gain for up to 3 frames, then muting (mbelib's
limit).

**Special-frame bypass**: AMBE+2 b0 values >= 120 (erasure 120-123,
silence 124-125, tone 126-127) bypass the synthesis network and
output silence.  This prevents vocoder artifacts during DMR hang /
idle frames; tones are not synthesized.  Transitions into and out of
silence, and concealment gain steps, ramp over 5 ms so they don't
click.

No legal advice offered regarding the models.
