# Installation notes

Tagged releases publish amd64 + arm64 `.deb` artifacts under
[GitHub releases](https://github.com/charlieh0tel/asl-dmr-bridge/releases).

## Local build

The deb ships binaries from several workspace crates, so build the
whole workspace first; `cargo deb -p asl-dmr-bridge` alone rebuilds
only the bridge and packages whatever stale `ambeserver` / `ambe-tool`
/ `usrp-tool` binaries are in `target/release`:

```
cargo build --release --workspace
cargo deb -p asl-dmr-bridge --no-build
```

Add `--features asl-dmr-bridge/dynarmic` to the `cargo build` for the
dynarmic backend (see below).

## What's package-specific

The bridge unit stays dormant via `ConditionPathExists` until
`/etc/asl-dmr-bridge/config.toml` exists.  Copy
`/usr/share/doc/asl-dmr-bridge/examples/config.example.toml` and
edit; every field is documented inline.

The unit runs under `DynamicUser=yes`, so it can't read root-owned
files in `/etc/`.  Put secrets in `/etc/default/asl-dmr-bridge`
(mode 0600) -- systemd sources it as PID 1 before fork:

```
BRANDMEISTER_PASSWORD=...
BRANDMEISTER_API_KEY=...
```

The bridge unit and the subscriber-refresh timer are enabled on first
install; an admin's `systemctl disable` survives upgrades.
`ambeserver.service` is never enabled by the package: set `SERIAL` in
`/etc/default/ambeserver`, then `systemctl enable --now ambeserver`.

Both units retry failed starts forever (bridge every 10 s, ambeserver
every 5 s), so an unattended node recovers from missing hardware or
network on its own.  They stop at once on errors a restart can't fix:
a usage error (exit 2, e.g. `SERIAL` unset) or, for the bridge, a
config-file error (exit 78, `EX_CONFIG`).  After fixing the cause,
`systemctl restart` the unit.

Three ONNX encoder models ship under `/usr/share/asl-dmr-bridge/models/`:
`encoder-aug66-ss-e020-2026-07-07.onnx` (the one `config.example.toml`
uses), plus the older `encoder-aug63-prior-2026-06-30.onnx` and
`encoder-aug58-linear-scratch-2026-06-14.onnx` for rollback.
Switching is a config-edit + restart.

Three neural decoder weight bundles also ship (for `decoder_backend =
"neural"`, the default): `decoder-h128-v8-weights/` (the one
`config.example.toml` uses), plus `decoder-h128-v6-weights/` and
`decoder-h128-v5-weights/` for rollback.  Each directory contains
`decoder_frame.onnx`, `decoder_step.onnx`, the GRU weight `.bin` files,
and `meta.json`.

With `backend = "neural"`, the neural decoder needs a
`[vocoder.neural.decoder]` section:

```toml
[vocoder.neural.decoder]
step = "native_gru"
split_dir = "/usr/share/asl-dmr-bridge/models/decoder-h128-v8-weights"
weights_dir = "/usr/share/asl-dmr-bridge/models/decoder-h128-v8-weights"
```

The `step = "native_gru"` kernel (default) runs the GRU in native Rust and
is the recommended path on aarch64.  It needs no W+X memory, so it runs
under the shipped unit as-is.  Rollback: change both paths to an older
bundle.

## dynarmic backend: source build + W+X drop-in required

The pre-built `.deb` does not include the `dynarmic` backend
(`backend = "dynarmic"` or `encoder_backend`/`decoder_backend =
"dynarmic"`); build from source with `--features dynarmic` (see
[Local build](#local-build)); selecting it in a build without the
feature is a config error (exit 78).  It also requires write+execute memory
mappings for its JIT code cache.  The shipped unit has
`MemoryDenyWriteExecute=yes`, which blocks this (the bridge dies with
SIGSEGV at startup).  A ready-made drop-in ships at:

```
/usr/share/doc/asl-dmr-bridge/examples/allow-wx.conf
```

Install it and reload:

```
sudo mkdir -p /etc/systemd/system/asl-dmr-bridge.service.d
sudo cp /usr/share/doc/asl-dmr-bridge/examples/allow-wx.conf \
        /etc/systemd/system/asl-dmr-bridge.service.d/
sudo systemctl daemon-reload
```

Not needed for `thumbdv`, `ambeserver`, or `decoder_backend = "neural"`.
