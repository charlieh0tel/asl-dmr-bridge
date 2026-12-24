# Releasing

`main` only accepts PRs, rebase-merged, after required CI checks pass.
Rebase-merge rewrites commit SHAs, so tag only after the merge.

1. Branch from up-to-date `main`; fmt, clippy, tests pass.
2. Bump `version` in root `Cargo.toml` `[workspace.package]`.
3. `cargo check -p asl-dmr-bridge` to update `Cargo.lock`.
4. `git commit -m "release: NEW" Cargo.toml Cargo.lock`
5. Optional local build:
   `cargo build --release --workspace --features dynarmic,neural &&
   cargo deb -p asl-dmr-bridge --no-build`
   (adds dynarmic, unlike the published deb, which CI builds with
   default features)
6. Push the branch and open a PR; rebase-merge it once checks pass.
7. `git switch main && git pull --ff-only`, then tag the merged
   release commit and push only that tag:
   `git tag vNEW && git push origin vNEW` -- the tag triggers CI to
   build the .deb and rebuild the APT repo.  Avoid `git push --tags`.

Claude: `/release NEW` automates steps 1-5.
