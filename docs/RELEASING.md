# Releasing `openkinect-rs`

`openkinect-rs` publishes four synchronized crates in topological dependency order:

1. `freenect` (Kinect v1 driver)
2. `freenect2` (Kinect v2 driver)
3. `openkinect` (unified facade, depends on `freenect` and `freenect2`)
4. `openkinect-ffi` (C11/C++20 FFI, depends on `openkinect`)

Cargo `>= 1.90` supports atomic workspace dry-run and ordered multi-crate publishing via `cargo publish --workspace`.

---

## Prerequisites

- **Rust toolchain**: `rustc` / `cargo` `1.90+` recommended (tested on `1.97.1`; `scripts/release.sh` falls back to sequential per-crate publishing with index wait on older Cargo).
- **System libraries** (Linux):
  ```bash
  sudo apt-get install -y libusb-1.0-0-dev libturbojpeg0-dev pkg-config cmake
  ```
- **crates.io token**: logged in via `cargo login` (or `CARGO_REGISTRY_TOKEN` set in your shell).
- **Git remote**: `origin` configured with push access to `main` and tags (note: `scripts/release.sh --execute` refuses remotes ending in `-dev` unless `--allow-dev-remote` is explicitly passed).
- **GitHub CLI** *(optional)*: `gh auth login` (if absent, pushing the `vX.Y.Z` tag automatically creates/updates the GitHub Release via `.github/workflows/release.yml`).

---

## One-Action Release

Once the version bump and `CHANGELOG.md` commit are on `main`:

### 1. Dry-run verification (safe default)

```bash
./scripts/release.sh --dry-run
```

This verifies:
- Clean tracked git working tree (and no untracked files inside `crates/`)
- Exact version alignment across root `Cargo.toml`, all 4 crates, internal path dependency pins, `crates/openkinect-ffi/CMakeLists.txt`, and `CHANGELOG.md`
- Tag `vX.Y.Z` does not already exist on `origin`
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings` and `--all-features`
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features`
- `cargo test --workspace`
- `cargo publish --workspace --dry-run --locked`

### 2. Execute the release

```bash
./scripts/release.sh --execute
```

In a single command, this:
1. Verifies you are on the target branch (defaults to the current branch / `main`, unless `--skip-push`) and not targeting a `-dev` remote URL, then re-runs all preflight checks above
2. Pushes the target branch to `origin`
3. Publishes `freenect`, `freenect2`, `openkinect`, and `openkinect-ffi` to crates.io (`cargo publish --workspace --locked`) — *before* tagging so a publish or auth error never triggers a premature GitHub Release
4. Creates annotated tag `vX.Y.Z` on `HEAD` and pushes `vX.Y.Z` to `origin` (triggering `.github/workflows/release.yml` to build and attach the Linux FFI tarball)
5. Creates or updates the GitHub Release with the exact `## [X.Y.Z]` notes from `CHANGELOG.md`

Optional flags for `--execute`:
- `--skip-push`: create tag locally without pushing to `origin`
- `--skip-publish`: skip crates.io publish (e.g. if publishing from CI instead)
- `--skip-gh-release`: skip `gh release create` (let `.github/workflows/release.yml` create it on tag push)
- `--remote <name>` / `--branch <name>`: override defaults (`origin` / current branch or `main`)
- `--allow-dev-remote`: override the safety guard that blocks `--execute` against remote URLs ending in `-dev`

---

## GitHub Actions Release Workflow (`.github/workflows/release.yml`)

Pushing any `v*` tag automatically triggers `.github/workflows/release.yml`, which:
1. Validates the tag against `Cargo.toml`, `crates/openkinect-ffi/CMakeLists.txt`, and `CHANGELOG.md`
2. Builds and verifies `openkinect-ffi` (`libopenkinect_ffi.so`, `libopenkinect_ffi.a`, CTest, `pkg-config --validate`)
3. Uploads `openkinect-ffi-vX.Y.Z-linux-x86_64.tar.gz` and `SHA256SUMS.txt` to the GitHub Release (idempotently updating if `./scripts/release.sh --execute` already created the release)

It does **not** double-publish to crates.io on tag push. If you prefer publishing to crates.io from CI instead of locally, run `./scripts/release.sh --execute --skip-publish` and then trigger the **Release** workflow manually (`workflow_dispatch`) with `publish_crates: true` (requires a repository `CARGO_REGISTRY_TOKEN` secret).

---

## Preparing Future Releases

For a future `X.Y.Z` release:
1. Update `[workspace.package] version` in `Cargo.toml`
2. Update internal dependency versions in `crates/openkinect/Cargo.toml` (`freenect`, `freenect2`) and `crates/openkinect-ffi/Cargo.toml` (`openkinect`)
3. Update `VERSION X.Y.Z` in `crates/openkinect-ffi/CMakeLists.txt`
4. Run `cargo update --workspace` to refresh `Cargo.lock`
5. Add a `## [X.Y.Z] - YYYY-MM-DD` section to `CHANGELOG.md`
6. Commit, run `./scripts/release.sh --dry-run`, then `./scripts/release.sh --execute`
