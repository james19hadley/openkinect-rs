# Contributing to `openkinect-rs`

Thank you for your interest in contributing to `openkinect-rs`!

## Workspace Structure

- `crates/freenect` — Standalone Kinect v1 driver (`libfreenect` v0.6.4 parity).
- `crates/freenect2` — Standalone Kinect v2 driver (`libfreenect2` v0.2.1 parity).
- `crates/openkinect` — Unified safe facade (`#![forbid(unsafe_code)]`) over `freenect` and `freenect2`.
- `crates/openkinect-ffi` — C11 / C++20 FFI bindings, CMakeLists, and `pkg-config` templates.

## Engineering Standards

- **No `unsafe` outside FFI / OS USB shims:** All math, parsing, unpacking, calibration, registration, JPEG, sync, and facade modules enforce `#![forbid(unsafe_code)]`. Binary wire payloads must be parsed via explicit `from_le_bytes` / slice operations (never raw struct pointer casts).
- **Zero per-frame heap allocations on 30 FPS hot paths:** Reuse caller-provided or pre-allocated scratch buffers.
- **Typed errors only:** Workspace lints deny `unwrap_used`, `expect_used`, `panic`, `todo`, and `unimplemented` in library code. Use typed `thiserror` error enums.
- **Standalone single-sensor builds:** Changes to `openkinect` and `openkinect-ffi` must continue compiling and passing tests with `--no-default-features`, `--features v1,nusb`, `--features v2,nusb,wgpu`, etc.

## Local Verification Checklist

Before opening a pull request, run:

```bash
# Formatting
cargo fmt --all -- --check

# Clippy across default and all-features (and any feature subsets you touched)
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings

# Offline test suite (set OPENKINECT_REQUIRE_GPU=1 to require wgpu shader tests)
cargo test --workspace
cargo test --workspace --no-default-features
OPENKINECT_REQUIRE_GPU=1 cargo test --workspace --all-features

# Rustdoc
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
```

### FFI C11 / C++20 CMake & Sanitizers

```bash
cmake -S crates/openkinect-ffi -B build-ffi \
  -DOPENKINECT_FFI_RELEASE=ON \
  -DOPENKINECT_FFI_BUILD_TESTS=ON
cmake --build build-ffi --parallel
ctest --test-dir build-ffi --output-on-failure
pkg-config --validate build-ffi/openkinect-ffi.pc
```

### Miri (for `unsafe` USB / FFI changes)

```bash
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-strict-provenance" \
  cargo +nightly miri test -p openkinect-ffi --no-default-features --test ffi_smoke -- --skip c_and_cpp20
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-strict-provenance" \
  cargo +nightly miri test -p freenect --no-default-features --features nusb --lib usb::nusb_iso
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-strict-provenance" \
  cargo +nightly miri test -p freenect2 --no-default-features --features nusb --lib usb::nusb_iso
```

## Optional Differential C / C++ Oracle Tests

`crates/freenect/tests/c_parity.rs` and `crates/freenect2/tests/cpp_parity.rs` automatically skip when upstream C/C++ checkouts are absent. To run the full differential oracle suites locally:

1. Clone `OpenKinect/libfreenect` (`v0.6.4`) into `reference/libfreenect/`.
2. Clone `OpenKinect/libfreenect2` (`v0.2.1`) into `reference/libfreenect2/` and build it into `reference/build-libfreenect2/` (with `libturbojpeg` development headers installed).
3. Run:
   ```bash
   cargo test --release -p freenect --all-features --test c_parity
   cargo test --release -p freenect2 --all-features --test cpp_parity
   ```

The `reference/` directory is gitignored.

## Hardware Compatibility Reports

Live hardware reports on untested configurations (Kinect v1 Model `1473`, K4W v1 `045e:02bf`, Kinect v2 Preview `045e:02d8`, AMD/Intel Vulkan GPUs, macOS/Windows `rusb` runs) are especially welcome — please use the **Hardware Compatibility Report** issue template.
