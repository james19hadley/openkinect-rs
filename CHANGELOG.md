# Changelog

All notable changes to `openkinect-rs` (`freenect`, `freenect2`, `openkinect`, `openkinect-ffi`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-28

### Fixed
- `freenect2` (`--features turbojpeg`, `libjpeg-turbo 2.1.5` on Ubuntu): moved pooled `turbojpeg::Decompressor` handles to `thread_local!`, discarded errored handles instead of recycling them into the pool (preventing handle poisoning after corrupt JPEGs while preserving zero-allocation steady-state), and mapped headerless `0×0` `read_header` dimensions to `Freenect2Error::JpegDecode` for parity with `zune-jpeg` and `libjpeg-turbo 3.x`.
- Resolved Rust `1.101`/`1.102` Clippy lints (`as_chunks`, `f32::midpoint`, `assert_is_empty`, `items_after_test_module`) across `freenect2` and `openkinect`.
- Disabled GCC 15 implicit FMA contraction (`-ffp-contract=off`) in differential C++ oracle builds.

### Added
- Counting-allocator steady-state `zero_alloc` enforcement integration tests across `freenect`, `freenect2`, and `openkinect` (run in both debug and `--release` in CI).
- Automated Linux `Differential C/C++ Oracles` CI job (`OPENKINECT_REQUIRE_ORACLES=1`, running `c_parity` 4/4 + `cpp_parity` `wgpu` 20/20 + `turbojpeg,wgpu` 20/20).
- Expanded adversarial parser/DRI-JPEG/lifecycle/FFI fuzz & edge-case test suites (`90.38%` non-hardware line coverage across the workspace).

## [0.2.0] - 2026-12-28

### Added
- **End-to-end RGBA8 color output** across the Kinect v2 stack:
  - `freenect2`: `RgbOutputFormat`, `decode_rgb_jpeg_into_format`, `decode_rgb_jpeg_rgba_into`, and `active_jpeg_backend`
  - `openkinect`: `ColorFormat::{Bgrx32, Rgba8}`, `DepthSourceOptions::v2_color_format`, and `ColorPixels::Rgba8`
  - `openkinect-ffi`: `OK_COLOR_RGBA8` C/C++20 constant, `OkOptions::v2_color_format` (zero ABI size/offset change), and zero-copy RGBA8 frame views
  - `openkinect` `smoke_dual` example `--rgba8` flag
- **Optional `turbojpeg` feature** (`freenect2`, `openkinect`, `openkinect-ffi`): links system `libturbojpeg` (`>= 2.0`, via `turbojpeg 0.5.4` + `pkg-config`) for single-threaded SIMD 1080p JPEG decoding directly into `BGRX` or `RGBA8` without requiring it in default features (keeps `zune-jpeg` pure-Rust default).
- **GPU-resident & fused `wgpu` registration APIs (`WgpuRegistration`)**:
  - Single-submission fused ToF + undistortion (`process_tof_and_undistort`) and fused ToF + Color-Depth Map (`process_tof_and_color_depth_map`) eliminating intermediate CPU depth readbacks and per-frame 8.29 MiB RGB uploads.
  - `WgpuDepthOutputMode`, `DepthFrameSwap`, and `ColorFrameSwap` zero-copy swap handoffs.
- **Linux `usbfs mmap` zero-copy isochronous transport** in `freenect` (`--features nusb`) for lower kernel copy overhead on Linux USBFS transfers.
- **Persistent `ZeroSpinPool`** in `freenect2` replacing per-frame thread wake/spin overhead and removing the unused `rayon-core` dependency (verified under Miri Stacked & Tree Borrows + strict provenance).
- **One-action release tooling & CI packaging**:
  - `scripts/release.sh` (`--dry-run` default and `--execute` one-action release), `.github/workflows/release.yml` (Linux FFI tarball + SHA256SUMS + GitHub Release), and `docs/RELEASING.md`.
  - `docs/BENCHMARKS.md` with apples-to-apples offline and live benchmarks against upstream C `libfreenect` v0.7.5 (protocol-compatible with v0.6.4+) and C++ `libfreenect2` v0.2.1.

### Breaking Changes (Migration from 0.1.x)
- `openkinect::DepthSourceOptions` gained a public `v2_color_format: ColorFormat` field (defaults to `ColorFormat::Bgrx32`). Code constructing `DepthSourceOptions` with struct literal syntax should include `..Default::default()` or specify `v2_color_format`.
- `openkinect::ColorPixels` gained a new `ColorPixels::Rgba8(&[u8])` variant; exhaustive `match` arms over `ColorPixels` should handle `ColorPixels::Rgba8`.

### Changed
- **Major performance improvements vs upstream C `libfreenect` & C++ `libfreenect2`** (measured on `i5-7500T` + `GTX 1050`, portable `--release`, see `docs/BENCHMARKS.md`):
  - `freenect`: branchless compact registration (`1.89×`), register-tiled Bayer GRBG demosaicing (`2.72×`), `2.05×` faster `map_rgb_to_depth`, `6.03×` faster `apply_packed_to_mm`, LUT AVX-512 guard, callback mute optimization, and Linux `nusb` + `usbfs mmap` live capture using **`1.91×` less CPU** (`18.5%` vs `35.3%`).
  - `freenect2` CPU ToF & KDE: explicit runtime SIMD (`pulp` with x86-v4 / AVX2 / SSE2 dispatch) reaching **`3.11 ms` / `321 FPS` (`41.7×` faster than C++ `libfreenect2` CPU ToF)** with `0` IR diff and `2.12e-5 mm` depth RMSE, Fourier-domain CPU KDE (`11.35 ms` / `88 FPS`), sparse CPU registration (`2.94×` faster filtered without bigdepth), and AVX2 RGB swizzle/pack paths.
  - `freenect2` WGPU ToF & Registration: 2-pass row-coalesced WGSL pipeline with bit-exact 0-ULP interleaved 1.5 MiB `u16` trig LUT (`1.43 ms` / `700 FPS`, **`1.16×` faster than OpenCL** and **`1.61×` faster than OpenGL** with `~20,000×` lower depth RMSE), plus fused single-submission GPU ToF + Color-Depth Map gather (`2.34 ms`, **`3.57×` faster end-to-end** than OpenCL + CPU registration).
  - `freenect2` & `openkinect`: zero-copy `SyncMultiFrameReceiver` buffer swaps, mailbox handoff, and optimized Linux USB pools cutting v2 USB thread CPU **`5.4×`** (`2.9%` vs `15.7%`) and running **simultaneous registered dual Kinect v1+v2 capture at `62.1%` total CPU** (`smoke_dual nusb+wgpu+turbojpeg`).
- **Internal modular refactoring** (zero public API breakage):
  - Split `freenect2` monolithic `tof_cpu.rs` and `tof_kde.rs` into focused submodules (`tof_cpu/{band,filter1,filter2,simd_math,stage1,stage2,tables,tests}.rs`, `tof_kde/{fourier,kernel,stage2,tables,tests}.rs`).
  - Extracted standalone WGSL shader files under `crates/freenect2/src/tof_wgpu/shaders/*.wgsl` and `crates/freenect2/src/registration_wgpu/shaders/*.wgsl`, splitting `tof_wgpu` and `registration_wgpu` into focused submodules.
  - Split `freenect::usb::device`, `freenect2::usb::device`, and `openkinect-ffi` into clean, focused submodules.
- **CI improvements**: added `libturbojpeg0-dev` to Linux CI jobs, expanded `turbojpeg` feature matrix coverage, added `freenect2` `pool::` Miri Stacked/Tree Borrows checks, and added a `package-dry-run` job (`cargo publish --workspace --dry-run --locked`).

### Fixed
- Restored exact CPU and WGPU ToF parity against the C++ `libfreenect2` reference oracle across real sensor dumps (`0` IR diff, `<= 1e-4` depth error) and single-threaded CDM gather correctness.
- Fixed `openkinect` / `openkinect-ffi` poll wakeups and zero-copy buffer swap edge cases.
- Fixed Clippy lints for Rust 1.97+ / 1.100 (`as_chunks`, `assert_ne!`).

## [0.1.1] - 2026-12-14

### Changed
- Standardized workspace licensing to **Apache-2.0** (`LICENSE` + `NOTICE`) for full legal alignment with upstream `OpenKinect/libfreenect` and `OpenKinect/libfreenect2`, including per-crate `LICENSE` and `NOTICE` packaging and clean GitHub license detection.
- Updated `openkinect-ffi` CMake / `pkg-config` version to `0.1.1`.

## [0.1.0] - 2026-12-11

### Added
- **`freenect` (Kinect v1 driver):**
  - Complete Kinect v1 protocol, packet assembler, 11-bit/10-bit/packed/millimeter/registered depth unpacking, Bayer GRBG / UYVY / IR8 / IR10 video decoders, zero-plane millimeter LUT, and depth-to-RGB `Registration`.
  - Motor tilt, accelerometer, LED, exposure/IR brightness, and firmware control over both `rusb` (cross-platform) and pure-Rust `nusb` (Linux `usbdevfs` isochronous streaming).
  - Exact byte/`u16` differential parity against upstream C `libfreenect` v0.6.4.
- **`freenect2` (Kinect v2 driver):**
  - Complete Kinect v2 USB 3.0 command protocol, `P0` phase tables, IR/color lens calibration, depth & RGB stream parsers, and `SyncMultiFrameReceiver`.
  - Fused L1/L2 band-streaming SIMD `CpuDepthPacketProcessor`, 3-frequency `KdeDepthPacketProcessor` (`>4.5 m` phase unwrapping), and `zune-jpeg` 1080p RGB decoding.
  - Optional `wgpu` WGSL compute backend (`WgpuDepthPacketProcessor` with double-buffered pipelined readback and `WgpuRegistration` with fused single-submission GPU ToF + registration).
  - Cross-platform `rusb` and zero-`libusb` Linux `nusb` + `usbdevfs` isochronous transport.
  - Differential parity against upstream C++ `libfreenect2` v0.2.1.
- **`openkinect` (unified facade):**
  - `#![forbid(unsafe_code)]` object-safe `dyn DepthSource` over Kinect v1 and v2 with selectable `v1` / `v2` / `rusb` / `nusb` / `wgpu` feature flags.
  - Shared host monotonic timestamps (`host_monotonic_ns`), `DepthComputeMode::{Cpu, Wgpu, Kde, Auto}`, decoupled lock-free triple-buffered v2 registration, vectorized color/depth/XYZ conversion kernels, and offline `MockDepthSource`.
- **`openkinect-ffi` (C11 / C++20 FFI):**
  - Zero-copy C11 header (`include/openkinect.h`), RAII C++20 header (`include/openkinect.hpp`), `cdylib`/`staticlib`/`rlib` artifacts, out-of-tree CMake integration, and `pkg-config` files.
  - Verified under Miri (Stacked & Tree Borrows, strict provenance) and GCC/Clang ASan+UBSan.
- **Linux udev rules:** `udev/51-kinect.rules` and `udev/90-kinect2.rules`.
