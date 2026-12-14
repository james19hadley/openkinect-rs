# openkinect-rs

[![CI](https://github.com/james19hadley/openkinect-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/james19hadley/openkinect-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/openkinect.svg)](https://crates.io/crates/openkinect)
[![docs.rs](https://docs.rs/openkinect/badge.svg)](https://docs.rs/openkinect)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![MSRV: 1.88](https://img.shields.io/badge/rustc-1.88%2B-orange.svg)](Cargo.toml)

High-performance Rust drivers for **Kinect v1** (`OpenKinect/libfreenect` v0.6.4) and **Kinect v2** (`OpenKinect/libfreenect2` v0.2.1), plus a unified zero-copy facade (`openkinect`) and C11/C++20 FFI (`openkinect-ffi`).

- **Zero per-frame heap allocations** on 30 FPS hot paths.
- **Exact/sub-micron differential parity** verified against upstream C `libfreenect` and C++ `libfreenect2`.
- **`#![forbid(unsafe_code)]`** across all math, unpacking, calibration, Time-of-Flight, registration, JPEG, sync, and facade modules (minimal `unsafe` strictly isolated to USB FFI/ioctl shims and the C-ABI crate, verified under Miri Stacked & Tree Borrows + ASan/UBSan).
- **Standalone single-sensor crates** — depend only on `freenect` (v1) or `freenect2` (v2) with zero cross-generation bloat.

## Crates

| Crate | Role | Key Capabilities |
|---|---|---|
| [`freenect`](crates/freenect) | Standalone Kinect v1 driver | 11-bit/10-bit/packed/MM/Registered depth, Bayer/RGB/UYVY/IR video, LED/tilt/accel, `Registration`, `rusb` + pure-Rust `nusb` (Linux `usbdevfs` iso) |
| [`freenect2`](crates/freenect2) | Standalone Kinect v2 driver | Firmware protocol, `P0` & lens calibration, SIMD CPU ToF + `KdeDepthPacketProcessor` (`>4.5 m`) + optional `wgpu` WGSL GPU ToF (`WgpuDepthPacketProcessor` with double-buffered pipelining) & GPU registration (`WgpuRegistration` with fused single-submission ToF+Registration), `SyncMultiFrameReceiver`, `zune-jpeg` 1080p RGB, CPU `Registration`, async workers, `rusb` + `nusb` |
| [`openkinect`](crates/openkinect) | Unified multi-generation facade | `#![forbid(unsafe_code)]`, object-safe `dyn DepthSource`, shared monotonic timestamps (`host_monotonic_ns`), `DepthComputeMode::{Cpu, Wgpu, Kde, Auto}`, `open_source_by_serial`, decoupled async v2 undistortion & depth-to-RGB registration, `MockDepthSource` |
| [`openkinect-ffi`](crates/openkinect-ffi) | C11 / C++20 FFI | Zero-copy `cdylib`/`staticlib`/`rlib` C-ABI wrapper (`include/openkinect.h`, RAII `include/openkinect.hpp`), out-of-tree CMake & `pkg-config` integration |

## Using Only Kinect v1 or Only Kinect v2

You never have to pull in both sensor generations, `wgpu`, or `libusb` when you only need one sensor:

### Option 1: Standalone driver crates (minimal dependency tree)

```toml
# Kinect v1 only (zero dependency on freenect2, wgpu, or zune-jpeg)
[dependencies]
freenect = "0.1"
# Or pure-Rust Linux USB with zero libusb linkage:
# freenect = { version = "0.1", default-features = false, features = ["nusb"] }
```

```toml
# Kinect v2 only (zero dependency on freenect)
[dependencies]
freenect2 = "0.1"
# Or pure-Rust Linux USB + WGSL GPU compute:
# freenect2 = { version = "0.1", default-features = false, features = ["nusb", "wgpu"] }
```

### Option 2: Unified `openkinect` facade (selective feature flags)

```toml
# Unified API, Kinect v1 only
openkinect = { version = "0.1", default-features = false, features = ["v1", "rusb"] }

# Unified API, Kinect v2 only (pure-Rust Linux USB + GPU compute)
openkinect = { version = "0.1", default-features = false, features = ["v2", "nusb", "wgpu"] }

# Unified API, both Kinect v1 + v2 (default rusb + optional wgpu)
openkinect = { version = "0.1", features = ["wgpu"] }
```

### Option 3: C11 / C++20 FFI (`openkinect-ffi` via CMake)

```bash
# Kinect v1 only (pure-Rust Linux USB)
cmake -S crates/openkinect-ffi -B build-v1 \
  -DOPENKINECT_FFI_NO_DEFAULT_FEATURES=ON \
  -DOPENKINECT_FFI_FEATURES="v1,nusb"

# Kinect v2 only (pure-Rust Linux USB + WGSL GPU)
cmake -S crates/openkinect-ffi -B build-v2 \
  -DOPENKINECT_FFI_NO_DEFAULT_FEATURES=ON \
  -DOPENKINECT_FFI_FEATURES="v2,nusb,wgpu"
```

## Feature Flags

### `freenect`
- `rusb` *(default)*: `libusb` transport via `rusb` (cross-platform bulk & isochronous).
- `nusb`: Pure-Rust USB via `nusb` + Linux `usbdevfs` ioctls (zero `libusb` linkage).

### `freenect2`
- `rusb` *(default)*: `libusb` transport via `rusb`.
- `nusb`: Pure-Rust USB via `nusb` + Linux `usbdevfs` ioctls (zero `libusb` linkage).
- `wgpu`: Optional WGSL compute-shader ToF depth (`WgpuDepthPacketProcessor`) and GPU registration (`WgpuRegistration`).

### `openkinect` & `openkinect-ffi`
- `default = ["v1", "v2", "rusb"]`
- `v1`: Enable Kinect v1 (`freenect`) backend and `V1KinectSource`.
- `v2`: Enable Kinect v2 (`freenect2`) backend and `V2KinectSource`.
- `rusb`: Enable `UsbDriverBackend::Rusb` across enabled generations.
- `nusb`: Enable `UsbDriverBackend::Nusb` across enabled generations.
- `wgpu`: Enable `DepthComputeMode::Wgpu` and GPU path for `DepthComputeMode::Auto`.

## Platform & Hardware Support

| Hardware / Platform | Status | Notes |
|---|---|---|
| Kinect v1 Model `1414` (`045e:02ae`) on Linux `x86_64` | Hardware-verified | 30 FPS depth + RGB, LED/tilt/accel, `rusb` & `nusb` |
| Kinect v2 (`045e:02c4`, fw `4.0.3917.0`) on Linux `x86_64` | Hardware-verified | 30 FPS CPU/WGPU ToF + 1080p RGB + Registration, `rusb` & `nusb` |
| Dual Kinect v1 + v2 simultaneous on Linux `x86_64` | Hardware-verified | Locked 30 FPS registered depth + color (both CPU & WGPU) |
| NVIDIA Vulkan (`wgpu`) | Hardware-verified | GTX 1050 (510 FPS ToF) & T500 |
| Mesa `llvmpipe` Vulkan (`wgpu`) | CI-verified | Runs full WGSL compute & registration test suite in CI |
| Kinect v1 Model `1473` / K4W (`045e:02bf`) / Kinect v2 Preview (`045e:02d8`) | Compile-tested | Hardware reports welcome (see Issue Templates) |
| AMD / Intel Vulkan, macOS & Windows (`rusb`) | Compile-tested in CI | Live USB hardware reports welcome |
| Kinect v1 audio streaming (`audio.c`) | Out of scope | Audio interface opened for K4W/1473 firmware & alt-motor control only |

> **Platform note (`--features nusb`):** `nusb` 0.2 does not yet expose cross-platform isochronous endpoints. On **Linux**, `freenect` and `freenect2` stream isochronous depth/IR directly via pure-Rust `rustix` `usbdevfs` ioctls with zero C dependencies. On **macOS and Windows**, bulk/control works with `nusb`, while camera/IR isochronous streaming returns `UsbError::NotSupported` under `nusb` — use the default `rusb` backend on non-Linux hosts.

## Linux Setup (udev Rules & `usbfs_memory_mb`)

Install the shipped udev rules so non-root users can access Kinect v1 and v2 devices:

```bash
sudo cp udev/51-kinect.rules udev/90-kinect2.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Unplug and replug the sensors after reloading udev rules.

For sustained 30 FPS USB 3.0 Kinect v2 isochronous transfers (or dual v1+v2 capture), increase Linux's USBFS kernel buffer limit from the 16 MiB default to at least 128 MiB:

```bash
# Runtime (until reboot)
echo 128 | sudo tee /sys/module/usbcore/parameters/usbfs_memory_mb

# Persistent across reboots
echo 'options usbcore usbfs_memory_mb=128' | sudo tee /etc/modprobe.d/usbcore-usbfs.conf
```

## Building & Testing

```bash
cargo check --workspace
cargo test --workspace
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

- **Headless `wgpu` tests:** `wgpu` unit tests skip cleanly when no GPU/Vulkan adapter is present unless `OPENKINECT_REQUIRE_GPU=1` is set (CI installs `mesa-vulkan-drivers` and runs with `OPENKINECT_REQUIRE_GPU=1`).
- **Zero-`libusb` pure-Rust Linux build:**
  ```bash
  cargo test -p openkinect --no-default-features --features v1,v2,nusb,wgpu
  ```
- **C11 / C++20 FFI build, CTest & `pkg-config`:**
  ```bash
  cmake -S crates/openkinect-ffi -B build-ffi -DOPENKINECT_FFI_RELEASE=ON -DOPENKINECT_FFI_BUILD_TESTS=ON
  cmake --build build-ffi --parallel
  ctest --test-dir build-ffi --output-on-failure
  pkg-config --validate build-ffi/openkinect-ffi.pc
  # Headers: crates/openkinect-ffi/include/{openkinect.h, openkinect.hpp}
  ```
- See [CONTRIBUTING.md](CONTRIBUTING.md) for Miri, ASan/UBSan, and optional upstream C/C++ differential oracle tests (`c_parity` / `cpp_parity`).

## Live Hardware Smoke Examples

Run with `--release` for full 30 FPS throughput (and optionally `RUSTFLAGS="-C target-cpu=native"` for AVX2/FMA CPU builds):

```bash
# Kinect v1 (freenect): LEDs, tilt/accel, 30 FPS depth + RGB
cargo run --release -p freenect --example smoke_v1
cargo run --release -p freenect --no-default-features --features nusb --example smoke_v1 -- --nusb

# Kinect v2 (freenect2): ToF depth + 1080p RGB + Registration::apply
cargo run --release -p freenect2 --example smoke_capture -- --frames 150
cargo run --release -p freenect2 --no-default-features --features nusb,wgpu --example smoke_capture -- --nusb --wgpu --frames 150
cargo run --release -p freenect2 --example smoke_capture -- --kde --frames 90

# Dual Kinect v1 + v2 simultaneous capture via unified openkinect facade
cargo run --release -p openkinect --all-features --example smoke_dual -- --auto --registered-v1 --registered-v2 --seconds 10
cargo run --release -p openkinect --no-default-features --features v1,v2,nusb,wgpu --example smoke_dual -- --nusb --auto --registered-v1 --registered-v2 --seconds 10
```

Supported `smoke_dual` flags: `--rusb`, `--nusb`, `--wgpu`, `--kde`, `--auto`, `--registered-v1`, `--undistort-v2`, `--registered-v2`, `--seconds <N>`.

## Benchmarks

Measured on Linux (`Ubuntu 24.04 x86_64`, Intel Core i5-7500T 4c/4t @ 2.70 GHz, NVIDIA GeForce GTX 1050 Vulkan, Kinect v1 Model `1414` + Kinect v2 `045e:02c4`):

### Simultaneous Dual-Sensor Live Capture (`openkinect` v1 + v2, Registered Depth + Color, 10s)

With fused L1/L2 band-streaming SIMD ToF, vectorized Bayer/UYVY/registration, and decoupled lock-free triple-buffered v2 registration, **even CPU-only dual capture locks to ~30 FPS on a 4-core i5-7500T**:

| Config (`--registered-v1 --registered-v2`) | Steady FPS (`v1d / v1c / v2d / v2c`) | CPU Usage (of 400%) | RSS | Notes |
|---|---:|---:|---:|---|
| `rusb + wgpu` (GPU ToF) | `30.30 / 30.20 / 29.90 / 29.00` | `96.6%` | `337 MiB` | GTX 1050 Vulkan, 0 errors |
| `nusb + wgpu` (GPU ToF) | `29.90 / 29.90 / 29.90 / 29.10` | `100.8%` | `308 MiB` | Pure-Rust `nusb` + `usbdevfs` iso |
| `rusb + cpu` (`target-cpu=native` AVX2) | `30.19 / 30.19 / 29.89 / 28.99` | `157.4%` | `134 MiB` | Zero GPU required |
| `rusb + cpu` (portable SSE2 release) | `30.30 / 30.10 / 29.80 / 29.10` | `200.0%` | `134 MiB` | Default `cargo build --release` |

### Single-Sensor Kinect v2 Live Capture vs Upstream C++ `libfreenect2` (`Protonect`)

| Implementation | Depth FPS | RGB FPS | Notes |
|---|---:|---:|---|
| Rust `freenect2` (`rusb + wgpu`, 150f) | `29.73` | `28.58` | `0` skipped, `0` seq gaps |
| Rust `freenect2` (`nusb + wgpu`, 150f) | `28.68` | `26.89` | Pure-Rust `nusb`, `0` skipped |
| Rust `freenect2` (`rusb + cpu`, 150f) | `29.60` | `28.28` | **~4.9× faster** than C++ `Protonect cpu` |
| Rust `freenect2` (`nusb + cpu`, 150f) | `28.34` | `25.92` | Pure-Rust `nusb`, `0` errors |
| Rust `freenect2` (`rusb + kde`, 90f) | `15.97` | `25.91` | `>4.5 m` 3-frequency KDE unwrapping (`30.9 FPS` offline) |
| C++ `Protonect cpu -noviewer` | `6.00` | `6.00` (synced) | `148.7%` CPU, `102.5 MiB` RSS |
| C++ `Protonect cl -noviewer` | `30.13` | `30.13` | `88.6%` CPU, `204.0 MiB` RSS |

### Offline Kernel Throughput (i5-7500T / GTX 1050)

| Kernel | Latency | Throughput | Notes |
|---|---:|---:|---|
| `freenect2` CPU ToF (`default` SSE2, full filters) | `8.46–9.92 ms` | `101–118 FPS` | `0.000` IR diff, `<= 4.2e-5 mm` depth RMSE vs C++ |
| `freenect2` CPU ToF (`target-cpu=native` AVX2) | `5.88 ms` | `170.1 FPS` | Zero heap allocations |
| `freenect2` GPU ToF (`WgpuDepthPacketProcessor`, sync) | `1.96 ms` | `510.6 FPS` | GTX 1050 Vulkan; double-buffered `submit_and_collect` & GPU-resident `WgpuRegistration` also available |
| `freenect2` CPU KDE ToF (`>4.5 m`) | `32.3 ms` | `30.9 FPS` | 3-frequency KDE phase unwrapping |
| `freenect2` CPU `Registration::apply` (filtered / unfiltered) | `3.66 / 1.32 ms` | `273 / 758 FPS` | Exact `0` BGRX byte diffs vs C++ |
| `freenect2` 1080p JPEG decode (`zune-jpeg`, real frame) | `10.55 ms` | `94.8 FPS` | Real Kinect v2 1080p YUV422 DRI JPEG |
| `freenect` v1 MM LUT + `Registration` | — | exact | `0` `u16` / byte diffs vs C `libfreenect` |

## License

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).

See [NOTICE](NOTICE) for copyright and upstream OpenKinect (`libfreenect` / `libfreenect2`) attribution.
