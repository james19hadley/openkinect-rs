# openkinect-rs

[![CI](https://github.com/james19hadley/openkinect-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/james19hadley/openkinect-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/openkinect.svg)](https://crates.io/crates/openkinect)
[![docs.rs](https://docs.rs/openkinect/badge.svg)](https://docs.rs/openkinect)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![MSRV: 1.88+](https://img.shields.io/badge/rustc-1.88%2B-orange.svg)](Cargo.toml)

Pure-Rust drivers for **Kinect v1** (`OpenKinect/libfreenect` v0.6.4) and **Kinect v2** (`OpenKinect/libfreenect2` v0.2.1), plus a unified zero-copy facade (`openkinect`) and C11/C++20 FFI (`openkinect-ffi`).

Licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) for upstream OpenKinect attribution). Requires Rust **1.88+** (Edition 2024).

## Crates

| Crate | Role | Key Capabilities |
|---|---|---|
| `freenect` | Standalone Kinect v1 driver | 11-bit/10-bit/packed/MM/Registered depth, Bayer/RGB/UYVY/IR video, LED/tilt/accel, branchless `Registration` & `map_rgb_to_depth`, `rusb` + pure-Rust `nusb` (Linux `usbdevfs` + `usbfs mmap` zero-copy iso) |
| `freenect2` | Standalone Kinect v2 driver | Firmware protocol, `P0` & lens calibration, runtime SIMD (`pulp`) CPU ToF + zero-spin persistent worker pool + Fourier `KdeDepthPacketProcessor` (`>4.5 m`) + optional `wgpu` 2-pass WGSL GPU ToF (`WgpuDepthPacketProcessor`) & GPU-resident/fused `WgpuRegistration`, zero-copy `SyncMultiFrameReceiver`, `zune-jpeg` + optional `turbojpeg` 1080p RGB (`Bgrx32`/`Rgba8`), sparse CPU `Registration`, async workers, `rusb` + `nusb` |
| `openkinect` | Unified multi-generation facade | `#![forbid(unsafe_code)]`, object-safe `dyn DepthSource`, shared monotonic timestamps (`host_monotonic_ns`), `DepthComputeMode::{Cpu, Wgpu, Kde, Auto}`, `ColorFormat::{Bgrx32, Rgba8}` (`DepthSourceOptions::v2_color_format`, `ColorPixels::Rgba8`), `open_source_by_serial`, decoupled zero-copy async v2 undistortion & depth-to-RGB registration, `MockDepthSource` |
| `openkinect-ffi` | C11 / C++20 FFI | Zero-copy `cdylib`/`staticlib`/`rlib` C-ABI wrapper (`include/openkinect.h`, RAII `include/openkinect.hpp`, `OK_COLOR_RGBA8`), out-of-tree CMake & `pkg-config` integration |

## Using Only Kinect v1 or Only Kinect v2

You never have to pull in both sensors, `wgpu`, or `libusb` if you only need one sensor generation:

### Option 1: Standalone driver crates (minimal dependency tree)

```toml
# Kinect v1 only (zero dependency on freenect2, wgpu, or zune-jpeg)
[dependencies]
freenect = "0.2"
# Or pure-Rust Linux USB with zero libusb linkage:
# freenect = { version = "0.2", default-features = false, features = ["nusb"] }
```

```toml
# Kinect v2 only (zero dependency on freenect)
[dependencies]
freenect2 = "0.2"
# Or pure-Rust Linux USB + WGSL GPU compute + system libturbojpeg:
# freenect2 = { version = "0.2", default-features = false, features = ["nusb", "wgpu", "turbojpeg"] }
```

### Option 2: Unified `openkinect` facade (selective feature flags)

```toml
# Unified API, Kinect v1 only
openkinect = { version = "0.2", default-features = false, features = ["v1", "rusb"] }

# Unified API, Kinect v2 only (pure-Rust Linux USB + GPU compute + optional turbojpeg)
openkinect = { version = "0.2", default-features = false, features = ["v2", "nusb", "wgpu", "turbojpeg"] }

# Unified API, both Kinect v1 + v2 (default rusb + optional wgpu)
openkinect = { version = "0.2", features = ["wgpu"] }
```

### Option 3: C11 / C++20 FFI (`openkinect-ffi` via CMake)

```bash
# Kinect v1 only (pure-Rust Linux USB)
cmake -S crates/openkinect-ffi -B build-v1 \
  -DOPENKINECT_FFI_NO_DEFAULT_FEATURES=ON \
  -DOPENKINECT_FFI_FEATURES="v1,nusb"

# Kinect v2 only (pure-Rust Linux USB + WGSL GPU + optional turbojpeg)
cmake -S crates/openkinect-ffi -B build-v2 \
  -DOPENKINECT_FFI_NO_DEFAULT_FEATURES=ON \
  -DOPENKINECT_FFI_FEATURES="v2,nusb,wgpu,turbojpeg"
```

## Feature Flags

### `freenect`
- `rusb` *(default)*: `libusb` transport via `rusb` (cross-platform bulk & isochronous).
- `nusb`: Pure-Rust USB via `nusb` + Linux `usbdevfs` / `usbfs mmap` zero-copy iso (zero `libusb` linkage).

### `freenect2`
- `rusb` *(default)*: `libusb` transport via `rusb`.
- `nusb`: Pure-Rust USB via `nusb` + Linux `usbdevfs` ioctls (zero `libusb` linkage).
- `wgpu`: Optional 2-pass WGSL compute-shader ToF depth (`WgpuDepthPacketProcessor`) and GPU-resident/fused registration (`WgpuRegistration`).
- `turbojpeg`: Optional system `libturbojpeg` (`>= 2.0`, via `pkg-config`) backend for single-threaded SIMD 1080p RGB JPEG decoding directly into `BGRX` or `RGBA8` (replaces the pure-Rust `zune-jpeg` default when enabled; requires `libturbojpeg0-dev` on Debian/Ubuntu).

### `openkinect` & `openkinect-ffi`
- `default = ["v1", "v2", "rusb"]`
- `v1`: Enable Kinect v1 (`freenect`) backend and `V1KinectSource`.
- `v2`: Enable Kinect v2 (`freenect2`) backend and `V2KinectSource`.
- `rusb`: Enable `UsbDriverBackend::Rusb` across enabled generations.
- `nusb`: Enable `UsbDriverBackend::Nusb` across enabled generations.
- `wgpu`: Enable `DepthComputeMode::Wgpu` and GPU path for `DepthComputeMode::Auto`.
- `turbojpeg`: Forward `freenect2/turbojpeg` for faster 1080p Kinect v2 RGB decoding.

> **Platform caveat (`--features nusb`):** `nusb` 0.2 does not yet expose cross-platform isochronous transfers. On **Linux**, `freenect` and `freenect2` stream isochronous depth/IR directly via pure-Rust `rustix` `usbdevfs` ioctls with zero C dependencies. On **macOS and Windows**, bulk/control works with `nusb`, but camera/IR isochronous streaming returns `UsbError::NotSupported` under `nusb` — use the default `rusb` backend on non-Linux hosts.

> **Hardware test coverage caveat:** Live hardware verification has been completed on Linux `x86_64` with Kinect v1 Model `1414` (`045e:02ae`), Kinect v2 (`045e:02c4`, fw `4.0.3917.0`), and NVIDIA GTX 1050 Vulkan. Kinect v1 Model `1473`, K4W v1 (`045e:02bf` + `audios.bin`), Kinect v2 Preview (`045e:02d8`), AMD/Intel live `wgpu`, and macOS/Windows live USB runs are compile-tested in CI but not yet hardware-verified.

## Linux Setup (udev Rules & `usbfs_memory_mb`)

Install the shipped udev rules so non-root users can open Kinect v1 and v2 devices:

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

### Standard Build & Offline Tests

On Debian/Ubuntu, install development headers for `rusb` (default) and optional `turbojpeg` (`--all-features`):

```bash
sudo apt-get install -y libusb-1.0-0-dev libturbojpeg0-dev pkg-config cmake
```

```bash
cargo check --workspace
cargo test --workspace
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

- **Offline fixtures:** Calibration metadata (`testdata/caldera_kint/clips/*.meta.json`) is checked into the repository; large binary recordings (`*.cdump`, `*.bin`) and upstream C/C++ checkouts (`reference/libfreenect`, `reference/libfreenect2`) are gitignored and skipped gracefully by offline tests when absent.
- **Headless `wgpu` tests:** `wgpu` unit tests skip cleanly when no GPU/Vulkan adapter is available unless `OPENKINECT_REQUIRE_GPU=1` is set (CI installs `mesa-vulkan-drivers` and runs with `OPENKINECT_REQUIRE_GPU=1`).
- **Modular layout:** `freenect2` organizes its compute pipelines and WGSL shaders into focused submodules (`tof_cpu/`, `tof_kde/`, `tof_wgpu/shaders/*.wgsl`, `registration_wgpu/shaders/*.wgsl`, `usb/device/`), mirroring `freenect::usb::device/` and `openkinect-ffi`'s split C-ABI modules (`src/{capture,error,mock,options,source,types}.rs`).
- **Optional fast Linux linker (`mold`):** If you have `clang` and `mold` installed, you can speed up local incremental builds in `~/.cargo/config.toml`:
  ```toml
  [target.x86_64-unknown-linux-gnu]
  linker = "clang"
  rustflags = ["-C", "link-arg=-fuse-ld=mold"]
  ```

### Pure-Rust `nusb` + `wgpu` Build (Zero `libusb` Linkage)

```bash
cargo check -p openkinect --no-default-features --features v1,v2,nusb,wgpu
cargo test -p openkinect --no-default-features --features v1,v2,nusb,wgpu
```

### C11 / C++20 FFI Build, CTest & `pkg-config`

```bash
cmake -S crates/openkinect-ffi -B build-ffi -DOPENKINECT_FFI_RELEASE=ON -DOPENKINECT_FFI_BUILD_TESTS=ON
cmake --build build-ffi --parallel
ctest --test-dir build-ffi --output-on-failure
pkg-config --validate build-ffi/openkinect-ffi.pc
# Headers: crates/openkinect-ffi/include/{openkinect.h, openkinect.hpp}
```

## Live Hardware Smoke Examples

Run with `--release` for full 30 FPS throughput (runtime SIMD via `pulp` automatically dispatches AVX2/FMA/AVX-512 on x86_64 without needing `-C target-cpu=native`):

```bash
# Kinect v1 (freenect): LEDs, tilt/accel, 30 FPS depth + RGB
cargo run --release -p freenect --example smoke_v1
cargo run --release -p freenect --no-default-features --features nusb --example smoke_v1 -- --nusb

# Kinect v2 (freenect2): ToF depth + 1080p RGB + Registration::apply
cargo run --release -p freenect2 --example smoke_capture -- --frames 150
cargo run --release -p freenect2 --no-default-features --features nusb,wgpu,turbojpeg --example smoke_capture -- --nusb --wgpu --frames 150
cargo run --release -p freenect2 --example smoke_capture -- --kde --frames 90

# Dual Kinect v1 + v2 simultaneous capture via unified openkinect facade (with RGBA8 color output)
cargo run --release -p openkinect --all-features --example smoke_dual -- --auto --registered-v1 --registered-v2 --rgba8 --seconds 10
cargo run --release -p openkinect --no-default-features --features v1,v2,nusb,wgpu,turbojpeg --example smoke_dual -- --nusb --auto --registered-v1 --registered-v2 --rgba8 --seconds 10
```

Supported `smoke_dual` flags: `--rusb`, `--nusb`, `--wgpu`, `--kde`, `--auto`, `--registered-v1`, `--undistort-v2`, `--registered-v2`, `--rgba8`, `--seconds <N>`.

## Performance vs Upstream `libfreenect` & `libfreenect2`

Measured head-to-head on Linux (`Ubuntu 24.04 x86_64`, Intel Core `i5-7500T` 4C/4T, NVIDIA GeForce **GTX 1050**, `rustc 1.100.1` portable `--release` without `-C target-cpu=native`, `gcc`/`g++ 13.3.0 -O3`, unmodified upstream `libfreenect` v0.7.5 and `libfreenect2` v0.2.1):

- **41.7× faster CPU ToF**: `3.11 ms` (`321 FPS`) vs C++ `129.9 ms` (`7.7 FPS`) with `0.0` IR diff and `2.12e-5 mm` depth RMSE — delivering **5× higher live depth FPS** (`29.98` vs `~6.0 FPS`) at **lower CPU** (`107.3%` vs `117.6%`).
- **Faster & cleaner GPU ToF + Registration**: Rust `wgpu` beats NVIDIA OpenCL (**1.16×**, `1.43 ms` vs `1.66 ms`) and OpenGL (**1.61×**, `2.30 ms`) with **~20,000× lower depth RMSE** (`1.66e-3 mm` vs `33.3 mm`), while fused GPU ToF + Registration (`2.34 ms`) is **3.57× faster** end-to-end than OpenCL + CPU `Registration::apply` (`8.35 ms`).
- **1.91× lower live Kinect v1 CPU & 5.4× lower v2 USB CPU**: Pure-Rust `nusb` + `usbfs mmap` runs **both Kinect v1 and Kinect v2 registered simultaneously (`62.1%` CPU)** for less CPU than upstream `Protonect cl` spends on Kinect v2 alone (`73.8%`).

### Offline Real-Sensor Dump Microbenchmarks (Portable `--release` vs C/C++ `-O3`)

| Kernel | Upstream C / C++ | Rust `openkinect-rs` v0.2.0 | Speedup | Parity |
|---|---:|---:|---:|---|
| **v1** `unpack_11bit_to_16bit` | `0.226 ms` (`4,424 FPS`) | **`0.122 ms`** (`8,165 FPS`) | **1.85×** | `0` diffs |
| **v1** `apply_packed_to_mm` | `0.893 ms` (`1,119 FPS`) | **`0.148 ms`** (`6,775 FPS`) | **6.03×** | `0` diffs |
| **v1** `registration_apply_packed` | `2.022 ms` (`495 FPS`) | **`1.068 ms`** (`936 FPS`) | **1.89×** | `0` diffs |
| **v1** `registration_map_rgb_to_depth` | `1.961 ms` (`510 FPS`) | **`0.956 ms`** (`1,046 FPS`) | **2.05×** | `0` diffs |
| **v1** `bayer_grbg_to_rgb24` (`640×480`) | `0.748 ms` (`1,338 FPS`) | **`0.275 ms`** (`3,636 FPS`) | **2.72×** | `0` diffs |
| **v2** CPU ToF (full filters) | `129.855 ms` (`7.70 FPS`, 1T) | **`3.114 ms`** (`321 FPS`, 4T SIMD) | **41.7×** | `0` IR diff, `2.12e-5 mm` RMSE |
| **v2** GPU ToF (GTX 1050 warm) | OpenCL `1.657 ms` / GL `2.295 ms` | **`wgpu` `1.428 ms`** (`700 FPS`) | **1.16× / 1.61×** | `1.66e-3 mm` RMSE *(vs `33.3 mm` CL)* |
| **v2** GPU ToF + Registration (e2e) | OpenCL + CPU Reg `8.351 ms` | **`wgpu` fused `2.340 ms`** (`427 FPS`) | **3.57×** | `0` reg byte diffs |
| **v2** CPU `Registration::apply` (filtered) | `6.694 ms` (`149 FPS`) | **`2.280 ms`** (`439 FPS`, no bigdepth) | **2.94×** | `0` byte diffs |
| **v2** 1080p RGB JPEG (`907 KB`, DRI=50) | `TurboJpegRgb` `15.806 ms` (1T) | `zune-jpeg` **`9.844 ms`** / `turbojpeg` `15.753 ms` | **1.61× / 1.00×** | `0` diffs (`turbojpeg`) |

### Live Hardware Capture (`Linux x86_64 (i5-7500T + GTX 1050)`, CPU% out of `400%`)

| Workload / Mode | Live FPS | Total CPU% | USB Thread% | RSS | Notes |
|---|---|---:|---:|---:|---|
| **v1 live** C `libfreenect` (`-O3`, 10s) | `30.1 / 30.2` (reg depth + RGB) | `35.3%` | — | `12.2 MiB` | Baseline (`1,037 MHz`) |
| **v1 live** Rust `freenect` (`rusb`) | `30.0 / 30.3` | **`20.6%`** | — | `12.2 MiB` | **1.71× lower CPU** |
| **v1 live** Rust `freenect` (`nusb` + `usbfs mmap`) | `29.9 / 30.1` | **`18.5%`** | — | `12.2 MiB` | **1.91× lower CPU** (`2.11×` fewer cycles) |
| **v2 live** C++ `Protonect cpu` | `~6.0` synced pairs/s | `117.6%` | `10.4%` | `100.2 MiB` | Depth throttled |
| **v2 live** C++ `Protonect cl` / `gl` | `~14.5` synced pairs/s (`14.5 reg/s`) | `73.8%` / `82.1%` | `15.7%` / `15.4%` | `199.5 MiB` | Upstream GPU baseline |
| **v2 live** Rust `smoke_capture` (`nusb+cpu+tj`) | **`29.98`** depth (`43.2 reg/s`, 0 drops) | **`107.3%`** | **`2.4%`** | `112.9 MiB` | **5× depth FPS**, **3× reg/s** vs `Protonect cpu` |
| **v2 live** Rust `smoke_capture` (`nusb+wgpu+tj`) | **`29.89`** depth (`43.4 reg/s`, 0 drops) | **`76.6%`** | **`2.9%`** | `274.2 MiB` | **5.4× lower USB CPU**, **3× reg/s** vs `Protonect cl` |
| **Dual v1+v2** Rust `smoke_dual` (`nusb+wgpu+tj`) | **v1 `30.0/29.9` + v2 `29.8/28.1`** | **`62.1%`** | **`2.6%`** *(v2)* | `272.6 MiB` | **Both sensors registered** via fused GPU reg |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete methodology, all backend combinations (`rusb`/`nusb`, `zune-jpeg`/`turbojpeg`, `kde`, `io_stream`), and oracle parity metrics. For release automation instructions, see [docs/RELEASING.md](docs/RELEASING.md).

## Contributing & Security

- Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
- To report a security issue, see [SECURITY.md](SECURITY.md).

## License

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).

See [NOTICE](NOTICE) for copyright and upstream OpenKinect (`libfreenect` / `libfreenect2`) attribution.
