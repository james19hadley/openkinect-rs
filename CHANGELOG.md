# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
