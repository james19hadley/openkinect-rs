# Security Policy

## Scope & `unsafe` Boundary

`openkinect-rs` parses untrusted USB wire packets, camera calibration tables, and JPEG frames from hardware devices and recordings:

- All protocol parsers, binary unpackers, calibration decoders, Time-of-Flight processors, registration kernels, JPEG integration, frame synchronizers, and the entire `openkinect` facade crate enforce `#![forbid(unsafe_code)]`.
- `unsafe` is strictly isolated to:
  - `crates/freenect/src/usb/{iso,nusb_iso}.rs` (`libusb` transfer FFI and Linux `usbdevfs` ioctls)
  - `crates/freenect2/src/usb/{transfer_pool,nusb_iso}.rs` (`libusb` transfer FFI and Linux `usbdevfs` ioctls)
  - `crates/openkinect-ffi/src/lib.rs` (C-ABI boundary)
- Unsafe modules are continuously checked in CI under Miri (Stacked Borrows, Tree Borrows, and strict provenance) and GCC/Clang AddressSanitizer + UndefinedBehaviorSanitizer.

## Reporting a Vulnerability

If you discover a memory safety issue, soundness bug, or other security vulnerability:

1. Please **do not** open a public issue with exploit details.
2. Use GitHub's private **Security Advisories** feature on this repository (*Security → Advisories → Report a vulnerability*).
3. Include a minimal reproduction, affected crate/version, and target platform/feature flags.

We will acknowledge reports promptly and coordinate a fix and disclosure timeline.
