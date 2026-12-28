# Benchmarks: `openkinect-rs` v0.2.0 vs Upstream `libfreenect` & `libfreenect2`

All measurements below were collected on **Linux x86_64 (i5-7500T + GTX 1050)** at commit `3b674d9` (release `v0.2.0`) using unmodified upstream C `libfreenect` and C++ `libfreenect2` builds on the exact same machine, sensors, and captured raw sensor dumps.

## Headline Takeaways

1. **Kinect v2 CPU ToF (`freenect2`)**: **41.7× faster** offline (`3.114 ms` / `321 FPS` vs `129.855 ms` / `7.70 FPS`) with exact IR parity (`max_diff = 0.0`) and `depth rmse = 2.12e-5 mm`, delivering **5× higher live depth FPS** (`29.98` vs `~6.0 FPS`) at **lower total CPU** (`107.3%` vs `117.6%`) than upstream `Protonect cpu`.
2. **Kinect v2 GPU ToF & Fused Registration (`wgpu`)**: Rust `WgpuDepthPacketProcessor` beats both upstream NVIDIA OpenCL (`1.428 ms` vs `1.657 ms`, **1.16×**) and OpenGL (`2.295 ms`, **1.61×**) with **~20,000× lower depth RMSE** (`1.66e-3 mm` vs `33.3 mm` OpenCL / `29.9 mm` OpenGL). Single-submission fused GPU ToF + Color-Depth Map gather (`2.340 ms`, `427 FPS`) is **3.57× faster** end-to-end than upstream OpenCL + CPU `Registration::apply` (`8.351 ms`).
3. **Kinect v1 Kernels & Live Capture (`freenect`)**: Every offline v1 kernel is **1.42×–6.03× faster** than `gcc -O3` C `libfreenect` with **0 byte/u16 diffs**. Live 10s `DEPTH_REGISTERED` + `VIDEO_RGB` capture uses **1.91× less CPU** (`18.5%` vs `35.3%`, **2.11× fewer CPU cycles**) with pure-Rust `nusb` + `usbfs mmap`.
4. **USB & Dual-Sensor Efficiency**: Pure-Rust `nusb` + Linux `usbdevfs`/`usbfs mmap` cuts Kinect v2 USB thread CPU by **5.4×** vs `Protonect` (`2.9%` vs `15.7%`). Running **both Kinect v1 and Kinect v2 simultaneously with registered depth + color** (`openkinect` `smoke_dual nusb+wgpu+turbojpeg`) takes **`62.1%` total CPU** — less CPU than upstream `Protonect cl` uses for Kinect v2 alone (`73.8%`).

---

## Testbed & Methodology

| Component | Details |
|---|---|
| **CPU** | Intel Core `i5-7500T` (4 cores / 4 threads, AVX2, `2.70 GHz` base / `3.30 GHz` turbo, `intel_pstate` `powersave`) |
| **GPU** | NVIDIA GeForce **GTX 1050** (Vulkan `580.196.07`, NVIDIA OpenCL ICD, GLX) |
| **OS / Kernel** | Ubuntu 24.04 (`x86_64`), Linux `7.0.0-44-generic`, `usbfs_memory_mb=128` |
| **Rust Toolchain** | `rustc 1.100.1`, portable `cargo --release` (**no** `-C target-cpu=native`; runtime SIMD dispatch via `pulp`) |
| **C / C++ Toolchain** | `gcc` / `g++ 13.3.0` (`-O3 -DNDEBUG`), `libturbojpeg 2.1.5` |
| **Upstream References** | Unmodified `OpenKinect/libfreenect` (`v0.7.5`, C `-O3`) and `OpenKinect/libfreenect2` (`v0.2.1`, `libfreenect2.so.0.2.0` with OpenCL + OpenGL + TurboJPEG) |
| **Live Sensors** | Kinect v1 Model `1414` (`A00363A01039120A`), Kinect v2 (`051864434747`, fw `4.0.3917.0`) |
| **CPU Accounting** | All live CPU% figures are measured out of `400%` (4 hardware threads) via `wait4` `rusage`, `/proc/<pid>/task/*/stat`, and `scaling_cur_freq` |

---

## 1. Offline Real-Sensor Dump Microbenchmarks

Measured on captured real hardware frames (`640×480` Kinect v1 packed 11-bit depth + Bayer GRBG; `512×424` Kinect v2 raw ToF IR packet + `907 KB` 1080p DRI=50 RGB JPEG). All GPU runs are measured with a warm GTX 1050 (P0 clock state).

### Kinect v1: C `libfreenect` (`gcc -O3`) vs Rust `freenect` (portable `--release`)

Every Rust kernel achieves **bit-exact parity (`0` byte / `u16` diffs)** against C `libfreenect`:

| Kernel | C `libfreenect` (`-O3`) | Rust `freenect` | Speedup | Parity |
|---|---:|---:|---:|---|
| `unpack_11bit_to_16bit` | `0.226 ms` (`min 0.226`, `4,424 FPS`) | **`0.122 ms`** (`min 0.122`, `8,165 FPS`) | **1.85×** | `0` diffs |
| `apply_packed_to_mm` | `0.893 ms` (`min 0.890`, `1,119 FPS`) | **`0.148 ms`** (`min 0.148`, `6,775 FPS`) | **6.03×** | `0` diffs |
| `registration_apply_packed` (real) | `2.022 ms` (`min 2.009`, `495 FPS`) | **`1.068 ms`** (`min 1.061`, `936 FPS`) | **1.89×** | `0` diffs |
| `registration_apply_unpacked` | `1.269 ms` (`min 1.254`, `788 FPS`) | **`0.891 ms`** (`min 0.885`, `1,122 FPS`) | **1.42×** | `0` diffs |
| `registration_map_rgb_to_depth` (real) | `1.961 ms` (`min 1.950`, `510 FPS`) | **`0.956 ms`** (`min 0.948`, `1,046 FPS`) | **2.05×** | `0` diffs |
| `bayer_grbg_to_rgb24` (real `640×480`) | `0.748 ms` (`min 0.745`, `1,338 FPS`) | **`0.275 ms`** (`min 0.275`, `3,636 FPS`) | **2.72×** | `0` diffs |

### Kinect v2: C++ `libfreenect2` v0.2.1 (`g++ -O3` / OpenCL / OpenGL) vs Rust `freenect2`

| Kernel | C++ `libfreenect2` v0.2.1 | Rust `freenect2` (portable `--release`) | Speedup | Parity vs C++ CPU Oracle |
|---|---:|---:|---:|---|
| **CPU ToF (full filters)** | `129.855 ms` (`7.70 FPS`, 1T) | **`3.114 ms`** (`min 3.014`, `321 FPS`, 4T SIMD) | **41.7×** | `ir max = 0.000000`, `depth max = 0.000610 mm`, `rmse = 2.12e-5 mm` |
| **CPU ToF (no filters)** | `38.737 ms` (`25.81 FPS`, 1T) | **`1.476 ms`** (`min 1.439`, `677 FPS`, 4T SIMD) | **26.2×** | `ir max = 0.000000` |
| **GPU ToF (`wgpu` vs OpenCL/OpenGL)** | OpenCL: `1.657 ms` (`min 1.582`, `604 FPS`)<br>OpenGL: `2.295 ms` (`min 2.200`, `436 FPS`) | **`wgpu process`: `1.428 ms`** (`min 1.373`, `700 FPS`)<br>**`wgpu depth_only`: `1.330 ms`** (`min 1.271`, `752 FPS`) | **1.16× vs OpenCL**<br>**1.61× vs OpenGL** | `wgpu`: `max = 0.638 mm`, `p99.9 = 0.000366 mm`, `rmse = 1.66e-3 mm`<br>*(OpenCL `rmse = 33.3 mm`, OpenGL `rmse = 29.9 mm`)* |
| **GPU ToF + Registration (end-to-end)** | OpenCL `1.657` + CPU Reg `6.694` = `8.351 ms` | **`wgpu_fused_tof_cdm_gather`: `2.340 ms`** (`min 2.232`, `427 FPS`)<br>**`wgpu_fused_tof_undist`: `1.429 ms`** (`min 1.363`, `700 FPS`) | **3.57× end-to-end** | `0` registration byte diffs |
| **KDE ToF (`>4.5 m` unwrapping)** | OpenCL KDE (GPU): `3.223 ms` (`310 FPS`) | Rust CPU KDE (4T SIMD): `11.346 ms` (`88 FPS`) | Portable CPU (`2.9×` > 30 FPS) | 100% phase unwrapping parity |
| **`Registration::undistort`** | `0.200 ms` (`4,994 FPS`) | **`0.165 ms`** (`6,056 FPS`) | **1.21×** | `max = 0.000000` |
| **`Registration::apply` (filtered + bigdepth)** | `6.694 ms` (`149 FPS`) | **`2.977–3.011 ms`** (`336 FPS`) | **2.25×** | `0` byte diffs |
| **`Registration::apply` (filtered, no bigdepth)** | `6.694 ms` (`149 FPS`) | **`2.280–2.289 ms`** (`439 FPS`) | **2.94×** | `0` byte diffs |
| **`Registration::apply` (unfiltered)** | `1.060 ms` (`943 FPS`) | `1.280–1.288 ms` (`781 FPS`) | `0.83×` | `0` byte diffs |
| **1080p RGB JPEG (real `907 KB`, DRI=50)** | `TurboJpegRgb` (1T): `15.806 ms` (`63.3 FPS`) | `turbojpeg` (1T): **`15.753 ms`** (`63.5 FPS`)<br>`zune-jpeg` (pure Rust 2T): **`9.844 ms`** (`101.6 FPS`) | **1.00×** (`turbojpeg`)<br>**1.61×** (`zune-jpeg`) | `0` byte diffs (`turbojpeg`) |

### Kinect v2 `io_stream` JPEG Decode Breakdown (Synthetic & Real Restart Intervals)

| JPEG Variant | Pure-Rust `zune-jpeg` | Optional `turbojpeg` (1T) |
|---|---:|---:|
| `DRI = 50` (BGRX) | `9.378 ms` | `11.294 ms` |
| `DRI = 50` (RGBA8) | `9.072 ms` | — |
| `DRI = 120` | `9.189 ms` | `11.277 ms` |
| No DRI (`nodri`) | `17.233 ms` | `10.477 ms` |

### Oracle Parity Suite (`c_parity` & `cpp_parity`)

- `freenect` `c_parity`: **4/4 PASS** (`0` skips, `0.64 s`)
- `freenect2` `cpp_parity`: **20/20 PASS** (`0` skips) under both `--features wgpu` (`7.42 s`) and `--features turbojpeg,wgpu` (`7.39 s`) — `step/ramp max_ulp = 4`, all IR `max_ulp = 0`, `all_0xff/ir = 1.743e-2`.

---

## 2. Live Hardware Capture Benchmarks

### Kinect v1 Live Capture (10.0s, `DEPTH_REGISTERED` + `VIDEO_RGB`, `640×480` @ 30 FPS)

Identical callback workload comparing unmodified C `libfreenect` v0.7.5 (`gcc -O3`, `libusb`) against Rust `freenect`:

| Implementation | Depth / RGB FPS | Total CPU% (`/400%`) | `user% / sys%` | RSS | Avg MHz | Efficiency vs C |
|---|---:|---:|---:|---:|---:|---:|
| C `libfreenect` v0.7.5 (`-O3`, libusb) | `30.10 / 30.20` | `35.3%` | `34.1 / 1.2` | `12.2 MiB` | `1,037` | baseline |
| Rust `freenect` (`rusb`) | `30.00 / 30.30` | **`20.6%`** | `11.3 / 9.4` | `12.2 MiB` | `1,024` | **1.71× lower CPU** |
| Rust `freenect` (`nusb` + `usbfs mmap`) | `29.90 / 30.10` | **`18.5%`** | `17.7 / 0.8` | `12.2 MiB` | `938` | **1.91× lower CPU** (**2.11× fewer cycles**) |

### Kinect v2 Live Single-Sensor & Dual-Sensor Capture

> **Workload note:** In the single-sensor lab lighting during these runs, the Kinect v2 color sensor auto-exposed at `~14.5 FPS` (`28.1 FPS` in the brighter `smoke_dual` run). Upstream `Protonect` runs `Registration::apply` once per synced pair (`~14.5 reg/s`), whereas `freenect2`'s `smoke_capture` runs CPU `Registration::apply` on every depth or color arrival (`~43.4 reg/s` — **3× more registrations/sec**). Meanwhile, `openkinect`'s `smoke_dual` uses fused GPU registration and captures **both Kinect v1 and Kinect v2 simultaneously**.

| Mode | Live FPS (`Depth / RGB / Reg`) | Total CPU% (`/400%`) | `user% / sys%` | USB Thread% | RSS | Avg MHz |
|---|---|---:|---:|---:|---:|---:|
| **Upstream `Protonect cpu`** (`-frames 75`, 13.8s) | **~6.0** synced pairs/s *(depth throttled)* | `117.6%` | `115.7 / 1.9` | `10.4%` (`7.5s`) | `100.2 MiB` | `2,810` |
| **Upstream `Protonect cl`** (`-frames 150`, 11.6s) | `~14.5` synced pairs/s (`14.5 reg/s`) | `73.8%` | `66.6 / 7.2` | `15.7%` (`12.8s`) | `199.5 MiB` | `1,878` |
| **Upstream `Protonect clkde`** (`-frames 150`, 11.6s) | `~14.5` synced pairs/s (`14.5 reg/s`) | `80.1%` | `76.9 / 3.2` | `15.5%` (`8.6s`) | `199.8 MiB` | `1,956` |
| **Upstream `Protonect gl`** (10s) | `~14.5` synced pairs/s (`14.5 reg/s`) | `82.1%` | `77.7 / 4.3` | `15.4%` (`10.2s`) | `197.6 MiB` | `1,898` |
| **Rust `smoke_capture` `nusb+cpu+tj`** | **`29.98 / 14.58 / 43.2 reg/s`** (`0` drops) | **`107.3%`** | `103.4 / 3.8` | **`2.4%`** (`0.7s`) | `112.9 MiB` | `2,460` |
| **Rust `smoke_capture` `rusb+cpu+tj`** | **`29.93 / 14.56 / 43.4 reg/s`** | `110.8%` | `108.1 / 2.7` | `8.8%` (`6.6s`) | `113.2 MiB` | `2,555` |
| **Rust `smoke_capture` `rusb+cpu+zune`** | **`29.91 / 14.58 / 43.2 reg/s`** | `137.9%` | `132.3 / 5.6` | `10.4%` (`9.4s`) | `114.6 MiB` | `2,295` |
| **Rust `smoke_capture` `nusb+wgpu+tj`** | **`29.89 / 14.57 / 43.4 reg/s`** | **`76.6%`** | `72.5 / 4.2` | **`2.9%`** (`0.8s`) | `274.2 MiB` | — |
| **Rust `smoke_capture` `rusb+wgpu+tj`** | **`29.93 / 14.55 / 43.5 reg/s`** | `86.2%` | `62.7 / 23.5` | `10.7%` (`10.5s`) | `274.2 MiB` | `2,144` |
| **Rust `smoke_capture` `nusb+wgpu+zune`** | **`29.88 / 14.53 / 43.1 reg/s`** | `107.0%` | `99.4 / 7.5` | `3.6%` (`2.6s`) | `275.8 MiB` | — |
| **Rust `smoke_capture` `rusb+wgpu+zune`** | **`29.90 / 14.54 / 43.3 reg/s`** | `112.7%` | `84.7 / 28.0` | `13.1%` (`12.8s`) | `275.9 MiB` | `1,804` |
| **Rust `smoke_capture` `rusb+kde+tj`** | **`29.83 / 14.59 / 43.6 reg/s`** | `209.5%` | `199.0 / 10.5` | `8.4%` (`5.6s`) | `118.4 MiB` | `2,801` |
| **Rust `smoke_dual` `nusb+wgpu+tj` (BOTH v1+v2!)** | **v1 `30.0/29.9` + v2 `29.8/28.1` (fused GPU reg)** | **`62.1%`** | `57.0 / 5.1` | **`2.6%`** *(v2 nusb)* | `272.6 MiB` | `1,814` |

---

## Reproducing the Benchmarks

```bash
# Offline microbenchmarks (Kinect v1 & Kinect v2)
cargo bench -p freenect --bench offline
cargo bench -p freenect2 --features wgpu,turbojpeg --bench offline
cargo bench -p freenect2 --features turbojpeg --bench io_stream

# Live hardware capture examples
cargo run --release -p freenect --no-default-features --features nusb --example smoke_v1 -- --nusb
cargo run --release -p freenect2 --no-default-features --features nusb,wgpu,turbojpeg --example smoke_capture -- --nusb --wgpu --frames 150
cargo run --release -p openkinect --no-default-features --features v1,v2,nusb,wgpu,turbojpeg --example smoke_dual -- --nusb --auto --registered-v1 --registered-v2 --seconds 10
```
