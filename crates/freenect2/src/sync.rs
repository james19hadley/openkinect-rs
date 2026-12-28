#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::types::{COLOR_FRAME_BYTES, DEPTH_PIXELS};
#[cfg(any(feature = "rusb", feature = "nusb"))]
use crate::usb::Freenect2Device;
use crate::usb::device::{ColorFrameSwap, DepthFrameSwap};
use crate::usb::{ColorFrame, DepthFrame};

/// Pre-allocated paired Kinect v2 Depth + IR + Color frame buffers populated by
/// [`SyncMultiFrameReceiver::wait_for_new_frame`].
///
/// Reusing one `SyncedFramePair` across calls performs zero heap allocations per frame.
#[derive(Debug, Clone)]
pub struct SyncedFramePair {
    /// Depth hardware sequence number.
    pub depth_sequence: u32,
    /// Depth hardware timestamp.
    pub depth_timestamp: u32,
    /// Color hardware sequence number.
    pub color_sequence: u32,
    /// Color hardware timestamp.
    pub color_timestamp: u32,
    /// Color exposure time reported by camera.
    pub color_exposure: f32,
    /// Color analog gain reported by camera.
    pub color_gain: f32,
    /// Color gamma reported by camera.
    pub color_gamma: f32,
    /// `512x424` IR amplitude frame (`f32`, `217_088` floats).
    pub ir: Vec<f32>,
    /// `512x424` depth frame in millimeters (`f32`, `217_088` floats).
    pub depth: Vec<f32>,
    /// `1920x1080` `BGRX32` color frame (`8_294_400` bytes).
    pub bgrx: Vec<u8>,
}

impl SyncedFramePair {
    /// Allocate pre-sized buffers for one synchronized Kinect v2 depth + IR + color pair.
    #[must_use]
    pub fn new() -> Self {
        Self {
            depth_sequence: 0,
            depth_timestamp: 0,
            color_sequence: 0,
            color_timestamp: 0,
            color_exposure: 0.0,
            color_gain: 0.0,
            color_gamma: 0.0,
            ir: vec![0.0_f32; DEPTH_PIXELS],
            depth: vec![0.0_f32; DEPTH_PIXELS],
            bgrx: vec![0_u8; COLOR_FRAME_BYTES],
        }
    }

    fn ensure_sized(&mut self) {
        if self.ir.len() != DEPTH_PIXELS {
            self.ir.resize(DEPTH_PIXELS, 0.0);
        }
        if self.depth.len() != DEPTH_PIXELS {
            self.depth.resize(DEPTH_PIXELS, 0.0);
        }
        if self.bgrx.len() != COLOR_FRAME_BYTES {
            self.bgrx.resize(COLOR_FRAME_BYTES, 0);
        }
    }
}

impl Default for SyncedFramePair {
    fn default() -> Self {
        Self::new()
    }
}

struct SyncSlots {
    stopped: bool,
    has_depth: bool,
    has_color: bool,
    depth_sequence: u32,
    depth_timestamp: u32,
    color_sequence: u32,
    color_timestamp: u32,
    color_exposure: f32,
    color_gain: f32,
    color_gamma: f32,
    ir: Vec<f32>,
    depth: Vec<f32>,
    bgrx: Vec<u8>,
}

impl SyncSlots {
    fn new() -> Self {
        Self {
            stopped: false,
            has_depth: false,
            has_color: false,
            depth_sequence: 0,
            depth_timestamp: 0,
            color_sequence: 0,
            color_timestamp: 0,
            color_exposure: 0.0,
            color_gain: 0.0,
            color_gamma: 0.0,
            ir: vec![0.0_f32; DEPTH_PIXELS],
            depth: vec![0.0_f32; DEPTH_PIXELS],
            bgrx: vec![0_u8; COLOR_FRAME_BYTES],
        }
    }

    fn pair_ready(&self, max_sync_delta: Option<u32>) -> bool {
        !self.stopped
            && self.has_depth
            && self.has_color
            && max_sync_delta.is_none_or(|d| {
                timestamp_ring_delta(self.depth_timestamp, self.color_timestamp) <= d
            })
    }
}

#[inline]
const fn timestamp_ring_delta(a: u32, b: u32) -> u32 {
    let fwd = a.wrapping_sub(b);
    let bwd = b.wrapping_sub(a);
    if fwd < bwd { fwd } else { bwd }
}

struct DepthStaging {
    ir: Vec<f32>,
    depth: Vec<f32>,
}

struct ColorStaging {
    bgrx: Vec<u8>,
}

struct SyncShared {
    max_sync_delta: Option<u32>,
    stopped: AtomicBool,
    depth_staging: Mutex<Option<DepthStaging>>,
    color_staging: Mutex<Option<ColorStaging>>,
    slots: Mutex<SyncSlots>,
    cv: Condvar,
}

/// Zero-allocation synchronized Depth + Color frame coordinator (`SyncMultiFrameListener` equivalent).
///
/// When attached to a [`Freenect2Device`] via [`Self::attach`] (or driven via
/// [`Self::on_depth_swap`] / [`Self::on_color_swap`]), publishes depth, IR, and color buffers in
/// `O(1)` via `std::mem::swap` with zero pixel copies and zero staging-buffer memory overhead.
/// Borrowing callers ([`Self::on_depth`] / [`Self::on_color`]) lazily allocate dedicated per-stream
/// staging buffers outside the shared synchronization lock and publish via `O(1)` swaps.
#[derive(Clone)]
pub struct SyncMultiFrameReceiver {
    shared: Arc<SyncShared>,
}

impl SyncMultiFrameReceiver {
    /// Create a synchronized receiver delivering paired depth + color frames whenever both streams
    /// have fresh frames (`max_sync_delta = None`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_sync_delta(None)
    }

    /// Create a synchronized receiver requiring modular `u32` timestamp distance
    /// `<= max_sync_delta` (wraparound-safe across `u32::MAX`) when `max_sync_delta` is `Some(ticks)`.
    #[must_use]
    pub fn with_max_sync_delta(max_sync_delta: Option<u32>) -> Self {
        Self {
            shared: Arc::new(SyncShared {
                max_sync_delta,
                stopped: AtomicBool::new(false),
                depth_staging: Mutex::new(None),
                color_staging: Mutex::new(None),
                slots: Mutex::new(SyncSlots::new()),
                cv: Condvar::new(),
            }),
        }
    }

    /// Attach zero-copy `O(1)` buffer-swap depth and color callbacks on a [`Freenect2Device`]
    /// before calling [`Freenect2Device::start`].
    #[cfg(any(feature = "rusb", feature = "nusb"))]
    pub fn attach(&self, dev: &mut Freenect2Device) {
        let d = self.clone();
        dev.set_depth_swap_callback(move |frame| d.on_depth_swap(frame));
        let c = self.clone();
        dev.set_color_swap_callback(move |frame| c.on_color_swap(frame));
    }

    /// Publish a [`DepthFrameSwap`] into the synchronized slot via `O(1)` pointer swaps
    /// (zero allocations and zero `1.74 MiB` pixel copies).
    #[allow(clippy::needless_pass_by_value)]
    pub fn on_depth_swap(&self, frame: DepthFrameSwap<'_>) {
        if frame.depth.len() != DEPTH_PIXELS
            || frame.ir.len() != DEPTH_PIXELS
            || self.shared.stopped.load(Ordering::Acquire)
        {
            return;
        }

        let should_notify = {
            let mut guard = self
                .shared
                .slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.stopped {
                return;
            }
            std::mem::swap(&mut guard.depth, frame.depth);
            std::mem::swap(&mut guard.ir, frame.ir);
            guard.depth_sequence = frame.sequence;
            guard.depth_timestamp = frame.timestamp;
            guard.has_depth = true;
            guard.pair_ready(self.shared.max_sync_delta)
        };
        if should_notify {
            self.shared.cv.notify_one();
        }
    }

    /// Publish a [`ColorFrameSwap`] into the synchronized slot via an `O(1)` pointer swap
    /// (zero allocations and zero `8.29 MiB` pixel copies).
    #[allow(clippy::needless_pass_by_value)]
    pub fn on_color_swap(&self, frame: ColorFrameSwap<'_>) {
        if frame.pixels.len() != COLOR_FRAME_BYTES || self.shared.stopped.load(Ordering::Acquire) {
            return;
        }

        let should_notify = {
            let mut guard = self
                .shared
                .slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.stopped {
                return;
            }
            std::mem::swap(&mut guard.bgrx, frame.pixels);
            guard.color_sequence = frame.sequence;
            guard.color_timestamp = frame.timestamp;
            guard.color_exposure = frame.exposure;
            guard.color_gain = frame.gain;
            guard.color_gamma = frame.gamma;
            guard.has_color = true;
            guard.pair_ready(self.shared.max_sync_delta)
        };
        if should_notify {
            self.shared.cv.notify_one();
        }
    }

    /// Push a [`DepthFrame`] directly into the synchronized slot (zero per-frame allocations after
    /// lazy staging initialization).
    ///
    /// Copies frame pixels into the dedicated depth staging buffer before taking the shared
    /// `slots` lock for an `O(1)` swap so concurrent color/consumer threads never block on
    /// depth buffer copies.
    pub fn on_depth(&self, frame: DepthFrame<'_>) {
        if frame.depth.len() != DEPTH_PIXELS
            || frame.ir.len() != DEPTH_PIXELS
            || self.shared.stopped.load(Ordering::Acquire)
        {
            return;
        }

        let should_notify = {
            let mut staging_guard = self
                .shared
                .depth_staging
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let staging = staging_guard.get_or_insert_with(|| DepthStaging {
                ir: vec![0.0_f32; DEPTH_PIXELS],
                depth: vec![0.0_f32; DEPTH_PIXELS],
            });
            staging.depth.copy_from_slice(frame.depth);
            staging.ir.copy_from_slice(frame.ir);

            let mut guard = self
                .shared
                .slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.stopped {
                return;
            }
            std::mem::swap(&mut guard.depth, &mut staging.depth);
            std::mem::swap(&mut guard.ir, &mut staging.ir);
            guard.depth_sequence = frame.sequence;
            guard.depth_timestamp = frame.timestamp;
            guard.has_depth = true;
            guard.pair_ready(self.shared.max_sync_delta)
        };
        if should_notify {
            self.shared.cv.notify_one();
        }
    }

    /// Push a [`ColorFrame`] directly into the synchronized slot (zero per-frame allocations after
    /// lazy staging initialization).
    ///
    /// Copies the `8.29 MiB` `BGRX` frame into the dedicated color staging buffer before taking
    /// the shared `slots` lock for an `O(1)` swap so concurrent depth/consumer threads never
    /// block on color buffer copies.
    pub fn on_color(&self, frame: ColorFrame<'_>) {
        if frame.bgrx.len() != COLOR_FRAME_BYTES || self.shared.stopped.load(Ordering::Acquire) {
            return;
        }

        let should_notify = {
            let mut staging_guard = self
                .shared
                .color_staging
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let staging = staging_guard.get_or_insert_with(|| ColorStaging {
                bgrx: vec![0_u8; COLOR_FRAME_BYTES],
            });
            staging.bgrx.copy_from_slice(frame.bgrx);

            let mut guard = self
                .shared
                .slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.stopped {
                return;
            }
            std::mem::swap(&mut guard.bgrx, &mut staging.bgrx);
            guard.color_sequence = frame.sequence;
            guard.color_timestamp = frame.timestamp;
            guard.color_exposure = frame.exposure;
            guard.color_gain = frame.gain;
            guard.color_gamma = frame.gamma;
            guard.has_color = true;
            guard.pair_ready(self.shared.max_sync_delta)
        };
        if should_notify {
            self.shared.cv.notify_one();
        }
    }

    /// Returns `true` if a synchronized Depth + Color pair is immediately available (`hasNewFrame`).
    #[must_use]
    pub fn has_new_frame(&self) -> bool {
        let guard = self
            .shared
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.pair_ready(self.shared.max_sync_delta)
    }

    /// Unblock any callers waiting in [`Self::wait_for_new_frame`].
    pub fn stop(&self) {
        {
            let mut guard = self
                .shared
                .slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.stopped = true;
            self.shared.stopped.store(true, Ordering::Release);
            guard.has_depth = false;
            guard.has_color = false;
        }
        self.shared.cv.notify_all();
    }

    /// Clear `stopped` and stale partial frames before restarting a stream.
    pub fn reset(&self) {
        let mut guard = self
            .shared
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.stopped = false;
        self.shared.stopped.store(false, Ordering::Release);
        guard.has_depth = false;
        guard.has_color = false;
    }

    /// Wait up to `timeout` for a synchronized Depth + Color pair (`waitForNewFrame`), swapping buffers
    /// into `out` in `O(1)` without heap allocation.
    ///
    /// Returns `true` if a new pair was swapped into `out`, or `false` on timeout / [`Self::stop`].
    pub fn wait_for_new_frame(&self, timeout: Duration, out: &mut SyncedFramePair) -> bool {
        out.ensure_sized();
        let max_delta = self.shared.max_sync_delta;
        let mut guard = self
            .shared
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        if !guard.stopped && !guard.pair_ready(max_delta) {
            if timeout.is_zero() {
                return false;
            }
            let deadline = Instant::now().checked_add(timeout);
            while !guard.stopped && !guard.pair_ready(max_delta) {
                if let Some(dl) = deadline {
                    let Some(rem) = dl.checked_duration_since(Instant::now()) else {
                        return false;
                    };
                    if rem.is_zero() {
                        return false;
                    }
                    let (next_guard, wait_res) = self
                        .shared
                        .cv
                        .wait_timeout(guard, rem)
                        .unwrap_or_else(PoisonError::into_inner);
                    guard = next_guard;
                    if wait_res.timed_out() && !guard.pair_ready(max_delta) {
                        return false;
                    }
                } else {
                    guard = self
                        .shared
                        .cv
                        .wait(guard)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        if !guard.pair_ready(max_delta) {
            return false;
        }

        out.depth_sequence = guard.depth_sequence;
        out.depth_timestamp = guard.depth_timestamp;
        out.color_sequence = guard.color_sequence;
        out.color_timestamp = guard.color_timestamp;
        out.color_exposure = guard.color_exposure;
        out.color_gain = guard.color_gain;
        out.color_gamma = guard.color_gamma;
        std::mem::swap(&mut out.depth, &mut guard.depth);
        std::mem::swap(&mut out.ir, &mut guard.ir);
        std::mem::swap(&mut out.bgrx, &mut guard.bgrx);
        guard.has_depth = false;
        guard.has_color = false;
        true
    }
}

impl Default for SyncMultiFrameReceiver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_receiver_enforces_timestamp_delta_and_swaps_zero_alloc() {
        let rx = SyncMultiFrameReceiver::with_max_sync_delta(Some(10));
        let mut out = SyncedFramePair::new();
        let d_ptr = out.depth.as_ptr();
        let c_ptr = out.bgrx.as_ptr();

        let ir = vec![1.0_f32; DEPTH_PIXELS];
        let depth = vec![1500.0_f32; DEPTH_PIXELS];
        let bgrx = vec![42_u8; COLOR_FRAME_BYTES];

        // Out-of-sync timestamps (`100` vs `125` > 10) must not emit.
        rx.on_depth(DepthFrame {
            sequence: 1,
            timestamp: 100,
            ir: &ir,
            depth: &depth,
        });
        rx.on_color(ColorFrame {
            sequence: 1,
            timestamp: 125,
            exposure: 1.0,
            gain: 1.0,
            gamma: 2.2,
            bgrx: &bgrx,
        });
        assert!(!rx.has_new_frame());
        assert!(!rx.wait_for_new_frame(Duration::from_millis(5), &mut out));

        // Matching timestamp (`120` within `10` of `125`) succeeds via O(1) swap.
        rx.on_depth(DepthFrame {
            sequence: 2,
            timestamp: 120,
            ir: &ir,
            depth: &depth,
        });
        assert!(rx.has_new_frame());
        assert!(rx.wait_for_new_frame(Duration::from_millis(50), &mut out));
        assert_eq!(out.depth_sequence, 2);
        assert_eq!(out.color_sequence, 1);
        assert!((out.depth[0] - 1500.0).abs() < 1e-6);
        assert_eq!(out.bgrx[0], 42);
        // Second call delivers false until new pair arrives, and internal capacities stay intact.
        assert!(!rx.has_new_frame());
        assert_ne!(d_ptr, std::ptr::null());
        assert_ne!(c_ptr, std::ptr::null());
        assert_eq!(out.depth.capacity(), DEPTH_PIXELS);
        assert_eq!(out.bgrx.capacity(), COLOR_FRAME_BYTES);
    }

    #[test]
    fn sync_receiver_handles_u32_timestamp_wraparound_and_edge_timeouts() {
        assert_eq!(timestamp_ring_delta(100, 125), 25);
        assert_eq!(timestamp_ring_delta(u32::MAX - 2, 3), 6);
        assert_eq!(timestamp_ring_delta(3, u32::MAX - 2), 6);
        assert_eq!(timestamp_ring_delta(0, u32::MAX), 1);

        let rx = SyncMultiFrameReceiver::with_max_sync_delta(Some(10));
        let mut out = SyncedFramePair::new();
        let ir = vec![2.0_f32; DEPTH_PIXELS];
        let depth = vec![2500.0_f32; DEPTH_PIXELS];
        let bgrx = vec![77_u8; COLOR_FRAME_BYTES];

        // Wrong-sized inputs must be ignored cleanly without poisoning or allocating.
        rx.on_depth(DepthFrame {
            sequence: 99,
            timestamp: 0,
            ir: &ir[..10],
            depth: &depth,
        });
        rx.on_color(ColorFrame {
            sequence: 99,
            timestamp: 0,
            exposure: 1.0,
            gain: 1.0,
            gamma: 2.2,
            bgrx: &bgrx[..10],
        });
        assert!(!rx.has_new_frame());
        assert!(!rx.wait_for_new_frame(Duration::ZERO, &mut out));

        // Wraparound boundary: `u32::MAX - 3` and `2` are 6 ticks apart (<= 10).
        rx.on_depth(DepthFrame {
            sequence: 10,
            timestamp: u32::MAX - 3,
            ir: &ir,
            depth: &depth,
        });
        rx.on_color(ColorFrame {
            sequence: 11,
            timestamp: 2,
            exposure: 1.0,
            gain: 1.0,
            gamma: 2.2,
            bgrx: &bgrx,
        });
        assert!(rx.has_new_frame());
        assert!(rx.wait_for_new_frame(Duration::ZERO, &mut out));
        assert_eq!(out.depth_timestamp, u32::MAX - 3);
        assert_eq!(out.color_timestamp, 2);

        // Wraparound exceeding threshold: `u32::MAX - 20` and `2` are 23 ticks apart (> 10).
        rx.on_depth(DepthFrame {
            sequence: 12,
            timestamp: u32::MAX - 20,
            ir: &ir,
            depth: &depth,
        });
        rx.on_color(ColorFrame {
            sequence: 13,
            timestamp: 2,
            exposure: 1.0,
            gain: 1.0,
            gamma: 2.2,
            bgrx: &bgrx,
        });
        assert!(!rx.has_new_frame());

        // `Duration::MAX` overflow deadline still blocks until `stop()` wakes it cleanly.
        let rx_stop = rx.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            rx_stop.stop();
        });
        assert!(!rx.wait_for_new_frame(Duration::MAX, &mut out));
        assert!(stopper.join().is_ok());
    }

    #[test]
    fn sync_receiver_zero_copy_swap_transfers_pointers_without_staging_alloc() {
        use crate::rgb::RgbOutputFormat;

        let rx = SyncMultiFrameReceiver::with_max_sync_delta(Some(10));
        let mut out = SyncedFramePair::new();

        let mut ir = vec![3.0_f32; DEPTH_PIXELS];
        let mut depth = vec![1800.0_f32; DEPTH_PIXELS];
        let mut pixels = vec![0x99_u8; COLOR_FRAME_BYTES];
        let ir_ptr = ir.as_ptr();
        let depth_ptr = depth.as_ptr();
        let pixels_ptr = pixels.as_ptr();

        rx.on_depth_swap(DepthFrameSwap {
            sequence: 7,
            timestamp: 500,
            ir: &mut ir,
            depth: &mut depth,
            color_depth_map: None,
        });
        rx.on_color_swap(ColorFrameSwap {
            sequence: 8,
            timestamp: 505,
            exposure: 16.0,
            gain: 1.5,
            gamma: 2.2,
            format: RgbOutputFormat::Bgrx,
            pixels: &mut pixels,
        });

        // Swap path must never lazily allocate the borrowing staging buffers.
        assert!(
            rx.shared
                .depth_staging
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_none()
        );
        assert!(
            rx.shared
                .color_staging
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_none()
        );
        // Producers immediately received replacement pre-sized buffers via pointer swap.
        assert_ne!(ir.as_ptr(), ir_ptr);
        assert_ne!(depth.as_ptr(), depth_ptr);
        assert_ne!(pixels.as_ptr(), pixels_ptr);
        assert_eq!(ir.len(), DEPTH_PIXELS);
        assert_eq!(depth.len(), DEPTH_PIXELS);
        assert_eq!(pixels.len(), COLOR_FRAME_BYTES);

        assert!(rx.wait_for_new_frame(Duration::ZERO, &mut out));
        assert_eq!(out.depth_sequence, 7);
        assert_eq!(out.color_sequence, 8);
        assert_eq!(out.ir.as_ptr(), ir_ptr);
        assert_eq!(out.depth.as_ptr(), depth_ptr);
        assert_eq!(out.bgrx.as_ptr(), pixels_ptr);
        assert!((out.depth[0] - 1800.0).abs() < 1e-6);
        assert_eq!(out.bgrx[0], 0x99);
    }
}
