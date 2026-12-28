#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::time::Duration;

use crate::error::OpenKinectError;
use crate::types::{
    ColorFrame, ColorPixels, DepthFrame, DepthIntrinsics, DepthPixels, FrameDimensions,
    FrameTimestamp, IrPixels, SensorGeneration, SensorMetadata,
};

/// Object-safe depth frame callback invoked with zero-copy borrowed pixel slices.
pub type DepthCallback = Box<dyn FnMut(DepthFrame<'_>) + Send>;

/// Object-safe color frame callback invoked with zero-copy borrowed pixel slices.
pub type ColorCallback = Box<dyn FnMut(ColorFrame<'_>) + Send>;

/// Identifying metadata for a connected Kinect device across v1 and v2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredDevice {
    /// Hardware generation (`V1` or `V2`).
    pub generation: SensorGeneration,
    /// Per-generation enumeration index passed to `open_source`.
    pub index: usize,
    /// USB descriptor serial string (`camera_serial` for v1).
    pub serial: String,
    /// USB Vendor ID (`0x045E`).
    pub vendor_id: Option<u16>,
    /// USB Product ID (`0x02AE`/`0x02BF` for v1, `0x02D8`/`0x02C4` for v2).
    pub product_id: Option<u16>,
}

/// Unified object-safe hardware/offline source interface for `Caldera`.
///
/// Implementations borrow internal pre-allocated frame buffers cleanly into registered callbacks
/// without per-frame heap allocations or extra pixel copies on the facade boundary.
///
/// # Callback Threading Model
///
/// - `V1KinectSource` invokes depth and color callbacks synchronously on the thread calling
///   [`DepthSource::poll_events`].
/// - `V2KinectSource` invokes callbacks asynchronously from dedicated background worker threads
///   (`freenect2-depth`, `freenect2-rgb`); when `v2_register_color_to_depth` is enabled, both
///   undistorted depth and registered `512x424` color callbacks run on the depth worker thread.
/// - [`MockDepthSource`] invokes callbacks synchronously inside [`DepthSource::poll_events`].
pub trait DepthSource: Send {
    /// Sensor generation (`V1` or `V2`).
    fn generation(&self) -> SensorGeneration;

    /// Current device & calibration metadata (`depth_intrinsics` may populate on `start()`).
    fn metadata(&self) -> &SensorMetadata;

    /// Returns `true` while streaming is active.
    fn is_streaming(&self) -> bool;

    /// Configure calibration (if required) and start streaming depth (and color if enabled).
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError`] on invalid state, hardware/USB failure, or calibration error.
    fn start(&mut self) -> Result<(), OpenKinectError>;

    /// Stop active streams cleanly while keeping device resources ready for restart or drop.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError`] if stopping fails.
    fn stop(&mut self) -> Result<(), OpenKinectError>;

    /// Pump pending driver events (`freenect` synchronous USB iso pump; disconnect check on `freenect2`;
    /// emits queued frames on [`MockDepthSource`]).
    ///
    /// Pass `Some(Duration::ZERO)` for a non-blocking poll, `Some(dur)` to wait up to `dur`, or
    /// `None` for the driver's default bounded blocking wait.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError`] on USB disconnect or transport error.
    fn poll_events(&mut self, timeout: Option<Duration>) -> Result<(), OpenKinectError>;

    /// Register callback invoked with borrowed depth (+ optional IR) pixel slices.
    fn set_depth_callback(&mut self, cb: DepthCallback);

    /// Register callback invoked with borrowed color pixel slices.
    fn set_color_callback(&mut self, cb: ColorCallback);

    /// Clear any registered depth frame callback so unused streams can skip decode/processing.
    fn clear_depth_callback(&mut self) {
        self.set_depth_callback(Box::new(|_| {}));
    }

    /// Clear any registered color frame callback so unused streams can skip decode/processing.
    fn clear_color_callback(&mut self) {
        self.set_color_callback(Box::new(|_| {}));
    }
}

/// Depth storage backing a single queued frame in [`MockDepthSource`].
#[derive(Debug, Clone, PartialEq)]
pub enum MockDepthBuffer {
    /// `u16` millimeter buffer (e.g., Kinect v1 or `KINT` `.cdump` recordings).
    U16(Vec<u16>),
    /// `f32` millimeter buffer (e.g., Kinect v2 `ToF` output).
    F32(Vec<f32>),
}

/// Optional IR storage backing a queued frame in [`MockDepthSource`].
#[derive(Debug, Clone, PartialEq)]
pub enum MockIrBuffer {
    /// 16-bit IR values.
    U16(Vec<u16>),
    /// 32-bit float IR values.
    F32(Vec<f32>),
}

/// Optional color storage backing a queued frame in [`MockDepthSource`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MockColorBuffer {
    /// Tightly packed `RGB24`.
    Rgb24(Vec<u8>),
    /// Tightly packed `BGRX32`.
    Bgrx32(Vec<u8>),
    /// Tightly packed `RGBA8`.
    Rgba8(Vec<u8>),
}

/// Pre-recorded or synthetic frame pushed into [`MockDepthSource`].
#[derive(Debug, Clone)]
pub struct MockFrame {
    /// Depth resolution in pixels.
    pub depth_dimensions: FrameDimensions,
    /// Depth payload (`u16` or `f32` mm).
    pub depth: MockDepthBuffer,
    /// Optional aligned IR payload.
    pub ir: Option<MockIrBuffer>,
    /// Optional color dimensions & payload.
    pub color: Option<(FrameDimensions, MockColorBuffer)>,
    /// Timestamp metadata emitted alongside the frame.
    pub timestamp: FrameTimestamp,
}

/// Maximum number of recycled backing buffers kept per element type inside [`MockDepthSource`].
const MAX_RECYCLED_MOCK_BUFS: usize = 4;

#[derive(Default)]
struct MockBufferPool {
    depth_u16: Vec<Vec<u16>>,
    depth_f32: Vec<Vec<f32>>,
    ir_u16: Vec<Vec<u16>>,
    ir_f32: Vec<Vec<f32>>,
    color_u8: Vec<Vec<u8>>,
}

impl MockBufferPool {
    fn recycle_frame(&mut self, frame: MockFrame) {
        match frame.depth {
            MockDepthBuffer::U16(v) => push_recycled(&mut self.depth_u16, v),
            MockDepthBuffer::F32(v) => push_recycled(&mut self.depth_f32, v),
        }
        if let Some(ir) = frame.ir {
            match ir {
                MockIrBuffer::U16(v) => push_recycled(&mut self.ir_u16, v),
                MockIrBuffer::F32(v) => push_recycled(&mut self.ir_f32, v),
            }
        }
        if let Some((_, color)) = frame.color {
            match color {
                MockColorBuffer::Rgb24(v)
                | MockColorBuffer::Bgrx32(v)
                | MockColorBuffer::Rgba8(v) => {
                    push_recycled(&mut self.color_u8, v);
                }
            }
        }
    }

    fn copy_depth_u16(&mut self, src: &[u16]) -> MockDepthBuffer {
        MockDepthBuffer::U16(copy_into_recycled(&mut self.depth_u16, src))
    }

    fn copy_depth_f32(&mut self, src: &[f32]) -> MockDepthBuffer {
        MockDepthBuffer::F32(copy_into_recycled(&mut self.depth_f32, src))
    }

    fn copy_ir_u16(&mut self, src: &[u16]) -> MockIrBuffer {
        MockIrBuffer::U16(copy_into_recycled(&mut self.ir_u16, src))
    }

    fn copy_ir_f32(&mut self, src: &[f32]) -> MockIrBuffer {
        MockIrBuffer::F32(copy_into_recycled(&mut self.ir_f32, src))
    }

    fn copy_color_u8(&mut self, src: &[u8]) -> Vec<u8> {
        copy_into_recycled(&mut self.color_u8, src)
    }
}

fn push_recycled<T>(pool: &mut Vec<Vec<T>>, mut buf: Vec<T>) {
    if pool.len() < MAX_RECYCLED_MOCK_BUFS && buf.capacity() > 0 {
        buf.clear();
        pool.push(buf);
    }
}

fn copy_into_recycled<T: Copy>(pool: &mut Vec<Vec<T>>, src: &[T]) -> Vec<T> {
    let mut buf = pool.pop().unwrap_or_else(|| Vec::with_capacity(src.len()));
    buf.clear();
    buf.extend_from_slice(src);
    buf
}

/// Offline / test [`DepthSource`] replaying pre-loaded or synthetic frames (`KINT` `.cdump` or
/// procedural depth) with zero per-frame allocations during emission and bounded buffer recycling
/// across streaming push/poll loops.
pub struct MockDepthSource {
    metadata: SensorMetadata,
    streaming: bool,
    queue: VecDeque<MockFrame>,
    pool: MockBufferPool,
    depth_cb: Option<DepthCallback>,
    color_cb: Option<ColorCallback>,
}

impl MockDepthSource {
    /// Construct a new offline mock source for `generation` with optional known intrinsics.
    #[must_use]
    pub fn new(
        generation: SensorGeneration,
        serial: impl Into<String>,
        depth_intrinsics: Option<DepthIntrinsics>,
        color_dimensions: Option<FrameDimensions>,
    ) -> Self {
        Self {
            metadata: SensorMetadata {
                generation,
                serial: serial.into(),
                firmware_version: Some("mock-1.0".to_owned()),
                depth_dimensions: generation.default_depth_dimensions(),
                color_dimensions,
                depth_intrinsics,
                #[cfg(feature = "v1")]
                v1_zero_plane: None,
                #[cfg(feature = "v1")]
                v1_reg_info: None,
                #[cfg(feature = "v1")]
                v1_reg_pad_info: None,
                #[cfg(feature = "v2")]
                v2_ir_params: None,
                #[cfg(feature = "v2")]
                v2_color_params: None,
            },
            streaming: false,
            queue: VecDeque::new(),
            pool: MockBufferPool::default(),
            depth_cb: None,
            color_cb: None,
        }
    }

    /// Update depth dimensions exposed by [`Self::metadata`].
    pub const fn set_depth_dimensions(&mut self, dims: FrameDimensions) {
        self.metadata.depth_dimensions = dims;
    }

    /// Update optional color dimensions exposed by [`Self::metadata`].
    pub const fn set_color_dimensions(&mut self, dims: Option<FrameDimensions>) {
        self.metadata.color_dimensions = dims;
    }

    /// Update optional depth intrinsics exposed by [`Self::metadata`].
    pub const fn set_depth_intrinsics(&mut self, intrinsics: Option<DepthIntrinsics>) {
        self.metadata.depth_intrinsics = intrinsics;
    }

    /// Push a frame onto the FIFO playback queue.
    pub fn push_frame(&mut self, frame: MockFrame) {
        self.queue.push_back(frame);
    }

    /// Push a frame copied from borrowed pixel slices, reusing previously emitted frame buffers
    /// from the internal pool so streaming push/poll loops perform zero per-frame heap allocations
    /// after warmup.
    ///
    /// # Errors
    ///
    /// Returns [`OpenKinectError::UnsupportedBackend`] if `depth` is [`DepthPixels::PackedU8`],
    /// `ir` is [`IrPixels::U8`], or `color` is [`ColorPixels::Raw`].
    pub fn push_frame_from_slices(
        &mut self,
        depth_dimensions: FrameDimensions,
        depth: DepthPixels<'_>,
        ir: Option<IrPixels<'_>>,
        color: Option<(FrameDimensions, ColorPixels<'_>)>,
        timestamp: FrameTimestamp,
    ) -> Result<(), OpenKinectError> {
        let depth_buf = match depth {
            DepthPixels::MillimetersU16(s) => self.pool.copy_depth_u16(s),
            DepthPixels::MillimetersF32(s) => self.pool.copy_depth_f32(s),
            DepthPixels::PackedU8(_) => {
                return Err(OpenKinectError::UnsupportedBackend(
                    "MockDepthSource requires MillimetersU16 or MillimetersF32 depth".into(),
                ));
            }
        };
        let ir_buf = match ir {
            None => None,
            Some(IrPixels::U16(s)) => Some(self.pool.copy_ir_u16(s)),
            Some(IrPixels::F32(s)) => Some(self.pool.copy_ir_f32(s)),
            Some(IrPixels::U8(_)) => {
                return Err(OpenKinectError::UnsupportedBackend(
                    "MockDepthSource requires U16 or F32 IR buffers".into(),
                ));
            }
        };
        let color_buf = match color {
            None => None,
            Some((dims, ColorPixels::Rgb24(bytes))) => {
                Some((dims, MockColorBuffer::Rgb24(self.pool.copy_color_u8(bytes))))
            }
            Some((dims, ColorPixels::Bgrx32(bytes))) => Some((
                dims,
                MockColorBuffer::Bgrx32(self.pool.copy_color_u8(bytes)),
            )),
            Some((dims, ColorPixels::Rgba8(bytes))) => {
                Some((dims, MockColorBuffer::Rgba8(self.pool.copy_color_u8(bytes))))
            }
            Some((_, ColorPixels::Raw(_))) => {
                return Err(OpenKinectError::UnsupportedBackend(
                    "MockDepthSource requires Rgb24, Bgrx32, or Rgba8 color buffers".into(),
                ));
            }
        };
        self.queue.push_back(MockFrame {
            depth_dimensions,
            depth: depth_buf,
            ir: ir_buf,
            color: color_buf,
            timestamp,
        });
        Ok(())
    }

    /// Number of queued frames remaining.
    #[must_use]
    pub fn queued_frames(&self) -> usize {
        self.queue.len()
    }
}

impl DepthSource for MockDepthSource {
    fn generation(&self) -> SensorGeneration {
        self.metadata.generation
    }

    fn metadata(&self) -> &SensorMetadata {
        &self.metadata
    }

    fn is_streaming(&self) -> bool {
        self.streaming
    }

    fn start(&mut self) -> Result<(), OpenKinectError> {
        if self.streaming {
            return Err(OpenKinectError::InvalidState("mock source already started"));
        }
        self.streaming = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<(), OpenKinectError> {
        self.streaming = false;
        Ok(())
    }

    fn poll_events(&mut self, _timeout: Option<Duration>) -> Result<(), OpenKinectError> {
        if !self.streaming {
            return Err(OpenKinectError::InvalidState(
                "mock source is not streaming",
            ));
        }
        let Some(frame) = self.queue.pop_front() else {
            return Ok(());
        };

        if let Some(cb) = self.depth_cb.as_mut() {
            let pixels = match &frame.depth {
                MockDepthBuffer::U16(v) => DepthPixels::MillimetersU16(v),
                MockDepthBuffer::F32(v) => DepthPixels::MillimetersF32(v),
            };
            let ir = frame.ir.as_ref().map(|ir_buf| match ir_buf {
                MockIrBuffer::U16(v) => IrPixels::U16(v),
                MockIrBuffer::F32(v) => IrPixels::F32(v),
            });
            cb(DepthFrame {
                dimensions: frame.depth_dimensions,
                pixels,
                ir,
                timestamp: frame.timestamp,
            });
        }

        if let Some((dims, color_buf)) = &frame.color
            && let Some(cb) = self.color_cb.as_mut()
        {
            let pixels = match color_buf {
                MockColorBuffer::Rgb24(v) => ColorPixels::Rgb24(v),
                MockColorBuffer::Bgrx32(v) => ColorPixels::Bgrx32(v),
                MockColorBuffer::Rgba8(v) => ColorPixels::Rgba8(v),
            };
            cb(ColorFrame {
                dimensions: *dims,
                pixels,
                timestamp: frame.timestamp,
            });
        }

        self.pool.recycle_frame(frame);
        Ok(())
    }

    fn set_depth_callback(&mut self, cb: DepthCallback) {
        self.depth_cb = Some(cb);
    }

    fn set_color_callback(&mut self, cb: ColorCallback) {
        self.color_cb = Some(cb);
    }

    fn clear_depth_callback(&mut self) {
        self.depth_cb = None;
    }

    fn clear_color_callback(&mut self) {
        self.color_cb = None;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn mock_source_recycles_buffers_zero_alloc_and_supports_clearing_callbacks()
    -> Result<(), Box<dyn std::error::Error>> {
        let dims = FrameDimensions::new(8, 6);
        let npix = 48_usize;
        let mut mock = MockDepthSource::new(SensorGeneration::V2, "recycle-test", None, Some(dims));

        let seen_addrs = Arc::new(Mutex::new(Vec::<(usize, usize, usize)>::new()));
        let depth_ptr_cell = Arc::new(Mutex::new(0_usize));
        let ir_ptr_cell = Arc::new(Mutex::new(0_usize));
        let color_count = Arc::new(Mutex::new(0_usize));

        let cb_depth_ptr = Arc::clone(&depth_ptr_cell);
        let cb_ir_ptr = Arc::clone(&ir_ptr_cell);
        mock.set_depth_callback(Box::new(move |frame| {
            if let Some(s) = frame.pixels.as_mm_f32()
                && let Ok(mut g) = cb_depth_ptr.lock()
            {
                *g = s.as_ptr() as usize;
            }
            if let Some(ir) = frame.ir.and_then(IrPixels::as_f32)
                && let Ok(mut g) = cb_ir_ptr.lock()
            {
                *g = ir.as_ptr() as usize;
            }
        }));

        let c_addrs = Arc::clone(&seen_addrs);
        let read_depth_ptr = Arc::clone(&depth_ptr_cell);
        let read_ir_ptr = Arc::clone(&ir_ptr_cell);
        let c_cnt = Arc::clone(&color_count);
        mock.set_color_callback(Box::new(move |frame| {
            let color_ptr = frame.pixels.as_bgrx32().map_or(0, |s| s.as_ptr() as usize);
            let dp = read_depth_ptr.lock().map_or(0, |g| *g);
            let ip = read_ir_ptr.lock().map_or(0, |g| *g);
            if let Ok(mut list) = c_addrs.lock() {
                list.push((dp, ip, color_ptr));
            }
            if let Ok(mut cnt) = c_cnt.lock() {
                *cnt += 1;
            }
        }));

        let depth = vec![1200.0_f32; npix];
        let ir = vec![300.0_f32; npix];
        let bgrx = vec![42_u8; npix * 4];

        mock.start()?;
        for seq in 0..6_u32 {
            mock.push_frame_from_slices(
                dims,
                DepthPixels::MillimetersF32(&depth),
                Some(IrPixels::F32(&ir)),
                Some((dims, ColorPixels::Bgrx32(&bgrx))),
                FrameTimestamp {
                    device_ticks: u64::from(seq),
                    monotonic_ns: Some(u64::from(seq) * 1000),
                    sequence: Some(seq),
                },
            )?;
            mock.poll_events(Some(Duration::ZERO))?;
        }

        let addrs = seen_addrs.lock().map_err(|_| "poisoned")?.clone();
        assert_eq!(addrs.len(), 6);
        assert!(addrs[0].0 != 0 && addrs[0].1 != 0 && addrs[0].2 != 0);
        // Every frame after warmup reuses the exact same recycled backing Vec buffers.
        for pair in &addrs[1..] {
            assert_eq!(*pair, addrs[0]);
        }

        // Clearing callbacks stops further delivery cleanly.
        mock.clear_depth_callback();
        mock.clear_color_callback();
        mock.push_frame_from_slices(
            dims,
            DepthPixels::MillimetersF32(&depth),
            None,
            Some((dims, ColorPixels::Rgba8(&bgrx))),
            FrameTimestamp::default(),
        )?;
        mock.poll_events(Some(Duration::ZERO))?;
        assert_eq!(*color_count.lock().map_err(|_| "poisoned")?, 6);

        // Verify Rgba8 mock frame delivery preserves format zero-copy.
        let saw_rgba = Arc::new(Mutex::new(false));
        let saw_rgba_cb = Arc::clone(&saw_rgba);
        mock.set_color_callback(Box::new(move |frame| {
            if let Some(bytes) = frame.pixels.as_rgba8()
                && bytes.len() == npix * 4
                && bytes[0] == 42
                && let Ok(mut flag) = saw_rgba_cb.lock()
            {
                *flag = true;
            }
        }));
        mock.push_frame_from_slices(
            dims,
            DepthPixels::MillimetersF32(&depth),
            None,
            Some((dims, ColorPixels::Rgba8(&bgrx))),
            FrameTimestamp::default(),
        )?;
        mock.poll_events(Some(Duration::ZERO))?;
        assert!(*saw_rgba.lock().map_err(|_| "poisoned")?);

        // Unsupported raw/packed variants return typed errors.
        assert!(matches!(
            mock.push_frame_from_slices(
                dims,
                DepthPixels::PackedU8(&[1, 2, 3]),
                None,
                None,
                FrameTimestamp::default(),
            ),
            Err(OpenKinectError::UnsupportedBackend(_))
        ));
        mock.stop()?;
        Ok(())
    }
}
