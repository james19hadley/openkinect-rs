#![forbid(unsafe_code)]

use core::future::Future;
use std::num::NonZeroU64;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Wake, Waker};

use crate::error::Freenect2Error;
use crate::tof_cpu::{
    DEPTH_LUT_SIZE, DEPTH_MIN_PACKET_BYTES, DepthProcessorConfig, DepthProcessorParams,
};
use crate::types::DEPTH_PIXELS;

pub(crate) const FRAME_F32_BYTES: u64 = (DEPTH_PIXELS * 4) as u64;
const P0_SCALE_RAD: f64 = 0.000_031 * std::f64::consts::PI;
/// 3 × `512 * 424` packed `u16` `p0` tables (`1_302_528` bytes = `1.24 MiB`).
/// Packed as two `u16`s per `u32` word.
const P0_PACKED_U32_COUNT: usize = (DEPTH_PIXELS * 3) / 2;
const P0_PACKED_BYTES: u64 = (P0_PACKED_U32_COUNT * 4) as u64;
/// Exact interleaved `65536 × 3` `vec2<f32>` LUT (`1_572_864` bytes = `1.50 MiB`):
/// `trig_lut[p0_u16 * 3 + sub] = (cos(p0 + phase[sub]), sin(-(p0 + phase[sub])))`.
/// All 3 sub-phases for a given `p0_u16` reside in 24 contiguous bytes (single 32B L1 cache
/// sector), reducing static trig footprint by 5.7× vs `15.63 MiB` expanded tables while being
/// **0-ULP bit-identical** to `CpuDepthPacketProcessor` and C++ `libfreenect2` across every
/// single `(p0_u16, phase_in_rad[sub])` value on every GPU compiler.
const TRIG_LUT_ENTRIES: usize = 65_536;
const TRIG_LUT_BYTES: u64 = (TRIG_LUT_ENTRIES * 3 * 8) as u64;
/// 3 × `512 * 424` `vec2<f32>` complex `(a, b)` Stage 1 outputs (`5.21 MiB`).
const STAGE1_AB_BYTES: u64 = (DEPTH_PIXELS * 3 * 8) as u64;
const VEC2_F32_FRAME_BYTES: u64 = (DEPTH_PIXELS * 8) as u64;
const LUT_F32_BYTES: u64 = (DEPTH_LUT_SIZE * 4) as u64;
const PACKET_UPLOAD_BYTES: u64 = DEPTH_MIN_PACKET_BYTES as u64;
const PARAMS_UNIFORM_BYTES: usize = 11 * 16;

pub(crate) const MAP_PENDING: u8 = 0;
pub(crate) const MAP_OK: u8 = 1;
pub(crate) const MAP_ERR: u8 = 2;

pub(super) static NEXT_DEVICE_TOKEN: AtomicU64 = AtomicU64::new(1);
static WGPU_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Configuration for selecting a `wgpu` GPU adapter for
/// [`WgpuDepthPacketProcessor`](super::WgpuDepthPacketProcessor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgpuBackendOptions {
    /// Enabled `wgpu` backend mask (defaults to `wgpu::Backends::all()`).
    pub backends: wgpu::Backends,
    /// Power preference when requesting a GPU adapter.
    pub power_preference: wgpu::PowerPreference,
    /// Allow fallback software adapters (e.g., `llvmpipe` / `SwiftShader`) when no hardware GPU is present.
    pub force_fallback_adapter: bool,
}

impl Default for WgpuBackendOptions {
    fn default() -> Self {
        Self {
            backends: wgpu::Backends::all(),
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
        }
    }
}

pub(super) struct DirectOutBuffers {
    pub(super) ir: [wgpu::Buffer; 2],
    pub(super) depth: [wgpu::Buffer; 2],
}

pub(super) struct GpuBuffers {
    pub(super) lut11to16: wgpu::Buffer,
    pub(super) table_xz: wgpu::Buffer,
    pub(super) p0_packed: wgpu::Buffer,
    pub(super) trig_lut: wgpu::Buffer,
    pub(super) params: wgpu::Buffer,
    pub(super) packets: [wgpu::Buffer; 2],
    pub(super) stage1_ab: wgpu::Buffer,
    pub(super) depth_ir_edge: wgpu::Buffer,
    pub(super) ir_out: wgpu::Buffer,
    pub(super) depth_out: wgpu::Buffer,
    pub(super) direct_out: Option<DirectOutBuffers>,
    pub(super) out_staging: Option<[wgpu::Buffer; 2]>,
}

impl GpuBuffers {
    pub(super) fn allocate(device: &wgpu::Device, use_mpb: bool) -> Self {
        use wgpu::BufferUsages as U;
        let sb = |label, size, usage| create_storage_buf(device, label, size, usage);
        let make_pkt = |label| {
            if use_mpb {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: PACKET_UPLOAD_BYTES,
                    usage: U::MAP_WRITE | U::STORAGE,
                    mapped_at_creation: true,
                })
            } else {
                sb(label, PACKET_UPLOAD_BYTES, U::STORAGE | U::COPY_DST)
            }
        };
        let (direct_out, out_staging) = if use_mpb {
            (
                Some(DirectOutBuffers {
                    ir: [
                        sb("direct-ir-0", FRAME_F32_BYTES, U::MAP_READ | U::STORAGE),
                        sb("direct-ir-1", FRAME_F32_BYTES, U::MAP_READ | U::STORAGE),
                    ],
                    depth: [
                        sb("direct-depth-0", FRAME_F32_BYTES, U::MAP_READ | U::STORAGE),
                        sb("direct-depth-1", FRAME_F32_BYTES, U::MAP_READ | U::STORAGE),
                    ],
                }),
                None,
            )
        } else {
            (
                None,
                Some([
                    sb(
                        "out_staging-0",
                        FRAME_F32_BYTES * 2,
                        U::MAP_READ | U::COPY_DST,
                    ),
                    sb(
                        "out_staging-1",
                        FRAME_F32_BYTES * 2,
                        U::MAP_READ | U::COPY_DST,
                    ),
                ]),
            )
        };
        Self {
            lut11to16: sb("lut11to16", LUT_F32_BYTES, U::STORAGE | U::COPY_DST),
            table_xz: sb("xz_table", VEC2_F32_FRAME_BYTES, U::STORAGE | U::COPY_DST),
            p0_packed: sb("p0_packed", P0_PACKED_BYTES, U::STORAGE | U::COPY_DST),
            trig_lut: sb("trig_lut", TRIG_LUT_BYTES, U::STORAGE | U::COPY_DST),
            params: sb(
                "params",
                PARAMS_UNIFORM_BYTES as u64,
                U::UNIFORM | U::COPY_DST,
            ),
            packets: [make_pkt("packet-0"), make_pkt("packet-1")],
            stage1_ab: sb("stage1_ab", STAGE1_AB_BYTES, U::STORAGE),
            depth_ir_edge: sb("depth_ir_edge", VEC2_F32_FRAME_BYTES, U::STORAGE),
            ir_out: sb("ir_out", FRAME_F32_BYTES, U::STORAGE | U::COPY_SRC),
            depth_out: sb("depth_out", FRAME_F32_BYTES, U::STORAGE | U::COPY_SRC),
            direct_out,
            out_staging,
        }
    }
}

pub(crate) fn block_on<F: Future>(fut: F) -> F::Output {
    struct ThreadWaker(std::thread::Thread);

    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::park(),
        }
    }
}

#[cfg(test)]
pub(crate) fn lock_gpu_test() -> std::sync::MutexGuard<'static, ()> {
    static GPU_TEST_SERIAL: Mutex<()> = Mutex::new(());
    GPU_TEST_SERIAL
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn request_adapter_and_device(
    options: WgpuBackendOptions,
) -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), Freenect2Error> {
    let _init_guard = WGPU_INIT_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    inst_desc.backends = options.backends;
    let instance = wgpu::Instance::new(inst_desc);

    let adapter = match block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: options.power_preference,
        force_fallback_adapter: options.force_fallback_adapter,
        compatible_surface: None,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(primary_err) if !options.force_fallback_adapter => {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: options.power_preference,
                force_fallback_adapter: true,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
            .map_err(|fallback_err| {
                Freenect2Error::GpuAdapterUnavailable(format!(
                    "primary={primary_err}; fallback={fallback_err}"
                ))
            })?
        }
        Err(err) => return Err(Freenect2Error::GpuAdapterUnavailable(err.to_string())),
    };

    let adapter_info = adapter.get_info();
    let required_features = if adapter
        .features()
        .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
    {
        wgpu::Features::MAPPABLE_PRIMARY_BUFFERS
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("freenect2-tof-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        default_queue: wgpu::QueueDescriptor {
            label: Some("freenect2-tof-queue"),
        },
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .map_err(|e| Freenect2Error::GpuDeviceRequest(e.to_string()))?;

    Ok((device, queue, adapter_info))
}

pub(super) fn upload_p0_tables(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    p0_table0: &[u16],
    p0_table1: &[u16],
    p0_table2: &[u16],
) {
    if let Some(size) = NonZeroU64::new(P0_PACKED_BYTES)
        && let Some(mut view) = queue.write_buffer_with(buf, 0, size)
    {
        let tables: [&[u16]; 3] = [p0_table0, p0_table1, p0_table2];
        let (dst_words, _) = view.slice(..).into_chunks::<4>();
        dst_words.write_iter(tables.into_iter().flat_map(|table| {
            table
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[lo, hi]| (u32::from(lo) | (u32::from(hi) << 16)).to_le_bytes())
        }));
    }
}

#[allow(clippy::cast_possible_truncation)]
pub(super) fn upload_trig_lut(queue: &wgpu::Queue, buf: &wgpu::Buffer, phase: [f32; 3]) {
    if let Some(size) = NonZeroU64::new(TRIG_LUT_BYTES)
        && let Some(mut view) = queue.write_buffer_with(buf, 0, size)
    {
        let (dst_pairs, _) = view.slice(..).into_chunks::<8>();
        dst_pairs.write_iter((0..TRIG_LUT_ENTRIES).flat_map(|p0_val| {
            // Exact f64 -> f32 narrowing matching `fill_trig_table` and C++ `libfreenect2`.
            let p0 = (-f64::from(u16::try_from(p0_val).unwrap_or(0)) * P0_SCALE_RAD) as f32;
            (0..3).map(move |sub| {
                let tmp = p0 + phase[sub];
                let cb = tmp.cos().to_le_bytes();
                let sb = (-tmp).sin().to_le_bytes();
                [cb[0], cb[1], cb[2], cb[3], sb[0], sb[1], sb[2], sb[3]]
            })
        }));
    }
}

pub(super) fn upload_xz_tables(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    x_table: &[f32],
    z_table: &[f32],
) {
    if let Some(size) = NonZeroU64::new(VEC2_F32_FRAME_BYTES)
        && let Some(mut view) = queue.write_buffer_with(buf, 0, size)
    {
        let (dst_pairs, _) = view.slice(..).into_chunks::<8>();
        dst_pairs.write_iter(x_table.iter().zip(z_table.iter()).map(|(&x, &z)| {
            let xb = x.to_le_bytes();
            let zb = z.to_le_bytes();
            [xb[0], xb[1], xb[2], xb[3], zb[0], zb[1], zb[2], zb[3]]
        }));
    }
}

pub(super) fn upload_lut(queue: &wgpu::Queue, buf: &wgpu::Buffer, lut: &[i16]) {
    if let Some(size) = NonZeroU64::new(LUT_F32_BYTES)
        && let Some(mut view) = queue.write_buffer_with(buf, 0, size)
    {
        let (dst_chunks, _) = view.slice(..).into_chunks::<4>();
        dst_chunks.write_iter(lut.iter().map(|&v| f32::from(v).to_le_bytes()));
    }
}

pub(super) fn write_params_uniform(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    p: &DepthProcessorParams,
    config: &DepthProcessorConfig,
    emit_ir: bool,
) {
    let words: [u32; 44] = [
        p.ab_multiplier.to_bits(),
        p.ab_multiplier_per_frq[0].to_bits(),
        p.ab_multiplier_per_frq[1].to_bits(),
        p.ab_multiplier_per_frq[2].to_bits(),
        p.phase_in_rad[0].to_bits(),
        p.phase_in_rad[1].to_bits(),
        p.phase_in_rad[2].to_bits(),
        p.ab_output_multiplier.to_bits(),
        p.joint_bilateral_ab_threshold.to_bits(),
        p.joint_bilateral_max_edge.to_bits(),
        p.joint_bilateral_exp.to_bits(),
        p.phase_offset.to_bits(),
        p.gaussian_kernel[0].to_bits(),
        p.gaussian_kernel[1].to_bits(),
        p.gaussian_kernel[2].to_bits(),
        p.gaussian_kernel[3].to_bits(),
        p.gaussian_kernel[4].to_bits(),
        p.gaussian_kernel[5].to_bits(),
        p.gaussian_kernel[6].to_bits(),
        p.gaussian_kernel[7].to_bits(),
        p.gaussian_kernel[8].to_bits(),
        p.unambiguous_dist.to_bits(),
        p.individual_ab_threshold.to_bits(),
        p.ab_threshold.to_bits(),
        p.ab_confidence_slope.to_bits(),
        p.ab_confidence_offset.to_bits(),
        p.min_dealias_confidence.to_bits(),
        p.max_dealias_confidence.to_bits(),
        p.edge_ab_avg_min_value.to_bits(),
        p.edge_ab_std_dev_threshold.to_bits(),
        p.edge_close_delta_threshold.to_bits(),
        p.edge_far_delta_threshold.to_bits(),
        p.edge_max_delta_threshold.to_bits(),
        p.edge_avg_delta_threshold.to_bits(),
        p.max_edge_count.to_bits(),
        p.min_depth.to_bits(),
        p.max_depth.to_bits(),
        0,
        0,
        0,
        u32::from(config.enable_bilateral_filter),
        u32::from(config.enable_edge_aware_filter),
        u32::from(emit_ir),
        0,
    ];
    let mut bytes = [0_u8; PARAMS_UNIFORM_BYTES];
    let (byte_chunks, _) = bytes.as_chunks_mut::<4>();
    for (dst, &w) in byte_chunks.iter_mut().zip(words.iter()) {
        *dst = w.to_le_bytes();
    }
    queue.write_buffer(buf, 0, &bytes);
}

pub(crate) fn write_le_f32_buffer(queue: &wgpu::Queue, buf: &wgpu::Buffer, src: &[f32]) {
    let byte_len = (src.len() * 4) as u64;
    if let Some(size) = NonZeroU64::new(byte_len)
        && let Some(mut view) = queue.write_buffer_with(buf, 0, size)
    {
        let (dst_chunks, _) = view.slice(..).into_chunks::<4>();
        dst_chunks.write_iter(src.iter().map(|&v| v.to_le_bytes()));
    }
}

pub(crate) fn write_le_u32_buffer(queue: &wgpu::Queue, buf: &wgpu::Buffer, src: &[u32]) {
    let byte_len = (src.len() * 4) as u64;
    if let Some(size) = NonZeroU64::new(byte_len)
        && let Some(mut view) = queue.write_buffer_with(buf, 0, size)
    {
        let (dst_chunks, _) = view.slice(..).into_chunks::<4>();
        dst_chunks.write_iter(src.iter().map(|&v| v.to_le_bytes()));
    }
}

pub(crate) fn write_le_i32_buffer(queue: &wgpu::Queue, buf: &wgpu::Buffer, src: &[i32]) {
    let byte_len = (src.len() * 4) as u64;
    if let Some(size) = NonZeroU64::new(byte_len)
        && let Some(mut view) = queue.write_buffer_with(buf, 0, size)
    {
        let (dst_chunks, _) = view.slice(..).into_chunks::<4>();
        dst_chunks.write_iter(src.iter().map(|&v| v.to_le_bytes()));
    }
}

pub(crate) fn copy_le_f32_slice(src: &[u8], dst: &mut [f32]) {
    let (src_chunks, _) = src.as_chunks::<4>();
    for (out, &chunk) in dst.iter_mut().zip(src_chunks.iter()) {
        *out = f32::from_le_bytes(chunk);
    }
}

pub(crate) fn create_storage_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}
