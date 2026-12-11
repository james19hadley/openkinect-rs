#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::error::Freenect2Error;
use crate::registration::{BIGDEPTH_PIXELS, REGISTERED_FRAME_BYTES, Registration};
use crate::tof_wgpu::{
    FRAME_F32_BYTES, MAP_ERR, MAP_OK, MAP_PENDING, WgpuBackendOptions, WgpuDepthPacketProcessor,
    copy_le_f32_slice, create_pipeline_from_source, create_storage_buf, make_bind_group,
    request_adapter_and_device, write_le_f32_buffer,
};
use crate::types::{
    COLOR_FRAME_BYTES, COLOR_PIXELS, ColorCameraParams, DEPTH_PIXELS, IrCameraParams,
};

const WORKGROUP_SIZE: u32 = 256;
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_DEPTH: u32 = (DEPTH_PIXELS as u32) / WORKGROUP_SIZE;
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_COLOR: u32 = (COLOR_PIXELS as u32) / WORKGROUP_SIZE;
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_BIGDEPTH: u32 = (BIGDEPTH_PIXELS as u32) / WORKGROUP_SIZE;

const COLOR_U32_BYTES: u64 = (COLOR_PIXELS * 4) as u64;
const BIGDEPTH_F32_BYTES: u64 = (BIGDEPTH_PIXELS * 4) as u64;
const REG_PARAMS_BYTES: usize = 32;
const FILTER_TOLERANCE: f32 = 0.01_f32;

const WGSL_REG_UNDISTORT: &str = r"
const DEPTH_PIXELS: u32 = 217088u;

@group(0) @binding(0) var<storage, read> distort_map_u32: array<u32>;
@group(0) @binding(1) var<storage, read> depth_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> undistorted_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= DEPTH_PIXELS) {
        return;
    }
    let d_idx = distort_map_u32[i];
    if (d_idx < DEPTH_PIXELS) {
        undistorted_out[i] = depth_in[d_idx];
    } else {
        undistorted_out[i] = 0.0;
    }
}
";

const WGSL_REG_CLEAR_POINT_MIN: &str = r"
const COLOR_PIXELS: u32 = 2073600u;
const POS_INF_BITS: u32 = 0x7F800000u;

@group(0) @binding(0) var<storage, read_write> point_min: array<atomic<u32>>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= COLOR_PIXELS) {
        return;
    }
    atomicStore(&point_min[i], POS_INF_BITS);
}
";

const WGSL_REG_PROJECT: &str = r"
struct RegParams {
    // x = color.fx, y = color.cx + 0.5, z = color.shift_m, w = FILTER_TOLERANCE
    color_proj: vec4<f32>,
    // x = enable_filter (0 or 1)
    flags: vec4<u32>,
}

const DEPTH_PIXELS: u32 = 217088u;
const COLOR_PIXELS_I32: i32 = 2073600;
const INVALID_ROW_OFF: i32 = -2147483647 - 1;

@group(0) @binding(0) var<uniform> params: RegParams;
@group(0) @binding(1) var<storage, read> distort_map_u32: array<u32>;
@group(0) @binding(2) var<storage, read> depth_to_color_map_x: array<f32>;
@group(0) @binding(3) var<storage, read> depth_to_color_row_off: array<i32>;
@group(0) @binding(4) var<storage, read> depth_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> undistorted_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> color_depth_map_out: array<i32>;
@group(0) @binding(7) var<storage, read_write> point_min: array<atomic<u32>>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= DEPTH_PIXELS) {
        return;
    }

    let d_idx = distort_map_u32[i];
    var z: f32 = 0.0;
    var valid_dist = false;
    if (d_idx < DEPTH_PIXELS) {
        z = depth_in[d_idx];
        valid_dist = true;
    }
    undistorted_out[i] = z;

    if (!(valid_dist && z > 0.0)) {
        color_depth_map_out[i] = -1;
        return;
    }

    let rx = (depth_to_color_map_x[i] + (params.color_proj.z / z)) * params.color_proj.x
        + params.color_proj.y;
    if (!(rx >= -2147483648.0 && rx < 2147483648.0)) {
        color_depth_map_out[i] = -1;
        return;
    }
    let cx = i32(rx);
    let row_off = depth_to_color_row_off[i];
    if (row_off == INVALID_ROW_OFF) {
        color_depth_map_out[i] = -1;
        return;
    }

    // Overflow-free exact check for `0 <= i64(row_off) + i64(cx) < COLOR_PIXELS_I32`.
    var c_off: i32 = -1;
    if (row_off >= 0) {
        if (cx >= -row_off && cx < COLOR_PIXELS_I32 - row_off) {
            c_off = row_off + cx;
        }
    } else {
        let neg_r = -row_off;
        if (cx >= neg_r) {
            let diff = cx - neg_r;
            if (diff < COLOR_PIXELS_I32) {
                c_off = diff;
            }
        }
    }
    if (c_off < 0) {
        color_depth_map_out[i] = -1;
        return;
    }
    color_depth_map_out[i] = c_off;

    if (params.flags.x != 0u) {
        // Scatter a single atomicMin into `point_min[c_off]` (15x less atomic traffic than
        // scattering the 5x3 erosion window) with a read-before-atomic L2 contention guard.
        // Positive IEEE-754 f32 bit patterns preserve exact numeric order under u32 min.
        let z_bits = bitcast<u32>(z);
        let u_off = u32(c_off);
        if (atomicLoad(&point_min[u_off]) > z_bits) {
            atomicMin(&point_min[u_off], z_bits);
        }
    }
}
";

const WGSL_REG_WRITE: &str = r"
struct RegParams {
    color_proj: vec4<f32>,
    flags: vec4<u32>,
}

const DEPTH_PIXELS: u32 = 217088u;
const COLOR_WIDTH_I32: i32 = 1920;
const COLOR_PIXELS_I32: i32 = 2073600;
const FILTER_TOLERANCE_SAFE_LO: f32 = 0.00999;

@group(0) @binding(0) var<uniform> params: RegParams;
@group(0) @binding(1) var<storage, read> rgb_in: array<u32>;
@group(0) @binding(2) var<storage, read> undistorted_in: array<f32>;
@group(0) @binding(3) var<storage, read> color_depth_map_in: array<i32>;
@group(0) @binding(4) var<storage, read> point_min: array<f32>;
@group(0) @binding(5) var<storage, read_write> registered_out: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= DEPTH_PIXELS) {
        return;
    }

    let c_off = color_depth_map_in[i];
    if (c_off < 0 || c_off >= COLOR_PIXELS_I32) {
        registered_out[i] = 0u;
        return;
    }

    let c_off_u = u32(c_off);
    if (params.flags.x != 0u) {
        let z = undistorted_in[i];
        // Gather exact 5x3 morphological min around `c_off` (`filter_map[c_off + 1920]`).
        var min_z: f32 = point_min[c_off_u];
        if (c_off >= COLOR_WIDTH_I32 + 2 && c_off < COLOR_PIXELS_I32 - COLOR_WIDTH_I32 - 2) {
            let r0 = c_off_u - 1920u;
            let r1 = c_off_u;
            let r2 = c_off_u + 1920u;
            min_z = min(min_z, min(point_min[r0 - 2u], point_min[r0 - 1u]));
            min_z = min(min_z, min(point_min[r0], min(point_min[r0 + 1u], point_min[r0 + 2u])));
            min_z = min(min_z, min(point_min[r1 - 2u], point_min[r1 - 1u]));
            min_z = min(min_z, min(point_min[r1 + 1u], point_min[r1 + 2u]));
            min_z = min(min_z, min(point_min[r2 - 2u], point_min[r2 - 1u]));
            min_z = min(min_z, min(point_min[r2], min(point_min[r2 + 1u], point_min[r2 + 2u])));
        } else {
            for (var dr: i32 = -1; dr <= 1; dr++) {
                let row_base = c_off + dr * COLOR_WIDTH_I32;
                for (var dc: i32 = -2; dc <= 2; dc++) {
                    let q = row_base + dc;
                    if (q >= 0 && q < COLOR_PIXELS_I32) {
                        min_z = min(min_z, point_min[u32(q)]);
                    }
                }
            }
        }
        let diff = z - min_z;
        let occluded = !(diff < FILTER_TOLERANCE_SAFE_LO * z)
            && ((diff / z) > params.color_proj.w);
        if (occluded) {
            registered_out[i] = 0u;
            return;
        }
    }

    registered_out[i] = rgb_in[c_off_u];
}
";

const WGSL_REG_BIGDEPTH: &str = r"
const COLOR_WIDTH_I32: i32 = 1920;
const COLOR_PIXELS_I32: i32 = 2073600;
const BIGDEPTH_PIXELS: u32 = 2077440u;

@group(0) @binding(0) var<storage, read> point_min: array<f32>;
@group(0) @binding(1) var<storage, read_write> bigdepth_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p_u = gid.x;
    if (p_u >= BIGDEPTH_PIXELS) {
        return;
    }
    let p = i32(p_u);
    var min_z: f32 = bitcast<f32>(0x7F800000u);
    for (var r: i32 = 0; r <= 2; r++) {
        let row_base = p - r * COLOR_WIDTH_I32;
        for (var c: i32 = -2; c <= 2; c++) {
            let q = row_base - c;
            if (q >= 0 && q < COLOR_PIXELS_I32) {
                min_z = min(min_z, point_min[u32(q)]);
            }
        }
    }
    bigdepth_out[p_u] = min_z;
}
";

#[inline]
fn check_buf_len(expected: usize, actual: usize) -> Result<(), Freenect2Error> {
    if actual != expected {
        return Err(Freenect2Error::InvalidBufferLength { expected, actual });
    }
    Ok(())
}

fn pack_reg_params(color: &ColorCameraParams, enable_filter: bool) -> [u8; REG_PARAMS_BYTES] {
    let words: [u32; 8] = [
        color.fx.to_bits(),
        (color.cx + 0.5_f32).to_bits(),
        color.shift_m.to_bits(),
        FILTER_TOLERANCE.to_bits(),
        u32::from(enable_filter),
        0,
        0,
        0,
    ];
    let mut out = [0_u8; REG_PARAMS_BYTES];
    let (chunks, _) = out.as_chunks_mut::<4>();
    for (dst, &w) in chunks.iter_mut().zip(words.iter()) {
        *dst = w.to_le_bytes();
    }
    out
}

fn copy_le_i32_slice(src: &[u8], dst: &mut [i32]) {
    let (src_chunks, _) = src.as_chunks::<4>();
    for (out, &chunk) in dst.iter_mut().zip(src_chunks.iter()) {
        *out = i32::from_le_bytes(chunk);
    }
}

struct RegGpuBuffers {
    params_unfiltered: wgpu::Buffer,
    params_filtered: wgpu::Buffer,
    distort_map_u32: wgpu::Buffer,
    depth_to_color_map_x: wgpu::Buffer,
    depth_to_color_row_off: wgpu::Buffer,
    depth_in: wgpu::Buffer,
    rgb_in: wgpu::Buffer,
    undistorted_out: wgpu::Buffer,
    color_depth_map_out: wgpu::Buffer,
    point_min: wgpu::Buffer,
    bigdepth_out: wgpu::Buffer,
    registered_out: wgpu::Buffer,
    // Packed readback slots: [0]=undistorted, [1]=registered, [2]=color_depth_map, [3]=ir
    out_staging: wgpu::Buffer,
    bigdepth_staging: wgpu::Buffer,
}

impl RegGpuBuffers {
    fn allocate(device: &wgpu::Device) -> Self {
        use wgpu::BufferUsages as U;
        let sb = |label, size, usage| create_storage_buf(device, label, size, usage);
        Self {
            params_unfiltered: sb(
                "reg-params-unfiltered",
                REG_PARAMS_BYTES as u64,
                U::UNIFORM | U::COPY_DST,
            ),
            params_filtered: sb(
                "reg-params-filtered",
                REG_PARAMS_BYTES as u64,
                U::UNIFORM | U::COPY_DST,
            ),
            distort_map_u32: sb("reg-distort-map", FRAME_F32_BYTES, U::STORAGE | U::COPY_DST),
            depth_to_color_map_x: sb("reg-map-x", FRAME_F32_BYTES, U::STORAGE | U::COPY_DST),
            depth_to_color_row_off: sb("reg-row-off", FRAME_F32_BYTES, U::STORAGE | U::COPY_DST),
            depth_in: sb("reg-depth-in", FRAME_F32_BYTES, U::STORAGE | U::COPY_DST),
            rgb_in: sb("reg-rgb-in", COLOR_U32_BYTES, U::STORAGE | U::COPY_DST),
            undistorted_out: sb(
                "reg-undistorted-out",
                FRAME_F32_BYTES,
                U::STORAGE | U::COPY_SRC,
            ),
            color_depth_map_out: sb("reg-cdm-out", FRAME_F32_BYTES, U::STORAGE | U::COPY_SRC),
            point_min: sb("reg-point-min", COLOR_U32_BYTES, U::STORAGE),
            bigdepth_out: sb(
                "reg-bigdepth-out",
                BIGDEPTH_F32_BYTES,
                U::STORAGE | U::COPY_SRC,
            ),
            registered_out: sb(
                "reg-registered-out",
                FRAME_F32_BYTES,
                U::STORAGE | U::COPY_SRC,
            ),
            out_staging: sb(
                "reg-out-staging",
                FRAME_F32_BYTES * 4,
                U::MAP_READ | U::COPY_DST,
            ),
            bigdepth_staging: sb(
                "reg-bigdepth-staging",
                BIGDEPTH_F32_BYTES,
                U::MAP_READ | U::COPY_DST,
            ),
        }
    }
}

struct RegGpuPipelines {
    undistort_pipeline: wgpu::ComputePipeline,
    clear_point_min_pipeline: wgpu::ComputePipeline,
    project_pipeline: wgpu::ComputePipeline,
    write_pipeline: wgpu::ComputePipeline,
    bigdepth_pipeline: wgpu::ComputePipeline,
    undistort_bg: wgpu::BindGroup,
    clear_point_min_bg: wgpu::BindGroup,
    project_bgs: [wgpu::BindGroup; 2],
    write_bgs: [wgpu::BindGroup; 2],
    bigdepth_bg: wgpu::BindGroup,
}

impl RegGpuPipelines {
    fn build(device: &wgpu::Device, bufs: &RegGpuBuffers) -> Result<Self, Freenect2Error> {
        let undistort_pipeline =
            create_pipeline_from_source(device, "reg-undistort", WGSL_REG_UNDISTORT)?;
        let clear_point_min_pipeline =
            create_pipeline_from_source(device, "reg-clear-point-min", WGSL_REG_CLEAR_POINT_MIN)?;
        let project_pipeline =
            create_pipeline_from_source(device, "reg-project", WGSL_REG_PROJECT)?;
        let write_pipeline = create_pipeline_from_source(device, "reg-write", WGSL_REG_WRITE)?;
        let bigdepth_pipeline =
            create_pipeline_from_source(device, "reg-bigdepth", WGSL_REG_BIGDEPTH)?;

        let undistort_bg = make_bind_group(
            device,
            "reg-undistort-bg",
            &undistort_pipeline,
            &[&bufs.distort_map_u32, &bufs.depth_in, &bufs.undistorted_out],
        );
        let clear_point_min_bg = make_bind_group(
            device,
            "reg-clear-point-min-bg",
            &clear_point_min_pipeline,
            &[&bufs.point_min],
        );

        let make_project_bg = |label, params| {
            make_bind_group(
                device,
                label,
                &project_pipeline,
                &[
                    params,
                    &bufs.distort_map_u32,
                    &bufs.depth_to_color_map_x,
                    &bufs.depth_to_color_row_off,
                    &bufs.depth_in,
                    &bufs.undistorted_out,
                    &bufs.color_depth_map_out,
                    &bufs.point_min,
                ],
            )
        };
        let project_bgs = [
            make_project_bg("reg-project-unfiltered-bg", &bufs.params_unfiltered),
            make_project_bg("reg-project-filtered-bg", &bufs.params_filtered),
        ];

        let make_write_bg = |label, params| {
            make_bind_group(
                device,
                label,
                &write_pipeline,
                &[
                    params,
                    &bufs.rgb_in,
                    &bufs.undistorted_out,
                    &bufs.color_depth_map_out,
                    &bufs.point_min,
                    &bufs.registered_out,
                ],
            )
        };
        let write_bgs = [
            make_write_bg("reg-write-unfiltered-bg", &bufs.params_unfiltered),
            make_write_bg("reg-write-filtered-bg", &bufs.params_filtered),
        ];
        let bigdepth_bg = make_bind_group(
            device,
            "reg-bigdepth-bg",
            &bigdepth_pipeline,
            &[&bufs.point_min, &bufs.bigdepth_out],
        );

        Ok(Self {
            undistort_pipeline,
            clear_point_min_pipeline,
            project_pipeline,
            write_pipeline,
            bigdepth_pipeline,
            undistort_bg,
            clear_point_min_bg,
            project_bgs,
            write_bgs,
            bigdepth_bg,
        })
    }
}

/// `wgpu` WGSL compute depth-to-color registration engine (`--features wgpu`).
///
/// Mirrors [`Registration`] on the GPU with zero per-frame heap or GPU allocations. Can run either
/// standalone ([`Self::new`], [`Self::apply`], [`Self::undistort_depth`]) or fused directly onto
/// the same `wgpu::Device` as [`WgpuDepthPacketProcessor`] ([`Self::from_depth_processor`],
/// [`Self::encode_apply_from_depth_buffer`], [`Self::process_and_register`]) to eliminate the
/// intermediate CPU depth readback and re-upload.
pub struct WgpuRegistration {
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_token: Option<u64>,
    adapter_info: Option<wgpu::AdapterInfo>,
    ir_params: IrCameraParams,
    color_params: ColorCameraParams,
    pipes: RegGpuPipelines,
    bufs: RegGpuBuffers,
    depth_upload_bytes: Box<[u8]>,
    out_map_status: Arc<AtomicU8>,
    bigdepth_map_status: Arc<AtomicU8>,
}

impl WgpuRegistration {
    /// Create a standalone `wgpu` registration engine on the default high-performance GPU adapter.
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or GPU adapter/device/shader creation errors.
    pub fn new(
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
    ) -> Result<Self, Freenect2Error> {
        Self::new_with_options(ir_params, color_params, WgpuBackendOptions::default())
    }

    /// Create a standalone `wgpu` registration engine with explicit adapter selection options.
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or GPU adapter/device/shader creation errors.
    pub fn new_with_options(
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
        options: WgpuBackendOptions,
    ) -> Result<Self, Freenect2Error> {
        // Validate calibration parameters before initializing a GPU device.
        let cpu_reg = Registration::new(ir_params, color_params)?;
        let (device, queue, adapter_info) = request_adapter_and_device(options)?;
        Self::from_cpu_registration(device, queue, None, Some(adapter_info), &cpu_reg)
    }

    /// Create a `wgpu` registration engine sharing the exact `wgpu::Device` and `wgpu::Queue` of
    /// `proc`, enabling single-submission zero-depth-readback chaining via
    /// [`Self::encode_apply_from_depth_buffer`] and [`Self::process_and_register`].
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or shader/pipeline compilation errors.
    pub fn from_depth_processor(
        proc: &WgpuDepthPacketProcessor,
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
    ) -> Result<Self, Freenect2Error> {
        let cpu_reg = Registration::new(ir_params, color_params)?;
        let device = wgpu::Device::clone(proc.device());
        let queue = wgpu::Queue::clone(proc.queue());
        let adapter_info = proc.adapter_info().clone();
        Self::from_cpu_registration(
            device,
            queue,
            Some(proc.device_token()),
            Some(adapter_info),
            &cpu_reg,
        )
    }

    /// Create a `wgpu` registration engine on a caller-supplied `wgpu::Device` and `wgpu::Queue`.
    ///
    /// # Errors
    ///
    /// Returns calibration validation errors or shader/pipeline compilation errors.
    pub fn with_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        ir_params: IrCameraParams,
        color_params: ColorCameraParams,
    ) -> Result<Self, Freenect2Error> {
        let cpu_reg = Registration::new(ir_params, color_params)?;
        Self::from_cpu_registration(device, queue, None, None, &cpu_reg)
    }

    fn from_cpu_registration(
        device: wgpu::Device,
        queue: wgpu::Queue,
        device_token: Option<u64>,
        adapter_info: Option<wgpu::AdapterInfo>,
        cpu_reg: &Registration,
    ) -> Result<Self, Freenect2Error> {
        let bufs = RegGpuBuffers::allocate(&device);
        let pipes = RegGpuPipelines::build(&device, &bufs)?;

        let mut upload_bytes = vec![0_u8; DEPTH_PIXELS * 4].into_boxed_slice();
        {
            let (chunks, _) = upload_bytes.as_chunks_mut::<4>();
            for (dst, &v) in chunks.iter_mut().zip(cpu_reg.distort_map_u32().iter()) {
                *dst = v.to_le_bytes();
            }
            queue.write_buffer(&bufs.distort_map_u32, 0, &upload_bytes);
        }
        write_le_f32_buffer(
            &queue,
            &mut upload_bytes,
            &bufs.depth_to_color_map_x,
            cpu_reg.depth_to_color_map_x(),
        );
        {
            let (chunks, _) = upload_bytes.as_chunks_mut::<4>();
            for (dst, &v) in chunks
                .iter_mut()
                .zip(cpu_reg.depth_to_color_row_off().iter())
            {
                *dst = v.to_le_bytes();
            }
            queue.write_buffer(&bufs.depth_to_color_row_off, 0, &upload_bytes);
        }

        let unfiltered_bytes = pack_reg_params(cpu_reg.color_params(), false);
        let filtered_bytes = pack_reg_params(cpu_reg.color_params(), true);
        queue.write_buffer(&bufs.params_unfiltered, 0, &unfiltered_bytes);
        queue.write_buffer(&bufs.params_filtered, 0, &filtered_bytes);

        Ok(Self {
            device,
            queue,
            device_token,
            adapter_info,
            ir_params: *cpu_reg.ir_params(),
            color_params: *cpu_reg.color_params(),
            pipes,
            bufs,
            depth_upload_bytes: upload_bytes,
            out_map_status: Arc::new(AtomicU8::new(MAP_PENDING)),
            bigdepth_map_status: Arc::new(AtomicU8::new(MAP_PENDING)),
        })
    }

    /// Adapter metadata, when initialized via [`Self::new`], [`Self::new_with_options`], or
    /// [`Self::from_depth_processor`].
    #[must_use]
    pub const fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter_info.as_ref()
    }

    /// IR camera parameters bound to this GPU registration instance.
    #[must_use]
    pub const fn ir_params(&self) -> &IrCameraParams {
        &self.ir_params
    }

    /// Color camera parameters bound to this GPU registration instance.
    #[must_use]
    pub const fn color_params(&self) -> &ColorCameraParams {
        &self.color_params
    }

    /// GPU-resident `512x424` `f32` undistorted depth buffer (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn undistorted_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.undistorted_out
    }

    /// GPU-resident `512x424` packed `BGRX` (`u32`) registered color buffer (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn registered_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.registered_out
    }

    /// GPU-resident `1920x1082` `f32` bigdepth buffer (`STORAGE | COPY_SRC`, updated when
    /// `enable_filter == true` and `emit_bigdepth == true`).
    #[must_use]
    pub const fn bigdepth_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.bigdepth_out
    }

    /// GPU-resident `512x424` `i32` color-depth index map (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn color_depth_map_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.color_depth_map_out
    }

    fn encode_registration_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        enable_filter: bool,
        emit_bigdepth: bool,
    ) {
        let mode = usize::from(enable_filter);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reg-project-pass"),
                timestamp_writes: None,
            });
            if enable_filter {
                pass.set_pipeline(&self.pipes.clear_point_min_pipeline);
                pass.set_bind_group(0, &self.pipes.clear_point_min_bg, &[]);
                pass.dispatch_workgroups(DISPATCH_COLOR, 1, 1);
            }
            pass.set_pipeline(&self.pipes.project_pipeline);
            pass.set_bind_group(0, &self.pipes.project_bgs[mode], &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reg-write-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.write_pipeline);
            pass.set_bind_group(0, &self.pipes.write_bgs[mode], &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);

            if enable_filter && emit_bigdepth {
                pass.set_pipeline(&self.pipes.bigdepth_pipeline);
                pass.set_bind_group(0, &self.pipes.bigdepth_bg, &[]);
                pass.dispatch_workgroups(DISPATCH_BIGDEPTH, 1, 1);
            }
        }
    }

    /// Encode GPU depth undistortion directly from a GPU-resident `512x424` `f32` depth buffer
    /// (`COPY_SRC`) on the same `wgpu::Device`, leaving results in [`Self::undistorted_buffer`].
    pub fn encode_undistort_from_depth_buffer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_buf: &wgpu::Buffer,
    ) {
        encoder.copy_buffer_to_buffer(depth_buf, 0, &self.bufs.depth_in, 0, FRAME_F32_BYTES);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reg-undistort-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipes.undistort_pipeline);
        pass.set_bind_group(0, &self.pipes.undistort_bg, &[]);
        pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
    }

    /// Upload a `1920x1080` `BGRX` color frame into the GPU-resident color buffer without
    /// dispatching compute passes.
    ///
    /// Useful when pairing with [`Self::encode_apply_gpu_resident`] in zero-readback GPU pipelines.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if `rgb_bgrx.len() != 1920 * 1080 * 4`.
    pub fn upload_rgb_bgrx(&self, rgb_bgrx: &[u8]) -> Result<(), Freenect2Error> {
        check_buf_len(COLOR_FRAME_BYTES, rgb_bgrx.len())?;
        self.queue.write_buffer(&self.bufs.rgb_in, 0, rgb_bgrx);
        Ok(())
    }

    /// Borrow the GPU-resident `1920x1080` packed `BGRX` (`u32`) color input buffer
    /// (`STORAGE | COPY_DST`), allowing external GPU decoders or uploaders to populate it directly.
    #[must_use]
    pub const fn rgb_input_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.rgb_in
    }

    /// Encode full GPU registration purely between GPU-resident buffers (`depth_buf` and
    /// [`Self::rgb_input_buffer`]), with zero CPU uploads and zero CPU readbacks.
    ///
    /// After submitting `encoder`, results live in [`Self::undistorted_buffer`],
    /// [`Self::registered_buffer`], [`Self::color_depth_map_buffer`], and (when
    /// `enable_filter && emit_bigdepth`) [`Self::bigdepth_buffer`].
    pub fn encode_apply_gpu_resident(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_buf: &wgpu::Buffer,
        enable_filter: bool,
        emit_bigdepth: bool,
    ) {
        encoder.copy_buffer_to_buffer(depth_buf, 0, &self.bufs.depth_in, 0, FRAME_F32_BYTES);
        self.encode_registration_passes(encoder, enable_filter, emit_bigdepth);
    }

    /// Encode full GPU registration directly from a GPU-resident `512x424` `f32` depth buffer
    /// (`COPY_SRC`) and a CPU `1920x1080` `BGRX` color frame, without reading results back to CPU.
    ///
    /// After submitting `encoder`, results live in [`Self::undistorted_buffer`],
    /// [`Self::registered_buffer`], [`Self::color_depth_map_buffer`], and (when
    /// `enable_filter && emit_bigdepth`) [`Self::bigdepth_buffer`].
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if `rgb_bgrx.len() != 1920 * 1080 * 4`.
    pub fn encode_apply_from_depth_buffer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_buf: &wgpu::Buffer,
        rgb_bgrx: &[u8],
        enable_filter: bool,
        emit_bigdepth: bool,
    ) -> Result<(), Freenect2Error> {
        self.upload_rgb_bgrx(rgb_bgrx)?;
        self.encode_apply_gpu_resident(encoder, depth_buf, enable_filter, emit_bigdepth);
        Ok(())
    }

    /// Undistort a `512x424` depth frame on the GPU with zero per-frame allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] or [`Freenect2Error::GpuExecution`].
    pub fn undistort_depth(
        &mut self,
        depth: &[f32],
        undistorted: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        check_buf_len(DEPTH_PIXELS, depth.len())?;
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;

        write_le_f32_buffer(
            &self.queue,
            &mut self.depth_upload_bytes,
            &self.bufs.depth_in,
            depth,
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reg-undistort-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reg-undistort-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.undistort_pipeline);
            pass.set_bind_group(0, &self.pipes.undistort_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.bufs.undistorted_out,
            0,
            &self.bufs.out_staging,
            0,
            FRAME_F32_BYTES,
        );

        let submission = self.queue.submit([encoder.finish()]);
        self.readback_single_f32(submission, undistorted)
    }

    /// Register a `1920x1080` `BGRX` color frame and `512x424` depth frame on the GPU, mirroring
    /// [`Registration::apply`] with zero per-frame allocations.
    ///
    /// When `enable_filter == false` and `bigdepth` is `Some`, `bigdepth` is length-validated and
    /// left untouched (matching [`Registration::apply`]).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] or [`Freenect2Error::GpuExecution`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        rgb_bgrx: &[u8],
        depth: &[f32],
        undistorted: &mut [f32],
        registered_bgrx: &mut [u8],
        enable_filter: bool,
        bigdepth: Option<&mut [f32]>,
        color_depth_map: Option<&mut [i32]>,
    ) -> Result<(), Freenect2Error> {
        check_buf_len(COLOR_FRAME_BYTES, rgb_bgrx.len())?;
        check_buf_len(DEPTH_PIXELS, depth.len())?;
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;
        check_buf_len(REGISTERED_FRAME_BYTES, registered_bgrx.len())?;
        if let Some(ref bd) = bigdepth {
            check_buf_len(BIGDEPTH_PIXELS, bd.len())?;
        }
        if let Some(ref cdm) = color_depth_map {
            check_buf_len(DEPTH_PIXELS, cdm.len())?;
        }

        write_le_f32_buffer(
            &self.queue,
            &mut self.depth_upload_bytes,
            &self.bufs.depth_in,
            depth,
        );
        self.queue.write_buffer(&self.bufs.rgb_in, 0, rgb_bgrx);

        let read_bigdepth = enable_filter && bigdepth.is_some();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reg-apply-encoder"),
            });
        self.encode_registration_passes(&mut encoder, enable_filter, read_bigdepth);

        self.encode_readback_copies(&mut encoder, None, color_depth_map.is_some(), read_bigdepth);

        let submission = self.queue.submit([encoder.finish()]);
        self.readback_apply_outputs(
            submission,
            None,
            undistorted,
            registered_bgrx,
            if read_bigdepth { bigdepth } else { None },
            color_depth_map,
        )
    }

    /// Execute `ToF` depth processing and RGB-D registration in a **single fused GPU submission**,
    /// eliminating intermediate CPU readback and re-upload of the raw depth map.
    ///
    /// `self` must have been created via [`Self::from_depth_processor`] from `tof`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::GpuExecution`] if `self` was not created from `tof`'s device, if `tof`
    ///   has a pending pipelined frame, or if GPU execution/mapping fails.
    /// - Calibration, packet-length, or buffer-length errors before touching GPU state.
    #[allow(clippy::too_many_arguments)]
    pub fn process_and_register(
        &mut self,
        tof: &mut WgpuDepthPacketProcessor,
        packet: &[u8],
        rgb_bgrx: &[u8],
        ir_out: Option<&mut [f32]>,
        undistorted: &mut [f32],
        registered_bgrx: &mut [u8],
        enable_filter: bool,
        bigdepth: Option<&mut [f32]>,
        color_depth_map: Option<&mut [i32]>,
    ) -> Result<(), Freenect2Error> {
        if self.device_token != Some(tof.device_token()) {
            return Err(Freenect2Error::GpuExecution(
                "WgpuRegistration must be created via WgpuRegistration::from_depth_processor(tof, ...) to fuse with tof"
                    .to_owned(),
            ));
        }
        check_buf_len(COLOR_FRAME_BYTES, rgb_bgrx.len())?;
        if let Some(ref ir) = ir_out {
            check_buf_len(DEPTH_PIXELS, ir.len())?;
        }
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;
        check_buf_len(REGISTERED_FRAME_BYTES, registered_bgrx.len())?;
        if let Some(ref bd) = bigdepth {
            check_buf_len(BIGDEPTH_PIXELS, bd.len())?;
        }
        if let Some(ref cdm) = color_depth_map {
            check_buf_len(DEPTH_PIXELS, cdm.len())?;
        }

        let read_bigdepth = enable_filter && bigdepth.is_some();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tof-and-reg-fused-encoder"),
            });
        tof.encode_frame(&mut encoder, packet)?;
        self.encode_apply_from_depth_buffer(
            &mut encoder,
            tof.depth_buffer(),
            rgb_bgrx,
            enable_filter,
            read_bigdepth,
        )?;

        let ir_buf = ir_out.as_ref().map(|_| tof.ir_buffer());
        self.encode_readback_copies(
            &mut encoder,
            ir_buf,
            color_depth_map.is_some(),
            read_bigdepth,
        );

        let submission = self.queue.submit([encoder.finish()]);
        self.readback_apply_outputs(
            submission,
            ir_out,
            undistorted,
            registered_bgrx,
            if read_bigdepth { bigdepth } else { None },
            color_depth_map,
        )
    }

    fn encode_readback_copies(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ir_src: Option<&wgpu::Buffer>,
        need_cdm: bool,
        need_bigdepth: bool,
    ) {
        encoder.copy_buffer_to_buffer(
            &self.bufs.undistorted_out,
            0,
            &self.bufs.out_staging,
            0,
            FRAME_F32_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.bufs.registered_out,
            0,
            &self.bufs.out_staging,
            FRAME_F32_BYTES,
            FRAME_F32_BYTES,
        );
        if need_cdm {
            encoder.copy_buffer_to_buffer(
                &self.bufs.color_depth_map_out,
                0,
                &self.bufs.out_staging,
                FRAME_F32_BYTES * 2,
                FRAME_F32_BYTES,
            );
        }
        if let Some(ir_buf) = ir_src {
            encoder.copy_buffer_to_buffer(
                ir_buf,
                0,
                &self.bufs.out_staging,
                FRAME_F32_BYTES * 3,
                FRAME_F32_BYTES,
            );
        }
        if need_bigdepth {
            encoder.copy_buffer_to_buffer(
                &self.bufs.bigdepth_out,
                0,
                &self.bufs.bigdepth_staging,
                0,
                BIGDEPTH_F32_BYTES,
            );
        }
    }

    fn readback_single_f32(
        &self,
        submission: Option<wgpu::SubmissionIndex>,
        dst: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.out_map_status.store(MAP_PENDING, Ordering::Release);
        let flag = Arc::clone(&self.out_map_status);
        let slice = self.bufs.out_staging.slice(..FRAME_F32_BYTES);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            flag.store(
                if res.is_ok() { MAP_OK } else { MAP_ERR },
                Ordering::Release,
            );
        });

        self.poll_until_mapped(submission, &self.out_map_status, None)?;

        let copy_res = (|| -> Result<(), Freenect2Error> {
            let view = slice.get_mapped_range().map_err(|e| {
                Freenect2Error::GpuExecution(format!("reg undistort mapped range: {e}"))
            })?;
            copy_le_f32_slice(&view, dst);
            Ok(())
        })();
        self.bufs.out_staging.unmap();
        copy_res
    }

    fn readback_apply_outputs(
        &self,
        submission: Option<wgpu::SubmissionIndex>,
        ir_out: Option<&mut [f32]>,
        undistorted: &mut [f32],
        registered_bgrx: &mut [u8],
        bigdepth: Option<&mut [f32]>,
        color_depth_map: Option<&mut [i32]>,
    ) -> Result<(), Freenect2Error> {
        let out_bytes = if ir_out.is_some() {
            FRAME_F32_BYTES * 4
        } else if color_depth_map.is_some() {
            FRAME_F32_BYTES * 3
        } else {
            FRAME_F32_BYTES * 2
        };

        self.out_map_status.store(MAP_PENDING, Ordering::Release);
        let out_flag = Arc::clone(&self.out_map_status);
        let out_slice = self.bufs.out_staging.slice(..out_bytes);
        out_slice.map_async(wgpu::MapMode::Read, move |res| {
            out_flag.store(
                if res.is_ok() { MAP_OK } else { MAP_ERR },
                Ordering::Release,
            );
        });

        let bd_flag_ref = if bigdepth.is_some() {
            self.bigdepth_map_status
                .store(MAP_PENDING, Ordering::Release);
            let bd_flag = Arc::clone(&self.bigdepth_map_status);
            self.bufs
                .bigdepth_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    bd_flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                });
            Some(&*self.bigdepth_map_status)
        } else {
            None
        };

        let poll_res = self.poll_until_mapped(submission, &self.out_map_status, bd_flag_ref);
        if let Err(err) = poll_res {
            self.bufs.out_staging.unmap();
            if bigdepth.is_some() {
                self.bufs.bigdepth_staging.unmap();
            }
            return Err(err);
        }

        let copy_res = (|| -> Result<(), Freenect2Error> {
            let stride = DEPTH_PIXELS * 4;
            let view = out_slice
                .get_mapped_range()
                .map_err(|e| Freenect2Error::GpuExecution(format!("reg out mapped range: {e}")))?;
            copy_le_f32_slice(&view[..stride], undistorted);
            registered_bgrx.copy_from_slice(&view[stride..stride * 2]);
            if let Some(cdm) = color_depth_map {
                copy_le_i32_slice(&view[stride * 2..stride * 3], cdm);
            }
            if let Some(ir) = ir_out {
                copy_le_f32_slice(&view[stride * 3..stride * 4], ir);
            }
            drop(view);

            if let Some(bd) = bigdepth {
                let bd_view = self
                    .bufs
                    .bigdepth_staging
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| {
                        Freenect2Error::GpuExecution(format!("reg bigdepth mapped range: {e}"))
                    })?;
                copy_le_f32_slice(&bd_view, bd);
            }
            Ok(())
        })();

        self.bufs.out_staging.unmap();
        if bd_flag_ref.is_some() {
            self.bufs.bigdepth_staging.unmap();
        }
        copy_res
    }

    fn poll_until_mapped(
        &self,
        submission: Option<wgpu::SubmissionIndex>,
        primary: &AtomicU8,
        secondary: Option<&AtomicU8>,
    ) -> Result<(), Freenect2Error> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            })
            .map_err(|e| Freenect2Error::GpuExecution(format!("wgpu device poll failed: {e}")))?;

        let ready = |flag: &AtomicU8| flag.load(Ordering::Acquire) != MAP_PENDING;
        if !ready(primary) || secondary.is_some_and(|s| !ready(s)) {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }

        let st_primary = primary.load(Ordering::Acquire);
        if st_primary != MAP_OK {
            return Err(Freenect2Error::GpuExecution(format!(
                "reg staging buffer map failed (status={st_primary})"
            )));
        }
        if let Some(sec) = secondary {
            let st_sec = sec.load(Ordering::Acquire);
            if st_sec != MAP_OK {
                return Err(Freenect2Error::GpuExecution(format!(
                    "reg bigdepth staging map failed (status={st_sec})"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::P0Tables;
    use crate::tof_cpu::{DEPTH_MIN_PACKET_BYTES, DepthProcessorConfig};
    use crate::types::{COLOR_HEIGHT, COLOR_WIDTH, DEPTH_HEIGHT, DEPTH_WIDTH};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn gpu_or_skip<T>(
        test_name: &str,
        res: Result<T, Freenect2Error>,
    ) -> Result<Option<T>, Box<dyn std::error::Error>> {
        match res {
            Ok(v) => Ok(Some(v)),
            Err(Freenect2Error::GpuAdapterUnavailable(reason)) => {
                if std::env::var("OPENKINECT_REQUIRE_GPU").as_deref() == Ok("1") {
                    Err(format!(
                        "GPU adapter required (OPENKINECT_REQUIRE_GPU=1) for {test_name}: {reason}"
                    )
                    .into())
                } else {
                    eprintln!("SKIP {test_name}: no wgpu adapter available ({reason})");
                    Ok(None)
                }
            }
            Err(err) => Err(err.into()),
        }
    }

    fn sample_ir() -> IrCameraParams {
        IrCameraParams {
            fx: 365.729_3,
            fy: 365.729_3,
            cx: 257.603_8,
            cy: 206.867,
            k1: 0.086_768_14,
            k2: -0.267_656_4,
            k3: 0.101_132_5,
            p1: 0.0,
            p2: 0.0,
        }
    }

    fn sample_color() -> ColorCameraParams {
        ColorCameraParams {
            fx: 1_081.372_1,
            fy: 1_081.372_1,
            cx: 959.5,
            cy: 539.5,
            shift_d: 863.0,
            shift_m: 52.0,
            mx_x3y0: 0.000_25,
            mx_x0y3: -0.000_05,
            mx_x2y1: 0.000_02,
            mx_x1y2: 0.000_21,
            mx_x2y0: -0.000_4,
            mx_x0y2: -0.000_3,
            mx_x1y1: 0.000_1,
            mx_x1y0: 0.637,
            mx_x0y1: 0.005,
            mx_x0y0: 0.175,
            my_x3y0: 0.000_03,
            my_x0y3: 0.000_22,
            my_x2y1: 0.000_18,
            my_x1y2: -0.000_02,
            my_x2y0: 0.000_1,
            my_x0y2: -0.000_2,
            my_x1y1: 0.000_05,
            my_x1y0: -0.004,
            my_x0y1: 0.637,
            my_x0y0: -0.013,
        }
    }

    fn make_synthetic_scene() -> (Vec<u8>, Vec<f32>) {
        let mut rgb = vec![0_u8; COLOR_FRAME_BYTES];
        for y in 0..COLOR_HEIGHT {
            for x in 0..COLOR_WIDTH {
                let off = (y * COLOR_WIDTH + x) * 4;
                rgb[off] = u8::try_from((x * 7 + y * 3) & 0xFF).unwrap_or(0);
                rgb[off + 1] = u8::try_from((x * 5 + y * 11) & 0xFF).unwrap_or(0);
                rgb[off + 2] = u8::try_from((x * 13 + y * 2) & 0xFF).unwrap_or(0);
                rgb[off + 3] = 255;
            }
        }
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];
        for y in 0..DEPTH_HEIGHT {
            for x in 0..DEPTH_WIDTH {
                let idx = y * DEPTH_WIDTH + x;
                depth[idx] = if x == 0 || y == 0 {
                    0.0
                } else if (x > 200 && x < 280) && (y > 140 && y < 260) {
                    // Foreground occluder creating sharp depth discontinuities.
                    1150.0 + f32::from(u8::try_from(x % 17).unwrap_or(0)) * 0.5
                } else if x == 300 && y == 100 {
                    // Small positive depth exercising cx >= 1920 wraparound.
                    0.038
                } else {
                    2600.0 + f32::from(u8::try_from(y % 29).unwrap_or(0)) * 3.0
                };
            }
        }
        (rgb, depth)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wgpu_registration_matches_cpu_filtered_unfiltered_and_undistort() -> TestResult {
        let ir = sample_ir();
        let color = sample_color();
        let (rgb, depth) = make_synthetic_scene();

        let mut cpu = Registration::new(ir, color)?;
        let Some(mut gpu) = gpu_or_skip(
            "wgpu_registration_matches_cpu_filtered_unfiltered_and_undistort",
            WgpuRegistration::new(ir, color),
        )?
        else {
            return Ok(());
        };

        // 1. Undistort exact match
        let mut cpu_undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut gpu_undist = vec![0.0_f32; DEPTH_PIXELS];
        cpu.undistort_depth(&depth, &mut cpu_undist)?;
        gpu.undistort_depth(&depth, &mut gpu_undist)?;
        assert_eq!(gpu_undist, cpu_undist);

        // 2. Filtered apply (including bigdepth + color_depth_map + cx wraparound)
        let mut cpu_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut gpu_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut cpu_bd = vec![0.0_f32; BIGDEPTH_PIXELS];
        let mut gpu_bd = vec![0.0_f32; BIGDEPTH_PIXELS];
        let mut cpu_cdm = vec![0_i32; DEPTH_PIXELS];
        let mut gpu_cdm = vec![0_i32; DEPTH_PIXELS];

        cpu.apply(
            &rgb,
            &depth,
            &mut cpu_undist,
            &mut cpu_reg,
            true,
            Some(&mut cpu_bd),
            Some(&mut cpu_cdm),
        )?;
        gpu.apply(
            &rgb,
            &depth,
            &mut gpu_undist,
            &mut gpu_reg,
            true,
            Some(&mut gpu_bd),
            Some(&mut gpu_cdm),
        )?;

        assert_eq!(gpu_undist, cpu_undist);
        let cdm_diffs = gpu_cdm
            .iter()
            .zip(cpu_cdm.iter())
            .filter(|(a, b)| a != b)
            .count();
        let reg_pixel_diffs = gpu_reg
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpu_reg.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        let bd_diffs = gpu_bd
            .iter()
            .zip(cpu_bd.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        // Allow at most negligible FMA rounding at exact integer pixel boundaries (< 0.01% of pixels).
        assert!(cdm_diffs <= 16, "unexpected cdm_diffs={cdm_diffs}");
        assert!(
            reg_pixel_diffs <= 16,
            "unexpected reg_pixel_diffs={reg_pixel_diffs}"
        );
        assert!(bd_diffs <= 64, "unexpected bd_diffs={bd_diffs}");

        // 3. Unfiltered apply must leave bigdepth untouched (matching CPU Registration::apply).
        let sentinel = 42.25_f32;
        cpu_bd.fill(sentinel);
        gpu_bd.fill(sentinel);
        cpu.apply(
            &rgb,
            &depth,
            &mut cpu_undist,
            &mut cpu_reg,
            false,
            Some(&mut cpu_bd),
            Some(&mut cpu_cdm),
        )?;
        gpu.apply(
            &rgb,
            &depth,
            &mut gpu_undist,
            &mut gpu_reg,
            false,
            Some(&mut gpu_bd),
            Some(&mut gpu_cdm),
        )?;
        assert_eq!(gpu_undist, cpu_undist);
        assert!(gpu_bd.iter().all(|&v| v.to_bits() == sentinel.to_bits()));
        let unf_diffs = gpu_reg
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpu_reg.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert!(unf_diffs <= 16, "unexpected unfiltered diffs={unf_diffs}");

        // 4. Negative buffer length checks
        assert!(matches!(
            gpu.apply(
                &rgb[..COLOR_FRAME_BYTES - 1],
                &depth,
                &mut gpu_undist,
                &mut gpu_reg,
                true,
                None,
                None,
            ),
            Err(Freenect2Error::InvalidBufferLength { .. })
        ));
        Ok(())
    }

    #[test]
    fn wgpu_fused_process_and_register_matches_two_step_and_guards_device() -> TestResult {
        let ir = sample_ir();
        let color = sample_color();
        let p0 = P0Tables::allocated();
        let (rgb, _) = make_synthetic_scene();

        let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        for (i, b) in pkt.iter_mut().enumerate() {
            *b = u8::try_from((i.wrapping_mul(29).wrapping_add(13)) & 0xFF).unwrap_or(0);
        }

        let Some(mut tof) = gpu_or_skip(
            "wgpu_fused_process_and_register_matches_two_step_and_guards_device",
            WgpuDepthPacketProcessor::new(ir, &p0, DepthProcessorConfig::default()),
        )?
        else {
            return Ok(());
        };
        let mut reg_shared = WgpuRegistration::from_depth_processor(&tof, ir, color)?;
        let mut reg_other = WgpuRegistration::new(ir, color)?;

        // Two-step reference: ToF GPU -> CPU readback -> GPU Registration
        let mut ref_ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut ref_depth = vec![0.0_f32; DEPTH_PIXELS];
        tof.process(&pkt, &mut ref_ir, &mut ref_depth)?;
        let mut ref_undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut ref_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut ref_cdm = vec![0_i32; DEPTH_PIXELS];
        reg_shared.apply(
            &rgb,
            &ref_depth,
            &mut ref_undist,
            &mut ref_reg,
            true,
            None,
            Some(&mut ref_cdm),
        )?;

        // Fused single-submission GPU ToF + GPU Registration
        let mut fused_ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut fused_undist = vec![0.0_f32; DEPTH_PIXELS];
        let mut fused_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
        let mut fused_cdm = vec![0_i32; DEPTH_PIXELS];
        reg_shared.process_and_register(
            &mut tof,
            &pkt,
            &rgb,
            Some(&mut fused_ir),
            &mut fused_undist,
            &mut fused_reg,
            true,
            None,
            Some(&mut fused_cdm),
        )?;

        assert_eq!(fused_ir, ref_ir);
        assert_eq!(fused_undist, ref_undist);
        assert_eq!(fused_reg, ref_reg);
        assert_eq!(fused_cdm, ref_cdm);

        // Mismatched device must return typed error instead of panicking inside wgpu.
        assert!(matches!(
            reg_other.process_and_register(
                &mut tof,
                &pkt,
                &rgb,
                None,
                &mut fused_undist,
                &mut fused_reg,
                true,
                None,
                None,
            ),
            Err(Freenect2Error::GpuExecution(_))
        ));
        Ok(())
    }
}
