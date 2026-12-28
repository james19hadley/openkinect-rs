#![forbid(unsafe_code)]

use crate::error::Freenect2Error;
use crate::registration::BIGDEPTH_PIXELS;
use crate::tof_wgpu::{
    FRAME_F32_BYTES, create_pipeline_from_source, create_storage_buf, make_bind_group,
};
use crate::types::{
    COLOR_HEIGHT, COLOR_PIXELS, COLOR_WIDTH, ColorCameraParams, DEPTH_HEIGHT, DEPTH_PIXELS,
    DEPTH_WIDTH,
};

const WORKGROUP_SIZE: u32 = 256;
#[allow(clippy::cast_possible_truncation)]
pub(super) const DISPATCH_DEPTH: u32 = (DEPTH_PIXELS as u32) / WORKGROUP_SIZE; // 848
#[allow(clippy::cast_possible_truncation)]
pub(super) const DISPATCH_DEPTH_X_32: u32 = (DEPTH_WIDTH as u32) / 32; // 16
#[allow(clippy::cast_possible_truncation)]
pub(super) const DISPATCH_DEPTH_Y_8: u32 = (DEPTH_HEIGHT as u32) / 8; // 53 (16 * 53 = 848, exact fit)
#[allow(clippy::cast_possible_truncation)]
pub(super) const DISPATCH_BIGDEPTH_X: u32 = (COLOR_WIDTH as u32) / 32; // 60
#[allow(clippy::cast_possible_truncation)]
pub(super) const DISPATCH_BIGDEPTH_Y: u32 = ((COLOR_HEIGHT as u32) + 2).div_ceil(8); // 136 (136*8 = 1088 >= 1082)

const COLOR_U32_BYTES: u64 = (COLOR_PIXELS * 4) as u64;
pub(super) const BIGDEPTH_F32_BYTES: u64 = (BIGDEPTH_PIXELS * 4) as u64;
const REG_PARAMS_BYTES: usize = 32;
const FILTER_TOLERANCE: f32 = 0.01_f32;

const WGSL_REG_UNDISTORT: &str = include_str!("shaders/undistort.wgsl");
// Sparse clear of only the `<= 217,088` `point_min` entries touched by the previous filtered frame
// (~700 KiB vs 8.29 MiB full `clear_buffer`), executing inside the same compute pass with zero
// transfer-to-compute pipeline stalls.
const WGSL_REG_CLEAR_SPARSE: &str = include_str!("shaders/clear_sparse.wgsl");
const WGSL_REG_PROJECT: &str = include_str!("shaders/project.wgsl");
const WGSL_REG_WRITE: &str = include_str!("shaders/write.wgsl");
// Occlusion-masking pass for zero-RGB-upload GPU registration (fallback VRAM path): masks
// occluded entries into `color_depth_map_out` using `dirty_idx` so CPU
// `Registration::gather_registered_rgb_from_cdm` matches full filtered registration.
const WGSL_REG_MASK_CDM: &str = include_str!("shaders/mask_cdm.wgsl");
// Direct host-visible (`MAPPABLE_PRIMARY_BUFFERS`) occlusion-masking pass: reads VRAM
// `undistorted_in`/`dirty_idx`/`point_min` and streams both `undistorted_direct` and masked
// `cdm_direct` directly to host-mapped buffers in one coalesced pass (zero staging copies!).
const WGSL_REG_MASK_CDM_DIRECT: &str = include_str!("shaders/mask_cdm_direct.wgsl");
// 32x8 workgroup tiled 5x3 erosion for `bigdepth` (1920x1082): 36x10 u32 shared tile = 1,440 B.
// Interior columns `x in 2..1918` use shared memory (~13x less global VRAM traffic); the 4 edge
// columns `x < 2 || x > 1917` use the exact 1D linear wraparound formula for bit-exact parity.
const WGSL_REG_BIGDEPTH: &str = include_str!("shaders/bigdepth.wgsl");

#[inline]
pub(super) fn check_buf_len(expected: usize, actual: usize) -> Result<(), Freenect2Error> {
    if actual != expected {
        return Err(Freenect2Error::InvalidBufferLength { expected, actual });
    }
    Ok(())
}

pub(super) fn pack_reg_params(
    color: &ColorCameraParams,
    enable_filter: bool,
) -> [u8; REG_PARAMS_BYTES] {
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

pub(super) fn copy_le_i32_slice(src: &[u8], dst: &mut [i32]) {
    let (src_chunks, _) = src.as_chunks::<4>();
    for (out, &chunk) in dst.iter_mut().zip(src_chunks.iter()) {
        *out = i32::from_le_bytes(chunk);
    }
}

pub(super) struct RegDirectBuffers {
    pub(super) undistorted: wgpu::Buffer,
    pub(super) cdm: wgpu::Buffer,
}

pub(super) struct RegGpuBuffers {
    pub(super) params_unfiltered: wgpu::Buffer,
    pub(super) params_filtered: wgpu::Buffer,
    pub(super) distort_map_u32: wgpu::Buffer,
    pub(super) depth_to_color_map_x: wgpu::Buffer,
    pub(super) depth_to_color_row_off: wgpu::Buffer,
    pub(super) depth_in: wgpu::Buffer,
    pub(super) rgb_in: wgpu::Buffer,
    pub(super) undistorted_out: wgpu::Buffer,
    pub(super) color_depth_map_out: wgpu::Buffer,
    pub(super) dirty_idx: wgpu::Buffer,
    pub(super) point_min: wgpu::Buffer,
    pub(super) bigdepth_out: wgpu::Buffer,
    pub(super) registered_out: wgpu::Buffer,
    pub(super) direct_out: Option<RegDirectBuffers>,
    // Packed readback slots: [0]=undistorted, [1]=registered, [2]=color_depth_map, [3]=ir
    pub(super) out_staging: wgpu::Buffer,
    pub(super) bigdepth_staging: wgpu::Buffer,
}

impl RegGpuBuffers {
    pub(super) fn allocate(device: &wgpu::Device, use_mpb: bool) -> Self {
        use wgpu::BufferUsages as U;
        let sb = |label, size, usage| create_storage_buf(device, label, size, usage);
        let direct_out = use_mpb.then(|| RegDirectBuffers {
            undistorted: sb(
                "reg-direct-undistorted",
                FRAME_F32_BYTES,
                U::MAP_READ | U::STORAGE,
            ),
            cdm: sb("reg-direct-cdm", FRAME_F32_BYTES, U::MAP_READ | U::STORAGE),
        });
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
            dirty_idx: sb("reg-dirty-idx", FRAME_F32_BYTES, U::STORAGE),
            point_min: sb("reg-point-min", COLOR_U32_BYTES, U::STORAGE | U::COPY_DST),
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
            direct_out,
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

pub(super) struct TofDirectBindings {
    pub(super) depth_buf: wgpu::Buffer,
    pub(super) undistort_bg: wgpu::BindGroup,
    pub(super) undistort_direct_bg: Option<wgpu::BindGroup>,
    pub(super) project_bgs: [wgpu::BindGroup; 2],
}

pub(super) struct RegDirectBindGroups {
    pub(super) undistort_bg: wgpu::BindGroup,
    pub(super) mask_cdm_direct_pipeline: wgpu::ComputePipeline,
    pub(super) mask_cdm_direct_bg: wgpu::BindGroup,
}

pub(super) struct RegGpuPipelines {
    pub(super) undistort_pipeline: wgpu::ComputePipeline,
    pub(super) clear_sparse_pipeline: wgpu::ComputePipeline,
    pub(super) project_pipeline: wgpu::ComputePipeline,
    pub(super) write_pipeline: wgpu::ComputePipeline,
    pub(super) mask_cdm_pipeline: wgpu::ComputePipeline,
    pub(super) bigdepth_pipeline: wgpu::ComputePipeline,
    pub(super) undistort_bg: wgpu::BindGroup,
    pub(super) clear_sparse_bg: wgpu::BindGroup,
    pub(super) project_bgs: [wgpu::BindGroup; 2],
    pub(super) write_bgs: [wgpu::BindGroup; 2],
    pub(super) mask_cdm_bg: wgpu::BindGroup,
    pub(super) bigdepth_bg: wgpu::BindGroup,
    pub(super) direct_bgs: Option<RegDirectBindGroups>,
    pub(super) tof_direct: Option<TofDirectBindings>,
}

impl RegGpuPipelines {
    #[allow(clippy::too_many_lines)]
    pub(super) fn build(
        device: &wgpu::Device,
        bufs: &RegGpuBuffers,
        tof_depth_buf: Option<&wgpu::Buffer>,
    ) -> Result<Self, Freenect2Error> {
        let undistort_pipeline =
            create_pipeline_from_source(device, "reg-undistort", WGSL_REG_UNDISTORT)?;
        let clear_sparse_pipeline =
            create_pipeline_from_source(device, "reg-clear-sparse", WGSL_REG_CLEAR_SPARSE)?;
        let project_pipeline =
            create_pipeline_from_source(device, "reg-project", WGSL_REG_PROJECT)?;
        let write_pipeline = create_pipeline_from_source(device, "reg-write", WGSL_REG_WRITE)?;
        let mask_cdm_pipeline =
            create_pipeline_from_source(device, "reg-mask-cdm", WGSL_REG_MASK_CDM)?;
        let bigdepth_pipeline =
            create_pipeline_from_source(device, "reg-bigdepth", WGSL_REG_BIGDEPTH)?;

        let undistort_bg = make_bind_group(
            device,
            "reg-undistort-bg",
            &undistort_pipeline,
            &[&bufs.distort_map_u32, &bufs.depth_in, &bufs.undistorted_out],
        );
        let clear_sparse_bg = make_bind_group(
            device,
            "reg-clear-sparse-bg",
            &clear_sparse_pipeline,
            &[&bufs.dirty_idx, &bufs.point_min],
        );

        let make_project_bg = |label, params, depth_src| {
            make_bind_group(
                device,
                label,
                &project_pipeline,
                &[
                    params,
                    &bufs.distort_map_u32,
                    &bufs.depth_to_color_map_x,
                    &bufs.depth_to_color_row_off,
                    depth_src,
                    &bufs.undistorted_out,
                    &bufs.color_depth_map_out,
                    &bufs.dirty_idx,
                    &bufs.point_min,
                ],
            )
        };
        let project_bgs = [
            make_project_bg(
                "reg-project-unfiltered-bg",
                &bufs.params_unfiltered,
                &bufs.depth_in,
            ),
            make_project_bg(
                "reg-project-filtered-bg",
                &bufs.params_filtered,
                &bufs.depth_in,
            ),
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
        let mask_cdm_bg = make_bind_group(
            device,
            "reg-mask-cdm-bg",
            &mask_cdm_pipeline,
            &[
                &bufs.params_filtered,
                &bufs.undistorted_out,
                &bufs.dirty_idx,
                &bufs.point_min,
                &bufs.color_depth_map_out,
            ],
        );
        let bigdepth_bg = make_bind_group(
            device,
            "reg-bigdepth-bg",
            &bigdepth_pipeline,
            &[&bufs.point_min, &bufs.bigdepth_out],
        );

        let direct_bgs = if let Some(ref direct) = bufs.direct_out {
            let mask_cdm_direct_pipeline = create_pipeline_from_source(
                device,
                "reg-mask-cdm-direct",
                WGSL_REG_MASK_CDM_DIRECT,
            )?;
            let mask_cdm_direct_bg = make_bind_group(
                device,
                "reg-mask-cdm-direct-bg",
                &mask_cdm_direct_pipeline,
                &[
                    &bufs.params_filtered,
                    &bufs.undistorted_out,
                    &bufs.dirty_idx,
                    &bufs.point_min,
                    &direct.undistorted,
                    &direct.cdm,
                ],
            );
            let direct_undistort_bg = make_bind_group(
                device,
                "reg-undistort-direct-bg",
                &undistort_pipeline,
                &[&bufs.distort_map_u32, &bufs.depth_in, &direct.undistorted],
            );
            Some(RegDirectBindGroups {
                undistort_bg: direct_undistort_bg,
                mask_cdm_direct_pipeline,
                mask_cdm_direct_bg,
            })
        } else {
            None
        };

        let tof_direct = tof_depth_buf.map(|tof_depth| TofDirectBindings {
            depth_buf: wgpu::Buffer::clone(tof_depth),
            undistort_bg: make_bind_group(
                device,
                "reg-undistort-tof-direct-bg",
                &undistort_pipeline,
                &[&bufs.distort_map_u32, tof_depth, &bufs.undistorted_out],
            ),
            undistort_direct_bg: bufs.direct_out.as_ref().map(|direct| {
                make_bind_group(
                    device,
                    "reg-undistort-tof-mpb-bg",
                    &undistort_pipeline,
                    &[&bufs.distort_map_u32, tof_depth, &direct.undistorted],
                )
            }),
            project_bgs: [
                make_project_bg(
                    "reg-project-unfiltered-tof-direct-bg",
                    &bufs.params_unfiltered,
                    tof_depth,
                ),
                make_project_bg(
                    "reg-project-filtered-tof-direct-bg",
                    &bufs.params_filtered,
                    tof_depth,
                ),
            ],
        });

        Ok(Self {
            undistort_pipeline,
            clear_sparse_pipeline,
            project_pipeline,
            write_pipeline,
            mask_cdm_pipeline,
            bigdepth_pipeline,
            undistort_bg,
            clear_sparse_bg,
            project_bgs,
            write_bgs,
            mask_cdm_bg,
            bigdepth_bg,
            direct_bgs,
            tof_direct,
        })
    }
}
