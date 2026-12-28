#![forbid(unsafe_code)]

use crate::error::Freenect2Error;

use super::buffers::{GpuBuffers, block_on};

const WGSL_COMMON: &str = include_str!("shaders/common.wgsl");
const WGSL_STAGE1_ROW_HELPERS: &str = include_str!("shaders/stage1_row_helpers.wgsl");
const WGSL_STAGE2_HELPER: &str = include_str!("shaders/stage2_helper.wgsl");
// Row-coalesced Stage 1 (`256` threads = 1 full 512-pixel row): loads each 704-byte subframe row
// ONCE into shared memory with 100% sequential 128B-coalesced bursts (zero `col_perm` scatter,
// zero halo re-reads of `packet` or `p0_packed`), outputting `stage1_ab` (5.21 MiB) and optional `ir_out`.
const WGSL_STAGE1_ROW: &str = include_str!("shaders/stage1_row.wgsl");
// Row-coalesced fused Stage 1 + Stage 2 when `enable_bilateral_filter == false` (no `stage1_ab`
// global traffic and no shared halo needed).
const WGSL_STAGE1_STAGE2_ROW: &str = include_str!("shaders/stage1_stage2_row.wgsl");
// Tiled Filter 1 + Stage 2 in a 16x16 workgroup (`18x18` halo = 324 cells, 36 B/cell = 11,664 B
// <= 16 KiB WebGPU limit). Reads compact `stage1_ab` from VRAM with minimal register pressure.
const WGSL_FILTER1_STAGE2: &str = include_str!("shaders/filter1_stage2.wgsl");
const WGSL_FILTER2: &str = include_str!("shaders/filter2.wgsl");

pub(super) struct DirectBindGroups {
    pub(super) stage1_bgs: [wgpu::BindGroup; 2],
    pub(super) stage1_s2_bgs: [wgpu::BindGroup; 2],
    pub(super) stage1_s2_ir_direct_depth_vram_bg0: wgpu::BindGroup,
    pub(super) filter1_s2_bgs: [wgpu::BindGroup; 2],
    pub(super) filter2_bgs: [wgpu::BindGroup; 2],
}

pub(super) struct GpuPipelines {
    pub(super) stage1_row_pipeline: wgpu::ComputePipeline,
    pub(super) stage1_s2_row_pipeline: wgpu::ComputePipeline,
    pub(super) filter1_s2_pipeline: wgpu::ComputePipeline,
    pub(super) filter2_pipeline: wgpu::ComputePipeline,
    pub(super) stage1_vram_bgs: [wgpu::BindGroup; 2],
    pub(super) stage1_s2_vram_bgs: [wgpu::BindGroup; 2],
    pub(super) filter1_s2_vram_bg: wgpu::BindGroup,
    pub(super) filter2_vram_bg: wgpu::BindGroup,
    pub(super) direct_bgs: Option<DirectBindGroups>,
}

impl GpuPipelines {
    #[allow(clippy::too_many_lines)]
    pub(super) fn build(device: &wgpu::Device, bufs: &GpuBuffers) -> Result<Self, Freenect2Error> {
        let stage1_row_pipeline = create_pipeline(
            device,
            "tof-stage1-row",
            &[WGSL_STAGE1_ROW_HELPERS, WGSL_STAGE1_ROW],
        )?;
        let stage1_s2_row_pipeline = create_pipeline(
            device,
            "tof-stage1-stage2-row",
            &[
                WGSL_STAGE1_ROW_HELPERS,
                WGSL_STAGE2_HELPER,
                WGSL_STAGE1_STAGE2_ROW,
            ],
        )?;
        let filter1_s2_pipeline = create_pipeline(
            device,
            "tof-filter1-stage2",
            &[WGSL_STAGE2_HELPER, WGSL_FILTER1_STAGE2],
        )?;
        let filter2_pipeline = create_pipeline(device, "tof-filter2", &[WGSL_FILTER2])?;

        let make_stage1_bg = |label, pkt_buf, ir_buf| {
            make_bind_group(
                device,
                label,
                &stage1_row_pipeline,
                &[
                    &bufs.params,
                    &bufs.lut11to16,
                    &bufs.table_xz,
                    &bufs.p0_packed,
                    &bufs.trig_lut,
                    pkt_buf,
                    ir_buf,
                    &bufs.stage1_ab,
                ],
            )
        };
        let make_stage1_s2_bg = |label, pkt_buf, ir_buf, depth_buf| {
            make_bind_group(
                device,
                label,
                &stage1_s2_row_pipeline,
                &[
                    &bufs.params,
                    &bufs.lut11to16,
                    &bufs.table_xz,
                    &bufs.p0_packed,
                    &bufs.trig_lut,
                    pkt_buf,
                    ir_buf,
                    &bufs.depth_ir_edge,
                    depth_buf,
                ],
            )
        };
        let make_filter1_s2_bg = |label, depth_buf| {
            make_bind_group(
                device,
                label,
                &filter1_s2_pipeline,
                &[
                    &bufs.params,
                    &bufs.table_xz,
                    &bufs.stage1_ab,
                    &bufs.depth_ir_edge,
                    depth_buf,
                ],
            )
        };
        let make_filter2_bg = |label, depth_buf| {
            make_bind_group(
                device,
                label,
                &filter2_pipeline,
                &[&bufs.params, &bufs.depth_ir_edge, depth_buf],
            )
        };

        let stage1_vram_bgs = [
            make_stage1_bg("stage1-vram-bg-0", &bufs.packets[0], &bufs.ir_out),
            make_stage1_bg("stage1-vram-bg-1", &bufs.packets[1], &bufs.ir_out),
        ];
        let stage1_s2_vram_bgs = [
            make_stage1_s2_bg(
                "stage1-s2-vram-bg-0",
                &bufs.packets[0],
                &bufs.ir_out,
                &bufs.depth_out,
            ),
            make_stage1_s2_bg(
                "stage1-s2-vram-bg-1",
                &bufs.packets[1],
                &bufs.ir_out,
                &bufs.depth_out,
            ),
        ];
        let filter1_s2_vram_bg = make_filter1_s2_bg("filter1-s2-vram-bg", &bufs.depth_out);
        let filter2_vram_bg = make_filter2_bg("filter2-vram-bg", &bufs.depth_out);

        let direct_bgs = bufs.direct_out.as_ref().map(|direct| DirectBindGroups {
            stage1_bgs: [
                make_stage1_bg("stage1-direct-bg-0", &bufs.packets[0], &direct.ir[0]),
                make_stage1_bg("stage1-direct-bg-1", &bufs.packets[1], &direct.ir[1]),
            ],
            stage1_s2_bgs: [
                make_stage1_s2_bg(
                    "stage1-s2-direct-bg-0",
                    &bufs.packets[0],
                    &direct.ir[0],
                    &direct.depth[0],
                ),
                make_stage1_s2_bg(
                    "stage1-s2-direct-bg-1",
                    &bufs.packets[1],
                    &direct.ir[1],
                    &direct.depth[1],
                ),
            ],
            stage1_s2_ir_direct_depth_vram_bg0: make_stage1_s2_bg(
                "stage1-s2-fused-ir-direct-bg-0",
                &bufs.packets[0],
                &direct.ir[0],
                &bufs.depth_out,
            ),
            filter1_s2_bgs: [
                make_filter1_s2_bg("filter1-s2-direct-bg-0", &direct.depth[0]),
                make_filter1_s2_bg("filter1-s2-direct-bg-1", &direct.depth[1]),
            ],
            filter2_bgs: [
                make_filter2_bg("filter2-direct-bg-0", &direct.depth[0]),
                make_filter2_bg("filter2-direct-bg-1", &direct.depth[1]),
            ],
        });

        Ok(Self {
            stage1_row_pipeline,
            stage1_s2_row_pipeline,
            filter1_s2_pipeline,
            filter2_pipeline,
            stage1_vram_bgs,
            stage1_s2_vram_bgs,
            filter1_s2_vram_bg,
            filter2_vram_bg,
            direct_bgs,
        })
    }
}

pub(crate) fn create_pipeline_from_source(
    device: &wgpu::Device,
    label: &str,
    source: &str,
) -> Result<wgpu::ComputePipeline, Freenect2Error> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let info = block_on(module.get_compilation_info());
    let errors: Vec<&str> = info
        .messages
        .iter()
        .filter(|m| m.message_type == wgpu::CompilationMessageType::Error)
        .map(|m| m.message.as_str())
        .collect();
    if !errors.is_empty() {
        let _ = block_on(scope.pop());
        return Err(Freenect2Error::GpuExecution(format!(
            "shader {label} compilation failed: {}",
            errors.join("; ")
        )));
    }
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    if let Some(err) = block_on(scope.pop()) {
        return Err(Freenect2Error::GpuExecution(format!(
            "pipeline {label} validation failed: {err}"
        )));
    }
    Ok(pipeline)
}

fn create_pipeline(
    device: &wgpu::Device,
    label: &str,
    parts: &[&str],
) -> Result<wgpu::ComputePipeline, Freenect2Error> {
    let mut source = String::from(WGSL_COMMON);
    for part in parts {
        source.push('\n');
        source.push_str(part);
    }
    create_pipeline_from_source(device, label, &source)
}

pub(crate) fn make_bind_group(
    device: &wgpu::Device,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(idx, buf)| wgpu::BindGroupEntry {
            binding: u32::try_from(idx).unwrap_or(0),
            resource: buf.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}
