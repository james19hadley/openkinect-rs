struct Params {
    ab_mult_and_frq: vec4<f32>,
    // (phase_in_rad[0], phase_in_rad[1], phase_in_rad[2], ab_output_multiplier)
    phase_and_out_mult: vec4<f32>,
    bilateral_and_phase: vec4<f32>,
    gaussian_0_3: vec4<f32>,
    gaussian_4_7: vec4<f32>,
    gaussian_8_and_dealias: vec4<f32>,
    confidence: vec4<f32>,
    edge_a: vec4<f32>,
    edge_b: vec4<f32>,
    // (max_depth, 0.0, 0.0, 0.0)
    depth_and_flags: vec4<f32>,
    // (enable_bilateral, enable_edge_aware, emit_ir, 0)
    flags: vec4<u32>,
}

const DEPTH_WIDTH: u32 = 512u;
const DEPTH_HEIGHT: u32 = 424u;
const DEPTH_PIXELS: u32 = 217088u;
const SUBFRAME_ROW_U32S: u32 = 176u;
const SUBFRAME_U32_LEN: u32 = 74624u;
const TWO_PI: f32 = 6.28318548;
const TWO_PI_LO: f32 = -1.74845553e-07;
const K3_OVER_2PI_HI: f32 = 0.477464825;
const K3_OVER_2PI_LO: f32 = 4.36075354e-09;
const K15_OVER_2PI_HI: f32 = 2.38732409;
const K15_OVER_2PI_LO: f32 = 5.16060901e-08;
const K2_OVER_2PI_HI: f32 = 0.318309873;
const K2_OVER_2PI_LO: f32 = 1.28412765e-08;

@group(0) @binding(0) var<uniform> params: Params;
