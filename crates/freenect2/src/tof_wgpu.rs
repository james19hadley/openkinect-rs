#![forbid(unsafe_code)]

use core::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::task::{Context, Poll, Wake, Waker};

use crate::calibration::{P0Tables, parse_p0_tables_into};
use crate::error::{Freenect2Error, MissingCalibration, ProtocolError};
use crate::tof_cpu::{
    DEPTH_LUT_SIZE, DEPTH_MIN_PACKET_BYTES, DepthProcessorConfig, DepthProcessorParams,
    IrCameraTables, validate_ir_camera_params,
};
use crate::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams};

#[allow(clippy::cast_possible_truncation)]
const DISPATCH_X: u32 = (DEPTH_WIDTH as u32) / 32;
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_Y_4: u32 = (DEPTH_HEIGHT as u32) / 4;
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_Y_8: u32 = (DEPTH_HEIGHT as u32) / 8;
const P0_SCALE_RAD: f64 = 0.000_031 * std::f64::consts::PI;

pub(crate) const FRAME_F32_BYTES: u64 = (DEPTH_PIXELS * 4) as u64;
const TRIG_TABLES_F32_COUNT: usize = DEPTH_PIXELS * 18;
const TRIG_TABLES_BYTES: u64 = (TRIG_TABLES_F32_COUNT * 4) as u64;
const VEC4_F32_FRAME_BYTES: u64 = (DEPTH_PIXELS * 16) as u64;
const LUT_F32_BYTES: u64 = (DEPTH_LUT_SIZE * 4) as u64;
const PACKET_UPLOAD_BYTES: u64 = DEPTH_MIN_PACKET_BYTES as u64;
const PARAMS_UNIFORM_BYTES: usize = 11 * 16;

pub(crate) const MAP_PENDING: u8 = 0;
pub(crate) const MAP_OK: u8 = 1;
pub(crate) const MAP_ERR: u8 = 2;

static NEXT_DEVICE_TOKEN: AtomicU64 = AtomicU64::new(1);

const WGSL_COMMON: &str = r"
struct Params {
    ab_mult_and_frq: vec4<f32>,
    phase_and_out_mult: vec4<f32>,
    bilateral_and_phase: vec4<f32>,
    gaussian_0_3: vec4<f32>,
    gaussian_4_7: vec4<f32>,
    gaussian_8_and_dealias: vec4<f32>,
    confidence: vec4<f32>,
    edge_a: vec4<f32>,
    edge_b: vec4<f32>,
    depth_and_flags: vec4<f32>,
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
";

const WGSL_STAGE1: &str = r"
@group(0) @binding(1) var<storage, read> lut11to16: array<f32>;
@group(0) @binding(2) var<storage, read> z_table: array<f32>;
@group(0) @binding(3) var<storage, read> trig_tables: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> packet: array<u32>;
@group(0) @binding(5) var<storage, read_write> stage1_a: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> stage1_b: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> ir_out: array<f32>;

fn decode_sample(
    sub: u32,
    row_u32_base: u32,
    bit_shift: u32,
    inv_shift: u32,
    needs_hi: bool,
    is_border: bool,
) -> f32 {
    if (is_border) {
        return lut11to16[0u];
    }
    let idx = sub * SUBFRAME_U32_LEN + row_u32_base;
    var raw = packet[idx] >> bit_shift;
    if (needs_hi) {
        raw = raw | (packet[idx + 1u] << inv_shift);
    }
    return lut11to16[raw & 2047u];
}

fn process_triple(
    pixel_idx: u32,
    frq_mult: f32,
    ab_mult: f32,
    valid_pixel: bool,
    sub_base: u32,
    row_u32_base: u32,
    bit_shift: u32,
    inv_shift: u32,
    needs_hi: bool,
    is_border: bool,
) -> vec3<f32> {
    if (!valid_pixel) {
        return vec3<f32>(0.0);
    }
    let m0 = decode_sample(sub_base, row_u32_base, bit_shift, inv_shift, needs_hi, is_border);
    let m1 = decode_sample(sub_base + 1u, row_u32_base, bit_shift, inv_shift, needs_hi, is_border);
    let m2 = decode_sample(sub_base + 2u, row_u32_base, bit_shift, inv_shift, needs_hi, is_border);
    if (m0 == 32767.0 || m1 == 32767.0 || m2 == 32767.0) {
        return vec3<f32>(0.0, 0.0, 65535.0);
    }
    let cs0 = trig_tables[sub_base * DEPTH_PIXELS + pixel_idx];
    let cs1 = trig_tables[(sub_base + 1u) * DEPTH_PIXELS + pixel_idx];
    let cs2 = trig_tables[(sub_base + 2u) * DEPTH_PIXELS + pixel_idx];
    let ir_a = (cs0.x * m0 + cs1.x * m1 + cs2.x * m2) * frq_mult;
    let ir_b = (cs0.y * m0 + cs1.y * m1 + cs2.y * m2) * frq_mult;
    let ir_amp = sqrt(ir_a * ir_a + ir_b * ir_b) * ab_mult;
    return vec3<f32>(ir_a, ir_b, ir_amp);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }
    let i = y * DEPTH_WIDTH + x;
    let src_row = select(423u - y, y + 212u, y < 212u);
    let col_perm = (x >> 2u) + ((x & 3u) << 7u);
    let bit_pos = col_perm * 11u;
    let row_u32_base = src_row * SUBFRAME_ROW_U32S + (bit_pos >> 5u);
    let bit_shift = bit_pos & 31u;
    let needs_hi = bit_shift > 21u;
    let inv_shift = select(0u, 32u - bit_shift, needs_hi);
    let is_border = (x < 1u) || (x > 510u);

    let valid_pixel = z_table[i] > 0.0;
    let ab_mult = params.ab_mult_and_frq.x;

    let o0 = process_triple(i, params.ab_mult_and_frq.y, ab_mult, valid_pixel, 0u, row_u32_base, bit_shift, inv_shift, needs_hi, is_border);
    let o1 = process_triple(i, params.ab_mult_and_frq.z, ab_mult, valid_pixel, 3u, row_u32_base, bit_shift, inv_shift, needs_hi, is_border);
    let o2 = process_triple(i, params.ab_mult_and_frq.w, ab_mult, valid_pixel, 6u, row_u32_base, bit_shift, inv_shift, needs_hi, is_border);

    stage1_a[i] = vec4<f32>(o0.x, o1.x, o2.x, 0.0);
    stage1_b[i] = vec4<f32>(o0.y, o1.y, o2.y, 0.0);

    let ir_val = min((o0.z + o1.z + o2.z) * 0.3333333 * params.phase_and_out_mult.w, 65535.0);
    ir_out[(DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH + x] = ir_val;
}
";

const WGSL_STAGE2_HELPER: &str = r"
fn compute_stage2(a: vec3<f32>, b: vec3<f32>, xmultiplier: f32, zmultiplier: f32) -> vec2<f32> {
    let zero_ab = (a == vec3<f32>(0.0)) & (b == vec3<f32>(0.0));
    let safe_a = select(a, vec3<f32>(1.0), zero_ab);
    var ph = select(atan2(b, safe_a), vec3<f32>(0.0), zero_ab);
    let wrap_s = ph + vec3<f32>(TWO_PI);
    let wrap_err = (wrap_s - vec3<f32>(TWO_PI)) - ph;
    let ph_wrapped = wrap_s + (vec3<f32>(TWO_PI_LO) - wrap_err);
    ph = select(ph, ph_wrapped, ph < vec3<f32>(0.0));
    ph = select(ph, vec3<f32>(0.0), ph >= vec3<f32>(TWO_PI));

    let ir = sqrt(a * a + b * b) * params.ab_mult_and_frq.x;
    let ir_sum = ir.x + ir.y + ir.z;
    let ir_min = min(ir.x, min(ir.y, ir.z));
    let ir_max = max(ir.x, max(ir.y, ir.z));

    var phase_final: f32 = 0.0;
    if (ir_min >= params.gaussian_8_and_dealias.z && ir_sum >= params.gaussian_8_and_dealias.w) {
        let t0 = fma(ph.x, K3_OVER_2PI_HI, ph.x * K3_OVER_2PI_LO);
        let t1 = fma(ph.y, K15_OVER_2PI_HI, ph.y * K15_OVER_2PI_LO);
        let t2 = fma(ph.z, K2_OVER_2PI_HI, ph.z * K2_OVER_2PI_LO);

        let t5 = floor((t1 - t0) * 0.333333 + 0.5) * 3.0 + t0;
        var t3 = -t2 + t5;
        let t4 = t3 * 2.0;
        let c1 = t4 >= -t4;
        let f1 = select(-2.0, 2.0, c1);
        let f2 = select(-0.5, 0.5, c1);
        t3 *= f2;
        t3 = (t3 - floor(t3)) * f1;

        let abs_t3 = abs(t3);
        let c2 = 0.5 < abs_t3 && abs_t3 < 1.5;
        var t6 = select(t5, t5 + 15.0, c2);
        var t7 = select(t1, t1 + 15.0, c2);
        var t8 = (floor((-t2 + t6) * 0.5 + 0.5) * 2.0 + t2) * 0.5;

        t6 *= 0.333333;
        t7 *= 0.066667;
        let t9 = t8 + t6 + t7;
        var t10 = t9 * 0.333333;

        t6 = fma(t6, TWO_PI, t6 * TWO_PI_LO);
        t7 = fma(t7, TWO_PI, t7 * TWO_PI_LO);
        t8 = fma(t8, TWO_PI, t8 * TWO_PI_LO);

        let t8_new = t7 * 0.826977 - t8 * 0.110264;
        let t6_new = t8 * 0.551318 - t6 * 0.826977;
        let t7_new = t6 * 0.110264 - t7 * 0.551318;
        t8 = t8_new;
        t6 = t6_new;
        t7 = t7_new;

        let norm = t8 * t8 + t6 * t6 + t7 * t7;
        if (t9 < 0.0) {
            t10 = 0.0;
        }

        let slope = params.confidence.x;
        let ir_x_raw = select(ir_max, ir_min, 0.0 < slope);
        var ir_x = log(max(ir_x_raw, 1e-30));
        ir_x = (ir_x * slope * 0.301030 + params.confidence.y) * 3.321928;
        ir_x = exp(ir_x);
        ir_x = clamp(ir_x, params.confidence.z, params.confidence.w);
        ir_x *= ir_x;

        if (ir_x >= norm) {
            phase_final = t10;
        } else {
            phase_final = 0.0;
        }
    }

    if (0.0 < phase_final) {
        phase_final += params.bilateral_and_phase.w;
    }

    let depth_linear = zmultiplier * phase_final;
    let max_depth = phase_final * params.gaussian_8_and_dealias.y * 2.0;

    var depth = depth_linear;
    if (0.0 < depth_linear && 0.0 < max_depth) {
        let x_scale = (xmultiplier * 90.0) / (max_depth * max_depth * 8192.0);
        var depth_fit = depth_linear / (-depth_linear * x_scale + 1.0);
        if (depth_fit < 0.0) {
            depth_fit = 0.0;
        }
        depth = depth_fit;
    }

    return vec2<f32>(depth, ir_sum);
}
";

const WGSL_FILTER1_STAGE2: &str = r"
@group(0) @binding(1) var<storage, read> stage1_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> stage1_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> x_table: array<f32>;
@group(0) @binding(4) var<storage, read> z_table: array<f32>;
@group(0) @binding(5) var<storage, read_write> depth_ir_edge: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> depth_out: array<f32>;

// 34x6 halo for 32x4 workgroup: 204 * 4 * 16 = 13,056 bytes (<= 16 KiB WebGPU default limit).
const TILE1_W: u32 = 34u;
var<workgroup> sh_a: array<vec4<f32>, 204>;
var<workgroup> sh_b: array<vec4<f32>, 204>;
var<workgroup> sh_na: array<vec4<f32>, 204>;
var<workgroup> sh_nb: array<vec4<f32>, 204>;

fn load_halo1_cell(lx: u32, ly: u32, base_x: i32, base_y: i32) {
    let gx = u32(clamp(base_x + i32(lx), 0, i32(DEPTH_WIDTH) - 1));
    let gy = u32(clamp(base_y + i32(ly), 0, i32(DEPTH_HEIGHT) - 1));
    let gidx = gy * DEPTH_WIDTH + gx;
    let a = stage1_a[gidx].xyz;
    let b = stage1_b[gidx].xyz;
    let n2 = a * a + b * b;
    let zero = (n2 == vec3<f32>(0.0));
    let inv = vec3<f32>(1.0) / sqrt(select(n2, vec3<f32>(1.0), zero));
    let slot = ly * TILE1_W + lx;
    sh_a[slot] = vec4<f32>(a, n2.x);
    sh_b[slot] = vec4<f32>(b, n2.y);
    sh_na[slot] = vec4<f32>(a * inv, n2.z);
    sh_nb[slot] = vec4<f32>(b * inv, 0.0);
}

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let base_x = i32(wid.x * 32u) - 1;
    let base_y = i32(wid.y * 4u) - 1;

    // Division-free coalesced halo load: 128 interior + 32 top + 32 bottom + 6 left + 6 right = 204.
    load_halo1_cell(lid.x + 1u, lid.y + 1u, base_x, base_y);
    if (lid.y == 0u) {
        load_halo1_cell(lid.x + 1u, 0u, base_x, base_y);
    } else if (lid.y == 3u) {
        load_halo1_cell(lid.x + 1u, 5u, base_x, base_y);
    } else if (lid.y == 1u && lid.x < 6u) {
        load_halo1_cell(0u, lid.x, base_x, base_y);
    } else if (lid.y == 2u && lid.x < 6u) {
        load_halo1_cell(33u, lid.x, base_x, base_y);
    }
    workgroupBarrier();

    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }
    let i = y * DEPTH_WIDTH + x;
    let cslot = (lid.y + 1u) * TILE1_W + (lid.x + 1u);
    let ca4 = sh_a[cslot];
    let cb4 = sh_b[cslot];
    let cna4 = sh_na[cslot];
    let cnb4 = sh_nb[cslot];
    let self_a = ca4.xyz;
    let self_b = cb4.xyz;

    var out_a = self_a;
    var out_b = self_b;
    var edge_ok_f: f32 = 1.0;

    if (x >= 1u && y >= 1u && x <= 510u && y <= 422u) {
        let ab_mult = params.ab_mult_and_frq.x;
        let jb_ab = params.bilateral_and_phase.x;
        let base_threshold = (jb_ab * jb_ab) / (ab_mult * ab_mult);

        let norm2 = vec3<f32>(ca4.w, cb4.w, cna4.w);
        var zero_poison = (norm2 == vec3<f32>(0.0));
        let c0 = norm2 < vec3<f32>(base_threshold);
        let threshold = select(vec3<f32>(base_threshold), vec3<f32>(0.0), c0);
        let jb_exp = select(vec3<f32>(params.bilateral_and_phase.z), vec3<f32>(0.0), c0);

        let m_norm_a = cna4.xyz;
        let m_norm_b = cnb4.xyz;

        var weight_acc = vec3<f32>(0.0);
        var weighted_a = vec3<f32>(0.0);
        var weighted_b = vec3<f32>(0.0);
        var dist_acc = vec3<f32>(0.0);

        let offsets = array<u32, 8>(
            cslot - TILE1_W - 1u,
            cslot - TILE1_W,
            cslot - TILE1_W + 1u,
            cslot - 1u,
            cslot + 1u,
            cslot + TILE1_W - 1u,
            cslot + TILE1_W,
            cslot + TILE1_W + 1u,
        );
        let gws = array<f32, 8>(
            params.gaussian_0_3.x,
            params.gaussian_0_3.y,
            params.gaussian_0_3.z,
            params.gaussian_0_3.w,
            params.gaussian_4_7.y,
            params.gaussian_4_7.z,
            params.gaussian_4_7.w,
            params.gaussian_8_and_dealias.x,
        );

        for (var k: u32 = 0u; k < 4u; k++) {
            let nslot = offsets[k];
            let gw = gws[k];
            let oa4 = sh_a[nslot];
            let ob4 = sh_b[nslot];
            let ona4 = sh_na[nslot];
            let onb4 = sh_nb[nslot];
            let o_norm2 = vec3<f32>(oa4.w, ob4.w, ona4.w);
            let is_neighbor_active = o_norm2 >= threshold;
            zero_poison = zero_poison | (is_neighbor_active & (o_norm2 == vec3<f32>(0.0)));

            let dist = (-(ona4.xyz * m_norm_a + onb4.xyz * m_norm_b) + vec3<f32>(1.0)) * 0.5;
            let exp_arg = vec3<f32>(-1.442695) * jb_exp * dist;
            let w = select(vec3<f32>(0.0), vec3<f32>(gw) * exp(exp_arg), is_neighbor_active);

            weighted_a += w * oa4.xyz;
            weighted_b += w * ob4.xyz;
            weight_acc += w;
            dist_acc += select(vec3<f32>(0.0), dist, is_neighbor_active);
        }

        let cw = params.gaussian_4_7.x;
        weight_acc += vec3<f32>(cw);
        weighted_a += cw * self_a;
        weighted_b += cw * self_b;

        for (var k: u32 = 4u; k < 8u; k++) {
            let nslot = offsets[k];
            let gw = gws[k];
            let oa4 = sh_a[nslot];
            let ob4 = sh_b[nslot];
            let ona4 = sh_na[nslot];
            let onb4 = sh_nb[nslot];
            let o_norm2 = vec3<f32>(oa4.w, ob4.w, ona4.w);
            let is_neighbor_active = o_norm2 >= threshold;
            zero_poison = zero_poison | (is_neighbor_active & (o_norm2 == vec3<f32>(0.0)));

            let dist = (-(ona4.xyz * m_norm_a + onb4.xyz * m_norm_b) + vec3<f32>(1.0)) * 0.5;
            let exp_arg = vec3<f32>(-1.442695) * jb_exp * dist;
            let w = select(vec3<f32>(0.0), vec3<f32>(gw) * exp(exp_arg), is_neighbor_active);

            weighted_a += w * oa4.xyz;
            weighted_b += w * ob4.xyz;
            weight_acc += w;
            dist_acc += select(vec3<f32>(0.0), dist, is_neighbor_active);
        }

        let valid_w = (weight_acc > vec3<f32>(0.0)) & (!zero_poison);
        let denom = select(vec3<f32>(1.0), weight_acc, valid_w);
        out_a = select(vec3<f32>(0.0), weighted_a / denom, valid_w);
        out_b = select(vec3<f32>(0.0), weighted_b / denom, valid_w);
        let edge_ok = (dist_acc < vec3<f32>(params.bilateral_and_phase.y)) & (!zero_poison);
        edge_ok_f = select(0.0, 1.0, all(edge_ok));
    }

    let di = compute_stage2(out_a, out_b, x_table[i], z_table[i]);
    if (params.flags.y != 0u) {
        depth_ir_edge[i] = vec4<f32>(di.x, di.y, edge_ok_f, 0.0);
    } else {
        depth_out[(DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH + x] = di.x;
    }
}
";

const WGSL_STAGE2: &str = r"
@group(0) @binding(1) var<storage, read> a_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> x_table: array<f32>;
@group(0) @binding(4) var<storage, read> z_table: array<f32>;
@group(0) @binding(5) var<storage, read_write> depth_ir_edge: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> depth_out: array<f32>;

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }
    let i = y * DEPTH_WIDTH + x;
    let di = compute_stage2(a_in[i].xyz, b_in[i].xyz, x_table[i], z_table[i]);
    if (params.flags.y != 0u) {
        depth_ir_edge[i] = vec4<f32>(di.x, di.y, 1.0, 0.0);
    } else {
        depth_out[(DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH + x] = di.x;
    }
}
";

const WGSL_FILTER2: &str = r"
@group(0) @binding(1) var<storage, read> depth_ir_edge: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> depth_out: array<f32>;

// 34x10 halo for 32x8 workgroup: 340 * 16 = 5,440 bytes (<= 16 KiB WebGPU default limit).
const TILE2_W: u32 = 34u;
var<workgroup> sh_tile2: array<vec4<f32>, 340>;

fn load_halo2_cell(lx: u32, ly: u32, base_x: i32, base_y: i32) {
    let gx = u32(clamp(base_x + i32(lx), 0, i32(DEPTH_WIDTH) - 1));
    let gy = u32(clamp(base_y + i32(ly), 0, i32(DEPTH_HEIGHT) - 1));
    sh_tile2[ly * TILE2_W + lx] = depth_ir_edge[gy * DEPTH_WIDTH + gx];
}

@compute @workgroup_size(32, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let base_x = i32(wid.x * 32u) - 1;
    let base_y = i32(wid.y * 8u) - 1;

    // Division-free coalesced halo load: 256 interior + 32 top + 32 bottom + 10 left + 10 right = 340.
    load_halo2_cell(lid.x + 1u, lid.y + 1u, base_x, base_y);
    if (lid.y == 0u) {
        load_halo2_cell(lid.x + 1u, 0u, base_x, base_y);
    } else if (lid.y == 7u) {
        load_halo2_cell(lid.x + 1u, 9u, base_x, base_y);
    } else if (lid.y == 1u && lid.x < 10u) {
        load_halo2_cell(0u, lid.x, base_x, base_y);
    } else if (lid.y == 2u && lid.x < 10u) {
        load_halo2_cell(33u, lid.x, base_x, base_y);
    }
    workgroupBarrier();

    let x = gid.x;
    let y = gid.y;
    if (x >= DEPTH_WIDTH || y >= DEPTH_HEIGHT) {
        return;
    }

    let cslot = (lid.y + 1u) * TILE2_W + (lid.x + 1u);
    let center = sh_tile2[cslot];
    let raw_depth = center.x;
    let ir_sum = center.y;

    var filtered: f32 = 0.0;
    if (raw_depth >= params.edge_b.w && raw_depth <= params.depth_and_flags.x) {
        if (x < 1u || y < 1u || x > 510u || y > 422u) {
            filtered = raw_depth;
        } else {
            var ir_sum_acc = ir_sum;
            var squared_ir_sum_acc = ir_sum * ir_sum;
            var min_depth = raw_depth;
            var max_depth = raw_depth;

            let offsets = array<u32, 8>(
                cslot - TILE2_W - 1u,
                cslot - TILE2_W,
                cslot - TILE2_W + 1u,
                cslot - 1u,
                cslot + 1u,
                cslot + TILE2_W - 1u,
                cslot + TILE2_W,
                cslot + TILE2_W + 1u,
            );
            for (var k: u32 = 0u; k < 8u; k++) {
                let other = sh_tile2[offsets[k]];
                ir_sum_acc += other.y;
                squared_ir_sum_acc += other.y * other.y;

                let gated_other_d = select(0.0, other.x, other.z > 0.5);
                if (0.0 < gated_other_d) {
                    min_depth = min(min_depth, gated_other_d);
                    max_depth = max(max_depth, gated_other_d);
                }
            }

            let var_num = squared_ir_sum_acc * 9.0 - ir_sum_acc * ir_sum_acc;
            let edge_avg = max(ir_sum_acc / 9.0, params.edge_a.x);
            let std_ok = (var_num >= 0.0)
                && (((sqrt(max(var_num, 0.0)) / 9.0) / edge_avg) >= params.edge_a.y);

            let abs_min_diff = abs(raw_depth - min_depth);
            let abs_max_diff = abs(raw_depth - max_depth);
            let avg_diff = (abs_min_diff + abs_max_diff) * 0.5;
            let max_abs_diff = max(abs_min_diff, abs_max_diff);

            let cond0 = (0.0 < raw_depth)
                && std_ok
                && (params.edge_a.z < abs_min_diff)
                && (params.edge_a.w < abs_max_diff)
                && (params.edge_b.x < max_abs_diff)
                && (params.edge_b.y < avg_diff);

            if (!cond0 && (center.z > 0.5) && !(0.0 > params.edge_b.z)) {
                filtered = raw_depth;
            }
        }
    }

    depth_out[(DEPTH_HEIGHT - 1u - y) * DEPTH_WIDTH + x] = filtered;
}
";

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

/// Configuration for selecting a `wgpu` GPU adapter for [`WgpuDepthPacketProcessor`].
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

struct PendingFrame {
    slot: usize,
    submission: Option<wgpu::SubmissionIndex>,
}

/// `wgpu` WGSL compute Time-of-Flight depth packet processor (`--features wgpu`).
///
/// Mirrors [`CpuDepthPacketProcessor`](crate::tof_cpu::CpuDepthPacketProcessor) with pre-allocated
/// GPU storage/uniform/staging buffers so [`Self::process`] and the double-buffered pipelined API
/// ([`Self::submit_frame`], [`Self::submit_and_collect`], [`Self::collect_frame`]) execute without
/// per-frame heap or GPU allocations and write directly into caller-provided `&mut [f32]` slices.
pub struct WgpuDepthPacketProcessor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_token: u64,
    adapter_info: wgpu::AdapterInfo,
    pipes: GpuPipelines,
    bufs: GpuBuffers,

    // Pre-allocated CPU staging scratch for calibration uploads (0 allocs on reload / process).
    p0_table0: Box<[u16]>,
    p0_table1: Box<[u16]>,
    p0_table2: Box<[u16]>,
    trig_upload_bytes: Box<[u8]>,
    x_table_host: Box<[f32]>,
    z_table_host: Box<[f32]>,
    xz_upload_bytes: Box<[u8]>,
    lut_upload_bytes: Box<[u8]>,
    lut11to16_host: [i16; DEPTH_LUT_SIZE],

    // Double-buffered staging status flags + in-flight pipelined slot state.
    map_status: [Arc<AtomicU8>; 2],
    pending: Option<PendingFrame>,
    next_slot: usize,

    config: DepthProcessorConfig,
    params: DepthProcessorParams,
    params_dirty: bool,
    has_p0_tables: bool,
    has_xz_tables: bool,
}

struct GpuBuffers {
    lut11to16: wgpu::Buffer,
    table_x: wgpu::Buffer,
    table_z: wgpu::Buffer,
    trig_tables: wgpu::Buffer,
    params: wgpu::Buffer,
    packets: [wgpu::Buffer; 2],
    stage1_a: wgpu::Buffer,
    stage1_b: wgpu::Buffer,
    depth_ir_edge: wgpu::Buffer,
    ir_out: wgpu::Buffer,
    depth_out: wgpu::Buffer,
    out_staging: [wgpu::Buffer; 2],
}

impl GpuBuffers {
    fn allocate(device: &wgpu::Device) -> Self {
        use wgpu::BufferUsages as U;
        let sb = |label, size, usage| create_storage_buf(device, label, size, usage);
        Self {
            lut11to16: sb("lut11to16", LUT_F32_BYTES, U::STORAGE | U::COPY_DST),
            table_x: sb("x_table", FRAME_F32_BYTES, U::STORAGE | U::COPY_DST),
            table_z: sb("z_table", FRAME_F32_BYTES, U::STORAGE | U::COPY_DST),
            trig_tables: sb("trig_tables", TRIG_TABLES_BYTES, U::STORAGE | U::COPY_DST),
            params: sb(
                "params",
                PARAMS_UNIFORM_BYTES as u64,
                U::UNIFORM | U::COPY_DST,
            ),
            packets: [
                sb("packet-0", PACKET_UPLOAD_BYTES, U::STORAGE | U::COPY_DST),
                sb("packet-1", PACKET_UPLOAD_BYTES, U::STORAGE | U::COPY_DST),
            ],
            stage1_a: sb("stage1_a", VEC4_F32_FRAME_BYTES, U::STORAGE),
            stage1_b: sb("stage1_b", VEC4_F32_FRAME_BYTES, U::STORAGE),
            depth_ir_edge: sb("depth_ir_edge", VEC4_F32_FRAME_BYTES, U::STORAGE),
            ir_out: sb("ir_out", FRAME_F32_BYTES, U::STORAGE | U::COPY_SRC),
            depth_out: sb("depth_out", FRAME_F32_BYTES, U::STORAGE | U::COPY_SRC),
            out_staging: [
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
            ],
        }
    }
}

pub(crate) fn request_adapter_and_device(
    options: WgpuBackendOptions,
) -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), Freenect2Error> {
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
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("freenect2-tof-device"),
        required_features: wgpu::Features::empty(),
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

struct GpuPipelines {
    stage1_pipeline: wgpu::ComputePipeline,
    filter1_stage2_pipeline: wgpu::ComputePipeline,
    stage2_pipeline: wgpu::ComputePipeline,
    filter2_pipeline: wgpu::ComputePipeline,
    stage1_bind_groups: [wgpu::BindGroup; 2],
    filter1_stage2_bind_group: wgpu::BindGroup,
    stage2_bind_group: wgpu::BindGroup,
    filter2_bind_group: wgpu::BindGroup,
}

impl GpuPipelines {
    fn build(device: &wgpu::Device, bufs: &GpuBuffers) -> Result<Self, Freenect2Error> {
        let stage1_pipeline = create_pipeline(device, "tof-stage1", &[WGSL_STAGE1])?;
        let filter1_stage2_pipeline = create_pipeline(
            device,
            "tof-filter1-stage2",
            &[WGSL_STAGE2_HELPER, WGSL_FILTER1_STAGE2],
        )?;
        let stage2_pipeline =
            create_pipeline(device, "tof-stage2", &[WGSL_STAGE2_HELPER, WGSL_STAGE2])?;
        let filter2_pipeline = create_pipeline(device, "tof-filter2", &[WGSL_FILTER2])?;

        let make_stage1_bg = |label, pkt_buf| {
            make_bind_group(
                device,
                label,
                &stage1_pipeline,
                &[
                    &bufs.params,
                    &bufs.lut11to16,
                    &bufs.table_z,
                    &bufs.trig_tables,
                    pkt_buf,
                    &bufs.stage1_a,
                    &bufs.stage1_b,
                    &bufs.ir_out,
                ],
            )
        };
        let stage1_bind_groups = [
            make_stage1_bg("stage1-bg-0", &bufs.packets[0]),
            make_stage1_bg("stage1-bg-1", &bufs.packets[1]),
        ];
        let filter1_stage2_bind_group = make_bind_group(
            device,
            "filter1-stage2-bg",
            &filter1_stage2_pipeline,
            &[
                &bufs.params,
                &bufs.stage1_a,
                &bufs.stage1_b,
                &bufs.table_x,
                &bufs.table_z,
                &bufs.depth_ir_edge,
                &bufs.depth_out,
            ],
        );
        let stage2_bind_group = make_bind_group(
            device,
            "stage2-bg",
            &stage2_pipeline,
            &[
                &bufs.params,
                &bufs.stage1_a,
                &bufs.stage1_b,
                &bufs.table_x,
                &bufs.table_z,
                &bufs.depth_ir_edge,
                &bufs.depth_out,
            ],
        );
        let filter2_bind_group = make_bind_group(
            device,
            "filter2-bg",
            &filter2_pipeline,
            &[&bufs.params, &bufs.depth_ir_edge, &bufs.depth_out],
        );

        Ok(Self {
            stage1_pipeline,
            filter1_stage2_pipeline,
            stage2_pipeline,
            filter2_pipeline,
            stage1_bind_groups,
            filter1_stage2_bind_group,
            stage2_bind_group,
            filter2_bind_group,
        })
    }
}

impl WgpuDepthPacketProcessor {
    /// Initialize a `wgpu` depth processor on the default high-performance adapter, without loaded
    /// `P0` or `X/Z` calibration tables.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] if no compatible `wgpu` compute adapter is
    /// found, or [`Freenect2Error::GpuDeviceRequest`] if device creation fails.
    pub fn uninitialized() -> Result<Self, Freenect2Error> {
        Self::uninitialized_with_options(WgpuBackendOptions::default())
    }

    /// Initialize a `wgpu` depth processor using explicit adapter selection options.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] or [`Freenect2Error::GpuDeviceRequest`].
    pub fn uninitialized_with_options(options: WgpuBackendOptions) -> Result<Self, Freenect2Error> {
        let (device, queue, adapter_info) = request_adapter_and_device(options)?;
        let bufs = GpuBuffers::allocate(&device);
        let pipes = GpuPipelines::build(&device, &bufs)?;

        let mut proc = Self {
            device,
            queue,
            device_token: NEXT_DEVICE_TOKEN.fetch_add(1, Ordering::Relaxed),
            adapter_info,
            pipes,
            bufs,
            p0_table0: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            p0_table1: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            p0_table2: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            trig_upload_bytes: vec![0_u8; TRIG_TABLES_F32_COUNT * 4].into_boxed_slice(),
            x_table_host: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            z_table_host: vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            xz_upload_bytes: vec![0_u8; DEPTH_PIXELS * 4].into_boxed_slice(),
            lut_upload_bytes: vec![0_u8; DEPTH_LUT_SIZE * 4].into_boxed_slice(),
            lut11to16_host: IrCameraTables::build_lookup_table(),
            map_status: [
                Arc::new(AtomicU8::new(MAP_PENDING)),
                Arc::new(AtomicU8::new(MAP_PENDING)),
            ],
            pending: None,
            next_slot: 0,
            config: DepthProcessorConfig::default(),
            params: DepthProcessorParams::default(),
            params_dirty: true,
            has_p0_tables: false,
            has_xz_tables: false,
        };

        proc.upload_default_lut();
        proc.flush_params();
        Ok(proc)
    }

    /// Construct a ready-to-run `wgpu` processor from IR intrinsics, vertically-flipped
    /// [`P0Tables`], and [`DepthProcessorConfig`].
    ///
    /// # Errors
    ///
    /// Returns GPU initialization errors or [`Freenect2Error::InvalidIrCameraParams`].
    pub fn new(
        ir_params: IrCameraParams,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Result<Self, Freenect2Error> {
        Self::new_with_options(ir_params, p0_tables, config, WgpuBackendOptions::default())
    }

    /// Construct a ready-to-run `wgpu` processor with explicit adapter options.
    ///
    /// # Errors
    ///
    /// Returns GPU initialization errors or [`Freenect2Error::InvalidIrCameraParams`].
    pub fn new_with_options(
        ir_params: IrCameraParams,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
        options: WgpuBackendOptions,
    ) -> Result<Self, Freenect2Error> {
        let mut proc = Self::uninitialized_with_options(options)?;
        proc.set_configuration(config);
        let _ = proc.load_ir_camera_params(ir_params)?;
        proc.load_p0_tables(p0_tables);
        Ok(proc)
    }

    /// Construct a ready-to-run `wgpu` processor from precomputed [`IrCameraTables`] and
    /// vertically-flipped [`P0Tables`].
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] or [`Freenect2Error::GpuDeviceRequest`].
    pub fn from_tables(
        ir_tables: &IrCameraTables,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Result<Self, Freenect2Error> {
        Self::from_tables_with_options(ir_tables, p0_tables, config, WgpuBackendOptions::default())
    }

    /// Construct a ready-to-run `wgpu` processor from precomputed tables and explicit GPU options.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::GpuAdapterUnavailable`] or [`Freenect2Error::GpuDeviceRequest`].
    pub fn from_tables_with_options(
        ir_tables: &IrCameraTables,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
        options: WgpuBackendOptions,
    ) -> Result<Self, Freenect2Error> {
        let mut proc = Self::uninitialized_with_options(options)?;
        proc.set_configuration(config);
        proc.x_table_host.copy_from_slice(ir_tables.x_table());
        proc.z_table_host.copy_from_slice(ir_tables.z_table());
        proc.lut11to16_host
            .copy_from_slice(ir_tables.lookup_table());
        write_le_f32_buffer(
            &proc.queue,
            &mut proc.xz_upload_bytes,
            &proc.bufs.table_x,
            ir_tables.x_table(),
        );
        write_le_f32_buffer(
            &proc.queue,
            &mut proc.xz_upload_bytes,
            &proc.bufs.table_z,
            ir_tables.z_table(),
        );
        proc.upload_lut(ir_tables.lookup_table());
        proc.has_xz_tables = true;
        proc.load_p0_tables(p0_tables);
        Ok(proc)
    }

    /// Metadata about the active `wgpu` GPU adapter.
    #[must_use]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Borrow the underlying `wgpu::Device` for sharing with GPU consumers (e.g.,
    /// [`WgpuRegistration`](crate::registration_wgpu::WgpuRegistration) or custom render passes).
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the underlying `wgpu::Queue`.
    #[must_use]
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Borrow the GPU-resident `512x424` `f32` IR output storage buffer (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn ir_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.ir_out
    }

    /// Borrow the GPU-resident `512x424` `f32` depth output storage buffer (`STORAGE | COPY_SRC`).
    #[must_use]
    pub const fn depth_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.depth_out
    }

    /// Returns `true` if a pipelined frame submitted via [`Self::submit_frame`] or
    /// [`Self::submit_and_collect`] has not yet been collected via [`Self::collect_frame`].
    #[must_use]
    pub const fn has_pending_frame(&self) -> bool {
        self.pending.is_some()
    }

    #[must_use]
    pub(crate) const fn device_token(&self) -> u64 {
        self.device_token
    }

    /// Update depth clipping and filter flags without allocating.
    pub fn set_configuration(&mut self, config: DepthProcessorConfig) {
        self.config = config;
        self.params.min_depth = config.min_depth * 1000.0;
        self.params.max_depth = config.max_depth * 1000.0;
        self.params_dirty = true;
    }

    /// Current depth processor configuration.
    #[must_use]
    pub const fn configuration(&self) -> DepthProcessorConfig {
        self.config
    }

    /// Override low-level `ToF` algorithm parameters without allocating, recomputing GPU
    /// trigonometry tables in place if `P0` tables are already loaded.
    pub fn set_parameters(&mut self, params: DepthProcessorParams) {
        let phase_changed =
            self.params.phase_in_rad.map(f32::to_bits) != params.phase_in_rad.map(f32::to_bits);
        self.params = params;
        self.config.min_depth = params.min_depth / 1000.0;
        self.config.max_depth = params.max_depth / 1000.0;
        self.params_dirty = true;
        if phase_changed && self.has_p0_tables {
            self.upload_trig_tables();
        }
    }

    /// Current low-level `ToF` algorithm parameters.
    #[must_use]
    pub const fn parameters(&self) -> &DepthProcessorParams {
        &self.params
    }

    /// Parse `P0TablesResponse` with vertical row flip (`y <-> 423 - y`) and upload to GPU without
    /// allocating.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if `buf` is
    /// shorter than `1_302_572` bytes.
    pub fn load_p0_tables_from_command_response(
        &mut self,
        buf: &[u8],
    ) -> Result<(), Freenect2Error> {
        parse_p0_tables_into(
            buf,
            &mut self.p0_table0,
            &mut self.p0_table1,
            &mut self.p0_table2,
            true,
        )?;
        self.upload_trig_tables();
        self.has_p0_tables = true;
        Ok(())
    }

    /// Upload already-parsed, vertically-flipped [`P0Tables`] to GPU without allocating.
    pub fn load_p0_tables(&mut self, tables: &P0Tables) {
        self.p0_table0.copy_from_slice(tables.p0table0());
        self.p0_table1.copy_from_slice(tables.p0table1());
        self.p0_table2.copy_from_slice(tables.p0table2());
        self.upload_trig_tables();
        self.has_p0_tables = true;
    }

    /// Compute and upload `X`/`Z` tables from `IrCameraParams` without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if `params` has zero focal length or
    /// non-finite values.
    pub fn load_ir_camera_params(
        &mut self,
        params: IrCameraParams,
    ) -> Result<usize, Freenect2Error> {
        validate_ir_camera_params(&params)?;
        let divergence = IrCameraTables::compute_xz_into(
            &params,
            &mut self.x_table_host,
            &mut self.z_table_host,
        )?;
        write_le_f32_buffer(
            &self.queue,
            &mut self.xz_upload_bytes,
            &self.bufs.table_x,
            &self.x_table_host,
        );
        write_le_f32_buffer(
            &self.queue,
            &mut self.xz_upload_bytes,
            &self.bufs.table_z,
            &self.z_table_host,
        );
        self.has_xz_tables = true;
        Ok(divergence)
    }

    /// Upload precomputed `X`/`Z` tables (`512 * 424` elements each) to GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if either slice length is not `512 * 424`.
    pub fn load_xz_tables(
        &mut self,
        x_table: &[f32],
        z_table: &[f32],
    ) -> Result<(), Freenect2Error> {
        for len in [x_table.len(), z_table.len()] {
            if len != DEPTH_PIXELS {
                return Err(Freenect2Error::InvalidBufferLength {
                    expected: DEPTH_PIXELS,
                    actual: len,
                });
            }
        }
        self.x_table_host.copy_from_slice(x_table);
        self.z_table_host.copy_from_slice(z_table);
        write_le_f32_buffer(
            &self.queue,
            &mut self.xz_upload_bytes,
            &self.bufs.table_x,
            x_table,
        );
        write_le_f32_buffer(
            &self.queue,
            &mut self.xz_upload_bytes,
            &self.bufs.table_z,
            z_table,
        );
        self.has_xz_tables = true;
        Ok(())
    }

    /// Upload a custom 2048-entry 11-bit-to-16-bit lookup table (`lut11to16`) to GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if `lut.len() != 2048`.
    pub fn load_lookup_table(&mut self, lut: &[i16]) -> Result<(), Freenect2Error> {
        if lut.len() != DEPTH_LUT_SIZE {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_LUT_SIZE,
                actual: lut.len(),
            });
        }
        self.lut11to16_host.copy_from_slice(lut);
        self.upload_lut(lut);
        Ok(())
    }

    /// Loaded `X` table (`512 * 424`), if initialized.
    #[must_use]
    pub fn x_table(&self) -> Option<&[f32]> {
        self.has_xz_tables.then_some(&self.x_table_host)
    }

    /// Loaded `Z` table (`512 * 424`), if initialized.
    #[must_use]
    pub fn z_table(&self) -> Option<&[f32]> {
        self.has_xz_tables.then_some(&self.z_table_host)
    }

    /// Current 2048-entry 11-bit-to-16-bit lookup table.
    #[must_use]
    pub const fn lookup_table(&self) -> &[i16; DEPTH_LUT_SIZE] {
        &self.lut11to16_host
    }

    fn validate_packet_and_calibration(&self, packet: &[u8]) -> Result<(), Freenect2Error> {
        if !self.has_p0_tables {
            return Err(Freenect2Error::MissingCalibration(
                MissingCalibration::P0Tables,
            ));
        }
        if !self.has_xz_tables {
            return Err(Freenect2Error::MissingCalibration(
                MissingCalibration::XzTables,
            ));
        }
        if packet.len() < DEPTH_MIN_PACKET_BYTES {
            return Err(ProtocolError::PacketTooShort {
                min: DEPTH_MIN_PACKET_BYTES,
                actual: packet.len(),
            }
            .into());
        }
        Ok(())
    }

    fn validate_output_slices(ir_out: &[f32], depth_out: &[f32]) -> Result<(), Freenect2Error> {
        for len in [ir_out.len(), depth_out.len()] {
            if len != DEPTH_PIXELS {
                return Err(Freenect2Error::InvalidBufferLength {
                    expected: DEPTH_PIXELS,
                    actual: len,
                });
            }
        }
        Ok(())
    }

    fn encode_compute_passes(&mut self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        if self.params_dirty {
            self.flush_params();
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tof-compute-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipes.stage1_pipeline);
        pass.set_bind_group(0, &self.pipes.stage1_bind_groups[slot], &[]);
        pass.dispatch_workgroups(DISPATCH_X, DISPATCH_Y_4, 1);

        if self.config.enable_bilateral_filter {
            pass.set_pipeline(&self.pipes.filter1_stage2_pipeline);
            pass.set_bind_group(0, &self.pipes.filter1_stage2_bind_group, &[]);
            pass.dispatch_workgroups(DISPATCH_X, DISPATCH_Y_4, 1);
        } else {
            pass.set_pipeline(&self.pipes.stage2_pipeline);
            pass.set_bind_group(0, &self.pipes.stage2_bind_group, &[]);
            pass.dispatch_workgroups(DISPATCH_X, DISPATCH_Y_4, 1);
        }

        if self.config.enable_edge_aware_filter {
            pass.set_pipeline(&self.pipes.filter2_pipeline);
            pass.set_bind_group(0, &self.pipes.filter2_bind_group, &[]);
            pass.dispatch_workgroups(DISPATCH_X, DISPATCH_Y_8, 1);
        }
    }

    fn submit_slot_async(&mut self, packet: &[u8], slot: usize) -> Option<wgpu::SubmissionIndex> {
        self.queue.write_buffer(
            &self.bufs.packets[slot],
            0,
            &packet[..DEPTH_MIN_PACKET_BYTES],
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tof-frame-encoder"),
            });
        self.encode_compute_passes(&mut encoder, slot);

        encoder.copy_buffer_to_buffer(
            &self.bufs.ir_out,
            0,
            &self.bufs.out_staging[slot],
            0,
            FRAME_F32_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.bufs.depth_out,
            0,
            &self.bufs.out_staging[slot],
            FRAME_F32_BYTES,
            FRAME_F32_BYTES,
        );

        let submission = self.queue.submit([encoder.finish()]);
        self.map_status[slot].store(MAP_PENDING, Ordering::Release);
        let flag = Arc::clone(&self.map_status[slot]);
        self.bufs.out_staging[slot]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                flag.store(
                    if res.is_ok() { MAP_OK } else { MAP_ERR },
                    Ordering::Release,
                );
            });
        submission
    }

    fn finish_slot_readback(
        &self,
        slot: usize,
        submission: Option<wgpu::SubmissionIndex>,
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            })
            .map_err(|e| Freenect2Error::GpuExecution(format!("wgpu device poll failed: {e}")))?;

        let mut status = self.map_status[slot].load(Ordering::Acquire);
        if status == MAP_PENDING {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            status = self.map_status[slot].load(Ordering::Acquire);
        }

        if status != MAP_OK {
            return Err(Freenect2Error::GpuExecution(format!(
                "staging buffer map failed (slot={slot}, status={status})"
            )));
        }

        let staging = &self.bufs.out_staging[slot];
        let copy_res = (|| -> Result<(), Freenect2Error> {
            let view = staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| Freenect2Error::GpuExecution(format!("out mapped range: {e}")))?;
            let split = DEPTH_PIXELS * 4;
            copy_le_f32_slice(&view[..split], ir_out);
            copy_le_f32_slice(&view[split..], depth_out);
            Ok(())
        })();

        staging.unmap();
        copy_res
    }

    /// Encode one raw Kinect v2 `ToF` packet into `encoder` without copying outputs back to the CPU.
    ///
    /// After submitting `encoder`, the resulting `512x424` `f32` frames reside in
    /// [`Self::ir_buffer`] and [`Self::depth_buffer`] for zero-readback GPU consumers such as
    /// [`WgpuRegistration`](crate::registration_wgpu::WgpuRegistration).
    ///
    /// # Errors
    ///
    /// Returns calibration/packet validation errors, or [`Freenect2Error::GpuExecution`] if a
    /// pipelined frame is currently pending (call [`Self::collect_frame`] first).
    pub fn encode_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        packet: &[u8],
    ) -> Result<(), Freenect2Error> {
        if self.pending.is_some() {
            return Err(Freenect2Error::GpuExecution(
                "cannot call encode_frame() while a pipelined frame is pending; call collect_frame() first"
                    .to_owned(),
            ));
        }
        self.validate_packet_and_calibration(packet)?;
        self.queue
            .write_buffer(&self.bufs.packets[0], 0, &packet[..DEPTH_MIN_PACKET_BYTES]);
        self.encode_compute_passes(encoder, 0);
        Ok(())
    }

    /// Process one raw Kinect v2 `ToF` packet (`>= 9 * 298_496` bytes) synchronously on the GPU
    /// via `wgpu`, writing `512x424` `ir_out` and `depth_out` directly into caller-provided slices
    /// without per-frame allocations.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::MissingCalibration`] if `P0` or `X/Z` tables have not been loaded.
    /// - [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if `packet.len() < 9 * 298_496`.
    /// - [`Freenect2Error::InvalidBufferLength`] if `ir_out.len() != 512 * 424` or `depth_out.len() != 512 * 424`.
    /// - [`Freenect2Error::GpuExecution`] if a pipelined frame is pending or GPU execution/mapping fails.
    pub fn process(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        if self.pending.is_some() {
            return Err(Freenect2Error::GpuExecution(
                "cannot call process() while a pipelined frame is pending; call collect_frame() first"
                    .to_owned(),
            ));
        }
        self.validate_packet_and_calibration(packet)?;
        Self::validate_output_slices(ir_out, depth_out)?;

        let submission = self.submit_slot_async(packet, 0);
        self.finish_slot_readback(0, submission, ir_out, depth_out)
    }

    /// Prime the double-buffered GPU pipeline by submitting frame 0 asynchronously without waiting
    /// for GPU completion.
    ///
    /// Follow with zero or more [`Self::submit_and_collect`] calls (overlapping frame `N+1` GPU
    /// upload/compute with frame `N` CPU readback) and drain the final frame with
    /// [`Self::collect_frame`].
    ///
    /// # Errors
    ///
    /// Returns calibration/packet validation errors, or [`Freenect2Error::GpuExecution`] if a
    /// pipelined frame is already pending.
    pub fn submit_frame(&mut self, packet: &[u8]) -> Result<(), Freenect2Error> {
        if self.pending.is_some() {
            return Err(Freenect2Error::GpuExecution(
                "a pipelined frame is already pending; call submit_and_collect() or collect_frame()"
                    .to_owned(),
            ));
        }
        self.validate_packet_and_calibration(packet)?;
        let slot = self.next_slot;
        self.next_slot ^= 1;
        let submission = self.submit_slot_async(packet, slot);
        self.pending = Some(PendingFrame { slot, submission });
        Ok(())
    }

    /// Submit the next `packet` onto the alternate double-buffered slot **before** waiting for and
    /// copying out the previously submitted frame into `ir_out` / `depth_out`.
    ///
    /// This overlaps `PCIe` upload and Vulkan/Metal/DX12 compute of frame `N+1` with staging map,
    /// readback copy, and downstream CPU work on frame `N` with zero per-frame allocations.
    ///
    /// # Errors
    ///
    /// Returns calibration/packet/buffer validation errors, or [`Freenect2Error::GpuExecution`] if
    /// no frame is currently pending (call [`Self::submit_frame`] first) or GPU mapping fails.
    pub fn submit_and_collect(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        let Some(prev) = self.pending.as_ref() else {
            return Err(Freenect2Error::GpuExecution(
                "no pipelined frame is pending; call submit_frame() first".to_owned(),
            ));
        };
        let prev_slot = prev.slot;
        self.validate_packet_and_calibration(packet)?;
        Self::validate_output_slices(ir_out, depth_out)?;

        let Some(prev) = self.pending.take() else {
            return Err(Freenect2Error::GpuExecution(
                "no pipelined frame is pending; call submit_frame() first".to_owned(),
            ));
        };
        let next_slot = prev_slot ^ 1;
        self.next_slot = prev_slot;

        // Overlap: submit next frame on the alternate slot before stalling on `prev`.
        let next_submission = self.submit_slot_async(packet, next_slot);
        self.pending = Some(PendingFrame {
            slot: next_slot,
            submission: next_submission,
        });

        self.finish_slot_readback(prev.slot, prev.submission, ir_out, depth_out)
    }

    /// Wait for and copy out the currently pending pipelined frame into `ir_out` and `depth_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if output lengths are wrong (leaving the
    /// pending frame intact), or [`Freenect2Error::GpuExecution`] if no frame is pending or
    /// readback fails.
    pub fn collect_frame(
        &mut self,
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        Self::validate_output_slices(ir_out, depth_out)?;
        let Some(prev) = self.pending.take() else {
            return Err(Freenect2Error::GpuExecution(
                "no pipelined frame is pending; call submit_frame() first".to_owned(),
            ));
        };
        self.finish_slot_readback(prev.slot, prev.submission, ir_out, depth_out)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn upload_trig_tables(&mut self) {
        let phase = self.params.phase_in_rad;
        let plane_bytes = DEPTH_PIXELS * 8;
        let tables: [&[u16]; 3] = [&self.p0_table0, &self.p0_table1, &self.p0_table2];
        for (freq, p0_slice) in tables.into_iter().enumerate() {
            let freq_base = freq * 3 * plane_bytes;
            let (p0_plane, rest) = self.trig_upload_bytes[freq_base..freq_base + 3 * plane_bytes]
                .split_at_mut(plane_bytes);
            let (p1_plane, p2_plane) = rest.split_at_mut(plane_bytes);
            let (dst0, _) = p0_plane.as_chunks_mut::<8>();
            let (dst1, _) = p1_plane.as_chunks_mut::<8>();
            let (dst2, _) = p2_plane.as_chunks_mut::<8>();
            for (((&p0_raw, out0), out1), out2) in p0_slice
                .iter()
                .zip(dst0.iter_mut())
                .zip(dst1.iter_mut())
                .zip(dst2.iter_mut())
            {
                let rad = (-f64::from(p0_raw) * P0_SCALE_RAD) as f32;
                let t0 = rad + phase[0];
                let t1 = rad + phase[1];
                let t2 = rad + phase[2];
                out0[0..4].copy_from_slice(&t0.cos().to_le_bytes());
                out0[4..8].copy_from_slice(&(-t0).sin().to_le_bytes());
                out1[0..4].copy_from_slice(&t1.cos().to_le_bytes());
                out1[4..8].copy_from_slice(&(-t1).sin().to_le_bytes());
                out2[0..4].copy_from_slice(&t2.cos().to_le_bytes());
                out2[4..8].copy_from_slice(&(-t2).sin().to_le_bytes());
            }
        }
        self.queue
            .write_buffer(&self.bufs.trig_tables, 0, &self.trig_upload_bytes);
    }

    fn upload_default_lut(&mut self) {
        let lut = self.lut11to16_host;
        self.upload_lut(&lut);
    }

    fn upload_lut(&mut self, lut: &[i16]) {
        let (dst_chunks, _) = self.lut_upload_bytes.as_chunks_mut::<4>();
        for (dst, &v) in dst_chunks.iter_mut().zip(lut.iter()) {
            *dst = f32::from(v).to_le_bytes();
        }
        self.queue
            .write_buffer(&self.bufs.lut11to16, 0, &self.lut_upload_bytes);
    }

    fn flush_params(&mut self) {
        let p = &self.params;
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
            u32::from(self.config.enable_bilateral_filter),
            u32::from(self.config.enable_edge_aware_filter),
            0,
            0,
        ];
        let mut bytes = [0_u8; PARAMS_UNIFORM_BYTES];
        let (byte_chunks, _) = bytes.as_chunks_mut::<4>();
        for (dst, &w) in byte_chunks.iter_mut().zip(words.iter()) {
            *dst = w.to_le_bytes();
        }
        self.queue.write_buffer(&self.bufs.params, 0, &bytes);
        self.params_dirty = false;
    }
}

pub(crate) fn write_le_f32_buffer(
    queue: &wgpu::Queue,
    staging: &mut [u8],
    buf: &wgpu::Buffer,
    src: &[f32],
) {
    let (dst_chunks, _) = staging.as_chunks_mut::<4>();
    for (dst, &v) in dst_chunks.iter_mut().zip(src.iter()) {
        *dst = v.to_le_bytes();
    }
    queue.write_buffer(buf, 0, staging);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::P0_TABLES_RESPONSE_SIZE;
    use crate::tof_cpu::CpuDepthPacketProcessor;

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

    fn test_ir_params() -> IrCameraParams {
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

    #[test]
    fn wgpu_negative_errors_and_basic_smoke() -> TestResult {
        let Some(mut proc) = gpu_or_skip(
            "wgpu_negative_errors_and_basic_smoke",
            WgpuDepthPacketProcessor::uninitialized(),
        )?
        else {
            return Ok(());
        };

        let packet = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        let mut ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];

        assert_eq!(
            proc.process(&packet, &mut ir, &mut depth),
            Err(Freenect2Error::MissingCalibration(
                MissingCalibration::P0Tables
            ))
        );

        let p0_buf = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
        proc.load_p0_tables_from_command_response(&p0_buf)?;
        assert_eq!(
            proc.process(&packet, &mut ir, &mut depth),
            Err(Freenect2Error::MissingCalibration(
                MissingCalibration::XzTables
            ))
        );

        proc.load_ir_camera_params(test_ir_params())?;
        assert_eq!(
            proc.process(&packet[..DEPTH_MIN_PACKET_BYTES - 1], &mut ir, &mut depth),
            Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
                min: DEPTH_MIN_PACKET_BYTES,
                actual: DEPTH_MIN_PACKET_BYTES - 1,
            }))
        );
        assert_eq!(
            proc.process(&packet, &mut ir[..DEPTH_PIXELS - 1], &mut depth),
            Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: DEPTH_PIXELS - 1,
            })
        );
        assert_eq!(
            proc.process(&packet, &mut ir, &mut depth[..DEPTH_PIXELS - 1]),
            Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: DEPTH_PIXELS - 1,
            })
        );

        proc.process(&packet, &mut ir, &mut depth)?;
        let mut cpu = CpuDepthPacketProcessor::uninitialized();
        cpu.load_p0_tables_from_command_response(&p0_buf)?;
        cpu.load_ir_camera_params(test_ir_params())?;
        let mut cpu_ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut cpu_depth = vec![0.0_f32; DEPTH_PIXELS];
        cpu.process(&packet, &mut cpu_ir, &mut cpu_depth)?;

        for ((&gi, &ci), (&gd, &cd)) in ir
            .iter()
            .zip(cpu_ir.iter())
            .zip(depth.iter().zip(cpu_depth.iter()))
        {
            assert!((gi - ci).abs() <= 1e-5, "ir mismatch: gpu={gi} cpu={ci}");
            assert!((gd - cd).abs() <= 1e-5, "depth mismatch: gpu={gd} cpu={cd}");
        }
        Ok(())
    }

    #[test]
    fn from_tables_xz_lut_and_set_parameters_sync() -> TestResult {
        let ir_params = test_ir_params();
        let tables = IrCameraTables::new(ir_params)?;
        let p0 = P0Tables::from_command_response(&vec![0x11_u8; P0_TABLES_RESPONSE_SIZE])?;
        let Some(mut proc) = gpu_or_skip(
            "from_tables_xz_lut_and_set_parameters_sync",
            WgpuDepthPacketProcessor::from_tables(
                &tables,
                &p0,
                DepthProcessorConfig {
                    min_depth: 0.8,
                    max_depth: 3.5,
                    enable_bilateral_filter: true,
                    enable_edge_aware_filter: false,
                },
            ),
        )?
        else {
            return Ok(());
        };
        assert_eq!(proc.x_table(), Some(tables.x_table()));
        assert_eq!(proc.z_table(), Some(tables.z_table()));
        assert_eq!(proc.parameters().min_depth.to_bits(), 800.0_f32.to_bits());
        assert_eq!(proc.parameters().max_depth.to_bits(), 3500.0_f32.to_bits());

        assert_eq!(
            proc.load_xz_tables(&vec![0.0_f32; DEPTH_PIXELS - 1], tables.z_table()),
            Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: DEPTH_PIXELS - 1,
            })
        );
        assert_eq!(
            proc.load_lookup_table(&[0_i16; DEPTH_LUT_SIZE - 1]),
            Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_LUT_SIZE,
                actual: DEPTH_LUT_SIZE - 1,
            })
        );

        let mut custom_params = *proc.parameters();
        custom_params.phase_in_rad = [0.1, 2.2, 4.3];
        custom_params.min_depth = 1200.0;
        custom_params.max_depth = 4000.0;
        proc.set_parameters(custom_params);
        assert!((proc.configuration().min_depth - 1.2).abs() < 1e-6);
        assert!((proc.configuration().max_depth - 4.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wgpu_matches_cpu_across_all_filter_modes_on_step_packet() -> TestResult {
        let ir_params = test_ir_params();
        let p0 = P0Tables::allocated();
        let mut lut = [0_i16; DEPTH_LUT_SIZE];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = if i < 1024 {
                i16::try_from(i).unwrap_or(0)
            } else {
                -i16::try_from(i - 1024).unwrap_or(0)
            };
        }
        lut[1024] = 32_767;

        let freqs = [3.0_f64, 15.0, 2.0];
        let phase_p = [
            0.0_f64,
            2.0 * std::f64::consts::PI / 3.0,
            4.0 * std::f64::consts::PI / 3.0,
        ];
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        for y in 0..DEPTH_HEIGHT {
            let depth_mm = if y < DEPTH_HEIGHT / 2 { 1550.0 } else { 2950.0 };
            let s_val = depth_mm / 625.0;
            for (f, &freq) in freqs.iter().enumerate() {
                let phi_f = ((s_val % freq) / freq) * two_pi;
                for (p, &pp) in phase_p.iter().enumerate() {
                    let sf = f * 3 + p;
                    let sample = (115.0_f64 * (phi_f + pp).cos()).round();
                    #[allow(clippy::cast_possible_truncation)]
                    let s_i16 = sample as i16;
                    let code = if s_i16 >= 0 {
                        u16::try_from(s_i16).unwrap_or(0)
                    } else {
                        1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                    };
                    let row_base = sf * crate::tof_cpu::DEPTH_SUBFRAME_BYTES
                        + y * crate::tof_cpu::DEPTH_SUBFRAME_ROW_BYTES;
                    for x in 1..(DEPTH_WIDTH - 1) {
                        let col_perm = (x >> 2) + ((x & 3) << 7);
                        let bit_pos = col_perm * 11;
                        let byte_off = row_base + (bit_pos >> 3);
                        let bit_shift = bit_pos & 7;
                        let cur = u32::from(pkt[byte_off])
                            | (u32::from(pkt[byte_off + 1]) << 8)
                            | (u32::from(*pkt.get(byte_off + 2).unwrap_or(&0)) << 16);
                        let val = cur | (u32::from(code & 0x7FF) << bit_shift);
                        let le = val.to_le_bytes();
                        pkt[byte_off] = le[0];
                        pkt[byte_off + 1] = le[1];
                        if let Some(b2) = pkt.get_mut(byte_off + 2) {
                            *b2 = le[2];
                        }
                    }
                }
            }
        }

        let Some(mut gpu) = gpu_or_skip(
            "wgpu_matches_cpu_across_all_filter_modes_on_step_packet",
            WgpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default()),
        )?
        else {
            return Ok(());
        };
        let mut cpu =
            CpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default())?;
        let mut params = *cpu.parameters();
        params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
        gpu.set_parameters(params);
        cpu.set_parameters(params);
        gpu.load_lookup_table(&lut)?;
        cpu.load_lookup_table(&lut)?;

        let mut g_ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut g_d = vec![0.0_f32; DEPTH_PIXELS];
        let mut c_ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut c_d = vec![0.0_f32; DEPTH_PIXELS];

        for (bilat, edge) in [(true, true), (true, false), (false, true), (false, false)] {
            let cfg = DepthProcessorConfig {
                enable_bilateral_filter: bilat,
                enable_edge_aware_filter: edge,
                ..DepthProcessorConfig::default()
            };
            gpu.set_configuration(cfg);
            cpu.set_configuration(cfg);
            gpu.process(&pkt, &mut g_ir, &mut g_d)?;
            cpu.process(&pkt, &mut c_ir, &mut c_d)?;

            let mut max_ir = 0.0_f32;
            let mut max_d = 0.0_f32;
            let mut valid_d = 0_usize;
            for i in 0..DEPTH_PIXELS {
                assert!(g_ir[i].is_finite() && g_d[i].is_finite());
                max_ir = max_ir.max((g_ir[i] - c_ir[i]).abs());
                max_d = max_d.max((g_d[i] - c_d[i]).abs());
                if g_d[i] > 1000.0 {
                    valid_d += 1;
                }
            }
            assert!(
                valid_d > 150_000,
                "expected valid step depths (bilat={bilat}, edge={edge})"
            );
            assert!(
                max_ir <= 5e-2,
                "wgpu vs cpu IR drift (bilat={bilat}, edge={edge}): max_ir={max_ir}"
            );
            assert!(
                max_d <= 5e-2,
                "wgpu vs cpu depth drift (bilat={bilat}, edge={edge}): max_d={max_d}"
            );
        }
        Ok(())
    }

    #[test]
    fn wgpu_pipelined_readback_matches_sync_bit_for_bit_and_validates_state() -> TestResult {
        let ir_params = test_ir_params();
        let p0 = P0Tables::allocated();
        let Some(mut gpu) = gpu_or_skip(
            "wgpu_pipelined_readback_matches_sync_bit_for_bit_and_validates_state",
            WgpuDepthPacketProcessor::new(ir_params, &p0, DepthProcessorConfig::default()),
        )?
        else {
            return Ok(());
        };

        // Build two distinct synthetic packets (A and B) so slot aliasing or cross-frame leaks
        // would immediately show up as bit mismatches.
        let mut pkt_a = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        let mut pkt_b = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
        for (i, b) in pkt_a.iter_mut().enumerate() {
            *b = u8::try_from((i.wrapping_mul(31).wrapping_add(7)) & 0xFF).unwrap_or(0);
        }
        for (i, b) in pkt_b.iter_mut().enumerate() {
            *b = u8::try_from((i.wrapping_mul(17).wrapping_add(113)) & 0xFF).unwrap_or(0);
        }

        let mut ref_ir_a = vec![0.0_f32; DEPTH_PIXELS];
        let mut ref_d_a = vec![0.0_f32; DEPTH_PIXELS];
        let mut ref_ir_b = vec![0.0_f32; DEPTH_PIXELS];
        let mut ref_d_b = vec![0.0_f32; DEPTH_PIXELS];
        gpu.process(&pkt_a, &mut ref_ir_a, &mut ref_d_a)?;
        gpu.process(&pkt_b, &mut ref_ir_b, &mut ref_d_b)?;

        let mut out_ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut out_d = vec![0.0_f32; DEPTH_PIXELS];

        // Collect/submit_and_collect without a pending frame fail cleanly.
        assert!(!gpu.has_pending_frame());
        assert!(gpu.collect_frame(&mut out_ir, &mut out_d).is_err());
        assert!(
            gpu.submit_and_collect(&pkt_a, &mut out_ir, &mut out_d)
                .is_err()
        );

        // Prime frame 0 (A) -> pipeline B, A, B -> drain final B.
        gpu.submit_frame(&pkt_a)?;
        assert!(gpu.has_pending_frame());
        assert!(gpu.submit_frame(&pkt_b).is_err());
        assert!(gpu.process(&pkt_b, &mut out_ir, &mut out_d).is_err());

        // Bad output slice must not clobber the pending frame.
        assert!(matches!(
            gpu.collect_frame(&mut out_ir[..DEPTH_PIXELS - 1], &mut out_d),
            Err(Freenect2Error::InvalidBufferLength { .. })
        ));
        assert!(gpu.has_pending_frame());

        gpu.submit_and_collect(&pkt_b, &mut out_ir, &mut out_d)?;
        assert_eq!(out_ir, ref_ir_a);
        assert_eq!(out_d, ref_d_a);

        gpu.submit_and_collect(&pkt_a, &mut out_ir, &mut out_d)?;
        assert_eq!(out_ir, ref_ir_b);
        assert_eq!(out_d, ref_d_b);

        gpu.submit_and_collect(&pkt_b, &mut out_ir, &mut out_d)?;
        assert_eq!(out_ir, ref_ir_a);
        assert_eq!(out_d, ref_d_a);

        gpu.collect_frame(&mut out_ir, &mut out_d)?;
        assert!(!gpu.has_pending_frame());
        assert_eq!(out_ir, ref_ir_b);
        assert_eq!(out_d, ref_d_b);
        Ok(())
    }
}
