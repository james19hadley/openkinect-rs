//! Filter 2: 3x3 edge-aware flying-pixel depth filter and `[min_depth, max_depth]` range clipping.

#![forbid(unsafe_code)]

use super::simd_math::{all_edge_ones, cpp_max, simd_abs_f32s, simd_cpp_max};
use super::tables::{DepthProcessorParams, PAD_WIDTH};
use crate::types::{DEPTH_HEIGHT, DEPTH_WIDTH};

const FILTER2_NEIGHBORS: [(usize, isize); 8] = [
    (0, -1),
    (0, 0),
    (0, 1),
    (1, -1),
    (1, 1),
    (2, -1),
    (2, 0),
    (2, 1),
];

#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::manual_midpoint,
    clippy::too_many_lines,
    clippy::inline_always
)]
#[inline(always)]
pub(super) fn filter2_row_padded<S: pulp::Simd>(
    simd: S,
    y: usize,
    raw_row: &[f32; PAD_WIDTH],
    gated_rows: [&[f32; PAD_WIDTH]; 3],
    ir_rows: [&[f32; PAD_WIDTH]; 3],
    edge_row: &[u8; DEPTH_WIDTH],
    params: &DepthProcessorParams,
    depth_out: &mut [f32; DEPTH_WIDTH],
) {
    let min_d = params.min_depth;
    let max_d = params.max_depth;

    if y == 0 || y == DEPTH_HEIGHT - 1 {
        let rr = &raw_row[1..=DEPTH_WIDTH];
        for x in 0..DEPTH_WIDTH {
            let rd = rr[x];
            depth_out[x] = if rd >= min_d && rd <= max_d {
                rd
            } else {
                0.0_f32
            };
        }
        return;
    }

    let lanes = S::F32_LANES;
    let avg_min = params.edge_ab_avg_min_value;
    let std_thr = params.edge_ab_std_dev_threshold;
    let max_edge_neg = 0.0_f32 > params.max_edge_count;

    if max_edge_neg {
        depth_out.fill(0.0_f32);
    } else {
        let n_chunks = DEPTH_WIDTH / lanes;
        let (raw_v, _) = S::as_simd_f32s(&raw_row[1..=DEPTH_WIDTH]);
        let g_nbr_v: [&[S::f32s]; 8] = [
            S::as_simd_f32s(&gated_rows[0][0..DEPTH_WIDTH]).0,
            S::as_simd_f32s(&gated_rows[0][1..=DEPTH_WIDTH]).0,
            S::as_simd_f32s(&gated_rows[0][2..DEPTH_WIDTH + 2]).0,
            S::as_simd_f32s(&gated_rows[1][0..DEPTH_WIDTH]).0,
            S::as_simd_f32s(&gated_rows[1][2..DEPTH_WIDTH + 2]).0,
            S::as_simd_f32s(&gated_rows[2][0..DEPTH_WIDTH]).0,
            S::as_simd_f32s(&gated_rows[2][1..=DEPTH_WIDTH]).0,
            S::as_simd_f32s(&gated_rows[2][2..DEPTH_WIDTH + 2]).0,
        ];
        let (out_v, _) = S::as_mut_simd_f32s(depth_out);

        let v_zero = simd.splat_f32s(0.0_f32);
        let v_half = simd.splat_f32s(0.5_f32);
        let v_min_d = simd.splat_f32s(min_d);
        let v_max_d = simd.splat_f32s(max_d);
        let v_close_thr = simd.splat_f32s(params.edge_close_delta_threshold);
        let v_far_thr = simd.splat_f32s(params.edge_far_delta_threshold);
        let v_max_delta_thr = simd.splat_f32s(params.edge_max_delta_threshold);
        let v_avg_delta_thr = simd.splat_f32s(params.edge_avg_delta_threshold);

        for ci in 0..n_chunks {
            let x = ci * lanes;
            let p = x + 1;
            let rr = raw_v[ci];

            let mut min_nb = rr;
            let mut max_nb = rr;
            for nbr in g_nbr_v {
                let gv = nbr[ci];
                let pos = simd.greater_than_f32s(gv, v_zero);
                let cmin = simd.select_f32s(pos, gv, min_nb);
                let cmax = simd.select_f32s(pos, gv, max_nb);
                min_nb = simd.select_f32s(simd.less_than_f32s(cmin, min_nb), cmin, min_nb);
                max_nb = simd.select_f32s(simd.less_than_f32s(max_nb, cmax), cmax, max_nb);
            }

            let in_range = simd.and_m32s(
                simd.greater_than_or_equal_f32s(rr, v_min_d),
                simd.less_than_or_equal_f32s(rr, v_max_d),
            );
            let er = &edge_row[x..x + lanes];
            let keep_v = if all_edge_ones(er) {
                simd.select_f32s(in_range, rr, v_zero)
            } else {
                let mut e_u32 = [0_u32; 16];
                for i in 0..lanes {
                    e_u32[i] = u32::from(er[i] == 1);
                }
                let e_mask =
                    simd.equal_u32s(S::as_simd_u32s(&e_u32[..lanes]).0[0], simd.splat_u32s(1));
                simd.select_f32s(simd.and_m32s(in_range, e_mask), rr, v_zero)
            };

            let abs_min_diff = simd_abs_f32s(simd, simd.sub_f32s(rr, min_nb));
            let abs_max_diff = simd_abs_f32s(simd, simd.sub_f32s(rr, max_nb));
            let avg_diff = simd.mul_f32s(simd.add_f32s(abs_min_diff, abs_max_diff), v_half);
            let max_abs_diff = simd_cpp_max(simd, abs_min_diff, abs_max_diff);

            let cand = simd.and_m32s(
                simd.and_m32s(
                    simd.greater_than_f32s(keep_v, v_zero),
                    simd.greater_than_f32s(abs_min_diff, v_close_thr),
                ),
                simd.and_m32s(
                    simd.greater_than_f32s(abs_max_diff, v_far_thr),
                    simd.and_m32s(
                        simd.greater_than_f32s(max_abs_diff, v_max_delta_thr),
                        simd.greater_than_f32s(avg_diff, v_avg_delta_thr),
                    ),
                ),
            );

            if simd.first_true_m32s(cand) < lanes {
                let mut kbuf = [0.0_f32; 16];
                let mut cbuf = [0_u32; 16];
                S::as_mut_simd_f32s(&mut kbuf[..lanes]).0[0] = keep_v;
                S::as_mut_simd_u32s(&mut cbuf[..lanes]).0[0] =
                    simd.select_u32s(cand, simd.splat_u32s(1), simd.splat_u32s(0));
                for i in 0..lanes {
                    if cbuf[i] != 0 {
                        let pi = p + i;
                        let ic = ir_rows[1][pi];
                        let mut ir_acc = ic;
                        let mut ir_sq_acc = ic * ic;
                        for (ry, dx) in FILTER2_NEIGHBORS {
                            let iv = ir_rows[ry][pi.wrapping_add_signed(dx)];
                            ir_acc += iv;
                            ir_sq_acc += iv * iv;
                        }
                        let tmp0 = (ir_sq_acc * 9.0_f32 - ir_acc * ir_acc).sqrt() / 9.0_f32;
                        let edge_avg = cpp_max(ir_acc / 9.0_f32, avg_min);
                        if (tmp0 / edge_avg) >= std_thr {
                            kbuf[i] = 0.0_f32;
                        }
                    }
                }
                out_v[ci] = S::as_simd_f32s(&kbuf[..lanes]).0[0];
            } else {
                out_v[ci] = keep_v;
            }
        }
    }

    // Border columns x = 0 and x = 511 only receive min/max range clipping.
    let r0 = raw_row[1];
    depth_out[0] = if r0 >= min_d && r0 <= max_d {
        r0
    } else {
        0.0_f32
    };
    let r_last = raw_row[DEPTH_WIDTH];
    depth_out[DEPTH_WIDTH - 1] = if r_last >= min_d && r_last <= max_d {
        r_last
    } else {
        0.0_f32
    };
}
