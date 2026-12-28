//! Streaming KDE Stage 2: phase extraction, noise variance, hypothesis ranking, and 8-pixel
//! pruning block metadata.

#![forbid(unsafe_code)]

use super::tables::{
    FOURIER_TARGET_EPS, HYP_CONSTANTS, HYP_W1, HYP_W2, HYP_W3, INV_TWO_PI_F32, KDE_BLOCK_SHIFT,
    KDE_BLOCKS_PER_ROW, KdeParams, LOG2_E_F32, NUM_HYPOTHESES,
};
use crate::pool::fma_f32;
use crate::tof_cpu::DepthProcessorParams;
use crate::tof_cpu::simd_math::{fast_atan_octant_poly, fast_exp2_neg_x8};
use crate::types::DEPTH_WIDTH;

/// Branchless single-division 512-pixel `atan2(b, a)` wrapped to `[0, 2*pi)` scaled by `t_scale`
/// plus amplitude `sqrt(a^2 + b^2) * ab_mult`.
#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::needless_bitwise_bool,
    clippy::inline_always
)]
fn kde_atan2_amp_row_512<const USE_FMA: bool>(
    a: &[f32; DEPTH_WIDTH],
    b: &[f32; DEPTH_WIDTH],
    ab_mult: f32,
    freq_mult: f32,
    out_amp: &mut [f32; DEPTH_WIDTH],
    out_t: &mut [f32; DEPTH_WIDTH],
) {
    const PI: f32 = std::f32::consts::PI;
    const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
    const FRAC_PI_2: f32 = std::f32::consts::FRAC_PI_2;

    let t_scale = INV_TWO_PI_F32 * freq_mult;
    for i in 0..DEPTH_WIDTH {
        let fx = a[i];
        let fy = b[i];
        out_amp[i] = fma_f32::<USE_FMA>(fy, fy, fx * fx).sqrt() * ab_mult;

        let abs_x = fx.abs();
        let abs_y = fy.abs();
        let mn = if abs_x < abs_y { abs_x } else { abs_y };
        let mx = if abs_x > abs_y { abs_x } else { abs_y };
        let safe_mx = if mx > 0.0_f32 { mx } else { 1.0_f32 };
        let poly = fast_atan_octant_poly::<USE_FMA>(mn, safe_mx);
        let mut ang = if abs_y > abs_x {
            FRAC_PI_2 - poly
        } else {
            poly
        };
        if fx < 0.0_f32 {
            ang = PI - ang;
        }
        let phase = if fy < 0.0_f32 { TWO_PI - ang } else { ang };
        let zero_or_wrap = (mx == 0.0_f32) | (phase >= TWO_PI);
        let ph = if zero_or_wrap { 0.0_f32 } else { phase };
        out_t[i] = ph * t_scale;
    }
}

/// Branchless single-division 512-pixel phase-unwrapping variance accumulator across one frequency
/// channel: eliminates the 2 intermediate reciprocals by computing `atan(1 / sqrt(q^2 - 1))`
/// directly as `atan2(1, sqrt(q^2 - 1))` with one `sqrt` + one `div`.
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::inline_always)]
fn kde_phase_var_accum_row_512<const USE_FMA: bool>(
    ir: &[f32; DEPTH_WIDTH],
    ch: usize,
    var_sum: &mut [f32; DEPTH_WIDTH],
) {
    const HALF_PI: f32 = std::f32::consts::FRAC_PI_2;
    const ROOTS: [f32; 3] = [5.641_736_71, 4.317_051_82, 6.844_535_30];
    const G0: [f32; 3] = [0.821_128_845_1, 1.259_642_407, 0.644_792_803_5];
    const G1: [f32; 3] = [-0.002_601_348_899, -0.005_478_390_508, -0.000_962_727_364_9];
    const G2: [f32; 3] = [-3.549_793_908, -4.335_841_127, -3.368_205_575];

    let g0 = G0[ch];
    let g1 = G1[ch];
    let g2 = G2[ch];
    let root = ROOTS[ch];
    let root_half_pi = root * HALF_PI;

    for i in 0..DEPTH_WIDTH {
        let a = ir[i];
        let qi = fma_f32::<USE_FMA>(g1 * a, a, fma_f32::<USE_FMA>(g0, a, g2));
        let q2i = qi * qi;
        let gt1 = q2i > 1.0_f32;
        let s = (if gt1 { q2i - 1.0_f32 } else { 1.0_f32 }).sqrt();

        // `atan(1 / s) = atan2(1, s)`: `mn = min(1, s)`, `mx = max(1, s)`, `inv = (1 > s)`.
        let inv = s < 1.0_f32;
        let mn = if inv { s } else { 1.0_f32 };
        let mx = if inv { 1.0_f32 } else { s };
        let poly = fast_atan_octant_poly::<USE_FMA>(mn, mx);
        let atan_val = if inv { HALF_PI - poly } else { poly };

        let safe_a = if root < a { a } else { 1.0_f32 };
        let fallback = if root < a {
            root_half_pi / safe_a
        } else {
            HALF_PI
        };
        let sigma = if gt1 { atan_val } else { fallback };
        let clamped = if sigma > 0.001_f32 { sigma } else { 0.001_f32 };
        var_sum[i] = fma_f32::<USE_FMA>(clamped, clamped, var_sum[i]);
    }
}

pub(super) struct KdeStage2BandState<'a> {
    pub(super) band_rows: usize,
    pub(super) out_p_rev: [&'a mut [f32]; 3],
    pub(super) out_c_rev: [&'a mut [f32]; 3],
    pub(super) out_hg_rev: [&'a mut [f32]; 3],
    pub(super) out_rhc_rev: &'a mut [u8],
    pub(super) out_bmask_rev: &'a mut [u8],
    pub(super) out_bmin_rev: [&'a mut [f32]; 3],
    pub(super) out_bmax_rev: [&'a mut [f32]; 3],
}

#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_bitwise_bool,
    clippy::inline_always
)]
#[inline(always)]
pub(super) fn kde_stage2_row<const USE_FMA: bool>(
    local_y: usize,
    in_planes: [&[f32; DEPTH_WIDTH]; 6],
    params: &DepthProcessorParams,
    kde: &KdeParams,
    gauss_kernel: &[f32],
    radius: usize,
    use_three: bool,
    state: &mut KdeStage2BandState<'_>,
) {
    let ab_mult = params.ab_multiplier;
    let max_phase_allowed = params.max_depth * (9.0_f32 / 18_750.0_f32);
    let inv_phase_scale_log2 = (-0.5_f32 / kde.phase_confidence_scale) * LOG2_E_F32;
    let inv_unwrap_scale_log2 = (-0.5_f32 / kde.unwrapping_likelihood_scale) * LOG2_E_F32;

    let mut amp0_row = [0.0_f32; DEPTH_WIDTH];
    let mut amp1_row = [0.0_f32; DEPTH_WIDTH];
    let mut amp2_row = [0.0_f32; DEPTH_WIDTH];
    let mut t0_row = [0.0_f32; DEPTH_WIDTH];
    let mut t1_row = [0.0_f32; DEPTH_WIDTH];
    let mut t2_row = [0.0_f32; DEPTH_WIDTH];
    let mut var_row = [0.0_f32; DEPTH_WIDTH];

    kde_atan2_amp_row_512::<USE_FMA>(
        in_planes[0],
        in_planes[1],
        ab_mult,
        3.0_f32,
        &mut amp0_row,
        &mut t0_row,
    );
    kde_atan2_amp_row_512::<USE_FMA>(
        in_planes[2],
        in_planes[3],
        ab_mult,
        15.0_f32,
        &mut amp1_row,
        &mut t1_row,
    );
    kde_atan2_amp_row_512::<USE_FMA>(
        in_planes[4],
        in_planes[5],
        ab_mult,
        2.0_f32,
        &mut amp2_row,
        &mut t2_row,
    );

    kde_phase_var_accum_row_512::<USE_FMA>(&amp0_row, 0, &mut var_row);
    kde_phase_var_accum_row_512::<USE_FMA>(&amp1_row, 1, &mut var_row);
    kde_phase_var_accum_row_512::<USE_FMA>(&amp2_row, 2, &mut var_row);

    let dst_row = state.band_rows - 1 - local_y;
    let dst_off = dst_row * DEPTH_WIDTH;
    let mut row_mask = 0_u8;

    for chunk in (0..DEPTH_WIDTH).step_by(8) {
        let t0: [f32; 8] = t0_row[chunk..chunk + 8].try_into().unwrap_or([0.0; 8]);
        let t1: [f32; 8] = t1_row[chunk..chunk + 8].try_into().unwrap_or([0.0; 8]);
        let t2: [f32; 8] = t2_row[chunk..chunk + 8].try_into().unwrap_or([0.0; 8]);
        let mut ir_sum = [0.0_f32; 8];
        let mut var_sum = [0.0_f32; 8];
        for i in 0..8 {
            let x = chunk + i;
            ir_sum[i] = amp0_row[x] + amp1_row[x] + amp2_row[x];
            var_sum[i] = var_row[x] * inv_phase_scale_log2;
        }

        let (ph_hyp, errs) = if use_three {
            rank_hypotheses_x8::<true, USE_FMA>(t0, t1, t2)
        } else {
            rank_hypotheses_x8::<false, USE_FMA>(t0, t1, t2)
        };
        let mut ue0 = [0.0_f32; 8];
        let mut ue1 = [0.0_f32; 8];
        let mut ue2 = [0.0_f32; 8];
        for i in 0..8 {
            ue0[i] = errs[0][i] * inv_unwrap_scale_log2;
            ue1[i] = errs[1][i] * inv_unwrap_scale_log2;
            ue2[i] = errs[2][i] * inv_unwrap_scale_log2;
        }

        let plike = fast_exp2_neg_x8::<USE_FMA>(var_sum);
        let u0 = fast_exp2_neg_x8::<USE_FMA>(ue0);
        let u1 = fast_exp2_neg_x8::<USE_FMA>(ue1);
        let u2 = if use_three {
            fast_exp2_neg_x8::<USE_FMA>(ue2)
        } else {
            [0.0_f32; 8]
        };

        let d_off = dst_off + chunk;
        for i in 0..8 {
            let valid_plike = if (ir_sum[i] < 0.4_f32 * 65_535.0_f32) & plike[i].is_finite() {
                plike[i]
            } else {
                0.0_f32
            };
            let c0 = if ph_hyp[0][i] > max_phase_allowed {
                0.0_f32
            } else {
                valid_plike * u0[i]
            };
            let c1 = if ph_hyp[1][i] > max_phase_allowed {
                0.0_f32
            } else {
                valid_plike * u1[i]
            };
            state.out_p_rev[0][d_off + i] = ph_hyp[0][i];
            state.out_c_rev[0][d_off + i] = c0;
            state.out_p_rev[1][d_off + i] = ph_hyp[1][i];
            state.out_c_rev[1][d_off + i] = c1;
            if c0 > 0.0_f32 {
                row_mask |= 1;
            }
            if c1 > 0.0_f32 {
                row_mask |= 2;
            }
            if use_three {
                let c2 = if ph_hyp[2][i] > max_phase_allowed {
                    0.0_f32
                } else {
                    valid_plike * u2[i]
                };
                state.out_p_rev[2][d_off + i] = ph_hyp[2][i];
                state.out_c_rev[2][d_off + i] = c2;
                if c2 > 0.0_f32 {
                    row_mask |= 4;
                }
            }
        }
    }

    // Border columns `0` and `511` never participate in `filter_kde` neighborhoods.
    let n_hyps = if use_three { 3 } else { 2 };
    for row in state.out_c_rev.iter_mut().take(n_hyps) {
        row[dst_off] = 0.0_f32;
        row[dst_off + DEPTH_WIDTH - 1] = 0.0_f32;
    }
    state.out_rhc_rev[dst_row] = row_mask;

    // Build exact 8-pixel block phase bounds `[min_p, max_p]` and active hypothesis masks
    // for zero-overhead per-strip active phase bounds (Fourier) & spatial-phase pruning (fallback).
    let b_row_off = dst_row * KDE_BLOCKS_PER_ROW;
    for blk in 0..KDE_BLOCKS_PER_ROW {
        let x_start = dst_off + (blk << KDE_BLOCK_SHIFT);
        let mut bm = 0_u8;
        for h in 0..n_hyps {
            let ps = &state.out_p_rev[h][x_start..x_start + (1 << KDE_BLOCK_SHIFT)];
            let cs = &state.out_c_rev[h][x_start..x_start + (1 << KDE_BLOCK_SHIFT)];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            let mut any = false;
            for i in 0..(1 << KDE_BLOCK_SHIFT) {
                if cs[i] > 0.0_f32 {
                    let pv = ps[i];
                    if pv < mn {
                        mn = pv;
                    }
                    if pv > mx {
                        mx = pv;
                    }
                    any = true;
                }
            }
            if any {
                bm |= 1_u8 << h;
            }
            state.out_bmin_rev[h][b_row_off + blk] = mn;
            state.out_bmax_rev[h][b_row_off + blk] = mx;
        }
        state.out_bmask_rev[b_row_off + blk] = bm;
    }

    // Compute per-hypothesis horizontal Gaussian sums (needed only if spatial fallback triggers;
    // cheap symmetric 1D blur, ~0.08 ms/frame across 8 workers).
    let sigma = f64::from(kde.kde_sigma_sqr).sqrt();
    let d_cut = sigma * (2.0 * (2.0 / FOURIER_TARGET_EPS).ln()).sqrt();
    let max_period = f64::from(max_phase_allowed) + 2.0 * d_cut;
    let w0_worst = (2.0 * std::f64::consts::PI) / max_period;
    let c0_worst = (2.0 * std::f64::consts::PI).sqrt() * sigma / max_period;
    let worst_k_fits = (2.0 * c0_worst * (-0.5 * (33.0 * w0_worst * sigma).powi(2)).exp())
        < (FOURIER_TARGET_EPS * 0.25);

    if !worst_k_fits {
        for h in 0..n_hyps {
            let hg_dst = &mut state.out_hg_rev[h][dst_off..dst_off + DEPTH_WIDTH];
            if (row_mask & (1_u8 << h)) == 0 {
                hg_dst.fill(0.0_f32);
            } else {
                horizontal_gauss_row(
                    &state.out_c_rev[h][dst_off..dst_off + DEPTH_WIDTH],
                    gauss_kernel,
                    radius,
                    hg_dst,
                );
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn horizontal_gauss_row(csum: &[f32], gauss_kernel: &[f32], radius: usize, out: &mut [f32]) {
    let kw = 2 * radius + 1;
    out[0] = 0.0_f32;
    out[DEPTH_WIDTH - 1] = 0.0_f32;

    let fast_start = (radius + 1).min(DEPTH_WIDTH - 1);
    for (x, dst) in out.iter_mut().enumerate().take(fast_start).skip(1) {
        let from_k = radius + 1 - x;
        let to_k = (radius + 510 - x).min(kw - 1);
        let mut acc = 0.0_f32;
        for (k, &g) in gauss_kernel.iter().enumerate().take(to_k + 1).skip(from_k) {
            let nx = x + k - radius;
            acc += g * csum[nx];
        }
        *dst = acc;
    }

    let fast_end = (DEPTH_WIDTH - 1 - radius).max(fast_start);
    let mut x = fast_start;
    let g_center = gauss_kernel[radius];
    while x + 8 <= fast_end {
        let src = &csum[x - radius..x + radius + 8];
        let mut acc = [0.0_f32; 8];
        for i in 0..8 {
            acc[i] = g_center * src[radius + i];
        }
        for d in 1..=radius {
            let g = gauss_kernel[radius - d];
            let lo = radius - d;
            let hi = radius + d;
            for i in 0..8 {
                acc[i] += g * (src[lo + i] + src[hi + i]);
            }
        }
        out[x..x + 8].copy_from_slice(&acc);
        x += 8;
    }

    for (xr, dst) in out.iter_mut().enumerate().take(DEPTH_WIDTH - 1).skip(x) {
        let from_k = if xr > radius { 0 } else { radius + 1 - xr };
        let to_k = (radius + 510 - xr).min(kw - 1);
        let mut acc = 0.0_f32;
        for (k, &g) in gauss_kernel.iter().enumerate().take(to_k + 1).skip(from_k) {
            let nx = xr + k - radius;
            acc += g * csum[nx];
        }
        *dst = acc;
    }
}

#[inline(always)]
#[allow(clippy::many_single_char_names, clippy::inline_always)]
pub(super) fn rank_hypotheses_x8<const USE_THREE: bool, const USE_FMA: bool>(
    t0: [f32; 8],
    t1: [f32; 8],
    t2: [f32; 8],
) -> ([[f32; 8]; 3], [[f32; 8]; 3]) {
    let mut d1 = [0.0_f32; 8];
    let mut d2 = [0.0_f32; 8];
    let mut d3 = [0.0_f32; 8];
    let mut base_ph = [0.0_f32; 8];
    for lane in 0..8 {
        d1[lane] = t1[lane] - t0[lane];
        d2[lane] = t2[lane] - t0[lane];
        d3[lane] = t2[lane] - t1[lane];
        base_ph[lane] = (t2[lane] * 0.5_f32 + t1[lane] / 15.0_f32 + t0[lane] / 3.0_f32) / 3.0_f32;
    }

    let mut err_min0 = [100_000.0_f32; 8];
    let mut err_min1 = [200_000.0_f32; 8];
    let mut err_min2 = [300_000.0_f32; 8];
    let mut ind_min0 = [0_u32; 8];
    let mut ind_min1 = [0_u32; 8];
    let mut ind_min2 = [0_u32; 8];

    for i in 0..NUM_HYPOTHESES {
        let kc = HYP_CONSTANTS.k_const[i];
        let uc = HYP_CONSTANTS.u_coeff[i];
        let vc = HYP_CONSTANTS.v_coeff[i];
        #[allow(clippy::cast_possible_truncation)]
        let idx = i as u32;
        for lane in 0..8 {
            let err = fma_f32::<USE_FMA>(vc, d2[lane], fma_f32::<USE_FMA>(uc, d1[lane], kc));
            let lt0 = err < err_min0[lane];
            let lt1 = err < err_min1[lane];
            if USE_THREE {
                let lt2 = err < err_min2[lane];
                err_min2[lane] = if lt1 {
                    err_min1[lane]
                } else if lt2 {
                    err
                } else {
                    err_min2[lane]
                };
                ind_min2[lane] = if lt1 {
                    ind_min1[lane]
                } else if lt2 {
                    idx
                } else {
                    ind_min2[lane]
                };
            }
            err_min1[lane] = if lt0 {
                err_min0[lane]
            } else if lt1 {
                err
            } else {
                err_min1[lane]
            };
            ind_min1[lane] = if lt0 {
                ind_min0[lane]
            } else if lt1 {
                idx
            } else {
                ind_min1[lane]
            };
            err_min0[lane] = if lt0 { err } else { err_min0[lane] };
            ind_min0[lane] = if lt0 { idx } else { ind_min0[lane] };
        }
    }

    let mut phases = [[0.0_f32; 8]; 3];
    let mut errs = [[0.0_f32; 8]; 3];
    for lane in 0..8 {
        let idx0 = ind_min0[lane] as usize;
        let e1_0 = HYP_CONSTANTS.c1[idx0] - d1[lane];
        let e2_0 = HYP_CONSTANTS.c2[idx0] - d2[lane];
        let e3_0 = HYP_CONSTANTS.c3[idx0] - d3[lane];
        phases[0][lane] = base_ph[lane] + HYP_CONSTANTS.ph_off[idx0];
        errs[0][lane] = HYP_W1 * e1_0 * e1_0 + HYP_W2 * e2_0 * e2_0 + HYP_W3 * e3_0 * e3_0;

        let idx1 = ind_min1[lane] as usize;
        let e1_1 = HYP_CONSTANTS.c1[idx1] - d1[lane];
        let e2_1 = HYP_CONSTANTS.c2[idx1] - d2[lane];
        let e3_1 = HYP_CONSTANTS.c3[idx1] - d3[lane];
        phases[1][lane] = base_ph[lane] + HYP_CONSTANTS.ph_off[idx1];
        errs[1][lane] = HYP_W1 * e1_1 * e1_1 + HYP_W2 * e2_1 * e2_1 + HYP_W3 * e3_1 * e3_1;

        if USE_THREE {
            let idx2 = ind_min2[lane] as usize;
            let e1_2 = HYP_CONSTANTS.c1[idx2] - d1[lane];
            let e2_2 = HYP_CONSTANTS.c2[idx2] - d2[lane];
            let e3_2 = HYP_CONSTANTS.c3[idx2] - d3[lane];
            phases[2][lane] = base_ph[lane] + HYP_CONSTANTS.ph_off[idx2];
            errs[2][lane] = HYP_W1 * e1_2 * e1_2 + HYP_W2 * e2_2 * e2_2 + HYP_W3 * e3_2 * e3_2;
        }
    }
    (phases, errs)
}
