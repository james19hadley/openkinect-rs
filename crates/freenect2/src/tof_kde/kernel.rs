//! Exact 8-wide SIMD spatial KDE fallback kernels, scalar reference kernel, and depth
//! projection pixel finalizer.

#![forbid(unsafe_code)]

use super::tables::{KDE_BLOCK_SHIFT, KDE_BLOCKS_PER_ROW, KdeParams, LOG2_E_F32};
use crate::pool::fma_f32;
use crate::tof_cpu::DepthProcessorParams;
use crate::tof_cpu::simd_math::{EXP2_NEG_CLAMP, fast_exp2_neg_x8, fast_exp2_neg_x8_clamped};
use crate::types::{DEPTH_HEIGHT, DEPTH_WIDTH};

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::inline_always
)]
pub(super) fn filter_kde_band_spatial<const N_HYPS: usize, const USE_FMA: bool>(
    y0: usize,
    y1: usize,
    phases: [&[f32]; 3],
    confs: [&[f32]; 3],
    horiz_gauss_h: [&[f32]; 3],
    mut sg_band_h: [&mut [f32]; 3],
    row_has_conf: &[u8],
    block_mask: &[u8],
    block_min_p: [&[f32]; 3],
    block_max_p: [&[f32]; 3],
    gauss_kernel: &[f32],
    x_table: &[f32],
    z_table: &[f32],
    params: &DepthProcessorParams,
    kde: &KdeParams,
    out_band: &mut [f32],
) {
    const STRIP_WIDTH: usize = 64;
    // Exact-at-0 degree-5 minimax polynomial for `exp(u)` on `u in [-1.0, 0.0]`
    // (`max abs error = 4.77e-7`, `k(0) == 1.0` bit-exact) with `inv_2sigma2` absorbed into
    // `poly_k` for range-reduction-free SIMD across `5x` wider phase spans (`d_small ~ 0.22`).
    const SMALL_U_LIMIT: f32 = 1.0_f32;
    const POLY_C1: f32 = 0.999_978_36_f32;
    const POLY_C2: f32 = 0.499_685_f32;
    const POLY_C3: f32 = 0.165_167_78_f32;
    const POLY_C4: f32 = 0.038_500_33_f32;
    const POLY_C5: f32 = 0.005_160_214_4_f32;
    let radius = kde.kde_neighborhood_size.clamp(1, 16);
    let r_i = isize::try_from(radius).unwrap_or(16);
    let inv_2sigma2 = -0.5_f32 / kde.kde_sigma_sqr;
    let inv_2sigma2_log2 = inv_2sigma2 * LOG2_E_F32;
    let cutoff_sq = (EXP2_NEG_CLAMP / inv_2sigma2_log2).max(0.0_f32);
    let d_cutoff = cutoff_sq.sqrt();
    let d_small = if -inv_2sigma2 < 1.0e5_f32 {
        (SMALL_U_LIMIT / (-inv_2sigma2)).sqrt()
    } else {
        0.0_f32
    };
    let s2 = inv_2sigma2 * inv_2sigma2;
    let s3 = s2 * inv_2sigma2;
    let s4 = s2 * s2;
    let poly_k = [
        POLY_C1 * inv_2sigma2,
        POLY_C2 * s2,
        POLY_C3 * s3,
        POLY_C4 * s4,
        POLY_C5 * s4 * inv_2sigma2,
    ];
    let band_rows = y1 - y0;

    // Separable vertical Gaussian pass per hypothesis for exact branch-and-bound pruning.
    for h in 0..N_HYPS {
        let h_bit = 1_u8 << h;
        let hg = horiz_gauss_h[h];
        let sg_band = &mut sg_band_h[h];
        for local_y in 0..band_rows {
            let out_y = y0 + local_y;
            let oy_i = isize::try_from(out_y).unwrap_or(0);
            let from_y = if out_y > radius { -r_i } else { -oy_i + 1 };
            let to_y = if out_y + radius < 423 {
                r_i
            } else {
                423 - oy_i
            };
            let sg_row = &mut sg_band[local_y * DEPTH_WIDTH..(local_y + 1) * DEPTH_WIDTH];
            sg_row.fill(0.0_f32);
            for dy in from_y..=to_y {
                let ny = usize::try_from(oy_i + dy).unwrap_or(0);
                if (row_has_conf[ny] & h_bit) == 0 {
                    continue;
                }
                let gy = gauss_kernel[usize::try_from(dy + r_i).unwrap_or(0)];
                let hg_row = &hg[ny * DEPTH_WIDTH..(ny + 1) * DEPTH_WIDTH];
                for (dst, &src) in sg_row.iter_mut().zip(hg_row.iter()) {
                    *dst = fma_f32::<USE_FMA>(gy, src, *dst);
                }
            }
        }
    }

    let fast_start = (radius + 1).min(DEPTH_WIDTH - 1);
    let fast_end = (DEPTH_WIDTH - 1 - radius).max(fast_start);
    let x8_end = fast_start + ((fast_end - fast_start) & !7);

    // Borders and non-multiple-of-8 tail.
    for local_y in 0..band_rows {
        let out_y = y0 + local_y;
        let oy_i = isize::try_from(out_y).unwrap_or(0);
        let from_y = if out_y > radius { -r_i } else { -oy_i + 1 };
        let to_y = if out_y + radius < 423 {
            r_i
        } else {
            423 - oy_i
        };
        let row_off = local_y * DEPTH_WIDTH;
        let row_out = &mut out_band[row_off..row_off + DEPTH_WIDTH];
        let sg0_row = &sg_band_h[0][row_off..row_off + DEPTH_WIDTH];
        let sg1_row = &sg_band_h[1][row_off..row_off + DEPTH_WIDTH];
        let sg2_row = &sg_band_h[2][row_off..row_off + DEPTH_WIDTH];
        let xz_off = (DEPTH_HEIGHT - 1 - out_y) * DEPTH_WIDTH;
        let x_row = &x_table[xz_off..xz_off + DEPTH_WIDTH];
        let z_row = &z_table[xz_off..xz_off + DEPTH_WIDTH];

        row_out[0] = 0.0_f32;
        row_out[DEPTH_WIDTH - 1] = 0.0_f32;

        for x in 1..fast_start {
            let x_i = isize::try_from(x).unwrap_or(1);
            let sg_val = sg0_row[x] + sg1_row[x] + if N_HYPS >= 3 { sg2_row[x] } else { 0.0_f32 };
            row_out[x] = filter_kde_scalar(
                out_y,
                x,
                from_y,
                to_y,
                -x_i + 1,
                r_i.min(510 - x_i),
                radius,
                phases,
                confs,
                gauss_kernel,
                inv_2sigma2,
                N_HYPS,
                sg_val,
                x_row[x],
                z_row[x],
                params,
                kde.kde_threshold,
            );
        }

        for xr in x8_end..(DEPTH_WIDTH - 1) {
            let x_i = isize::try_from(xr).unwrap_or(1);
            let from_x = if xr > radius { -r_i } else { -x_i + 1 };
            let to_x = if xr < 510 - radius { r_i } else { 510 - x_i };
            let sg_val =
                sg0_row[xr] + sg1_row[xr] + if N_HYPS >= 3 { sg2_row[xr] } else { 0.0_f32 };
            row_out[xr] = filter_kde_scalar(
                out_y,
                xr,
                from_y,
                to_y,
                from_x,
                to_x,
                radius,
                phases,
                confs,
                gauss_kernel,
                inv_2sigma2,
                N_HYPS,
                sg_val,
                x_row[xr],
                z_row[xr],
                params,
                kde.kde_threshold,
            );
        }
    }

    // Fast register-resident 8-wide SIMD interior with fused multi-hypothesis strip pass,
    // 8-pixel block phase-range pruning, degree-5 small-d minimax, and exact branch-and-bound.
    let mut tile_x = fast_start;
    while tile_x < x8_end {
        let tile_end = (tile_x + STRIP_WIDTH).min(x8_end);
        for local_y in 0..band_rows {
            let out_y = y0 + local_y;
            let oy_i = isize::try_from(out_y).unwrap_or(0);
            let from_y = if out_y > radius { -r_i } else { -oy_i + 1 };
            let to_y = if out_y + radius < 423 {
                r_i
            } else {
                423 - oy_i
            };
            let row_off = local_y * DEPTH_WIDTH;
            let row_out = &mut out_band[row_off..row_off + DEPTH_WIDTH];
            let sg0_row = &sg_band_h[0][row_off..row_off + DEPTH_WIDTH];
            let sg1_row = &sg_band_h[1][row_off..row_off + DEPTH_WIDTH];
            let sg2_row = &sg_band_h[2][row_off..row_off + DEPTH_WIDTH];
            let xz_off = (DEPTH_HEIGHT - 1 - out_y) * DEPTH_WIDTH;
            let x_row = &x_table[xz_off..xz_off + DEPTH_WIDTH];
            let z_row = &z_table[xz_off..xz_off + DEPTH_WIDTH];

            let mut x = tile_x;
            while x + 8 <= tile_end {
                filter_kde_x8::<N_HYPS, USE_FMA>(
                    out_y,
                    x,
                    from_y,
                    to_y,
                    radius,
                    phases,
                    confs,
                    row_has_conf,
                    block_mask,
                    block_min_p,
                    block_max_p,
                    gauss_kernel,
                    inv_2sigma2_log2,
                    d_cutoff,
                    cutoff_sq,
                    d_small,
                    poly_k,
                    [&sg0_row[x..x + 8], &sg1_row[x..x + 8], &sg2_row[x..x + 8]],
                    &x_row[x..x + 8],
                    &z_row[x..x + 8],
                    params,
                    kde.kde_threshold,
                    &mut row_out[x..x + 8],
                );
                x += 8;
            }
        }
        tile_x = tile_end;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn filter_kde_scalar(
    out_y: usize,
    x: usize,
    from_y: isize,
    to_y: isize,
    from_x: isize,
    to_x: isize,
    radius: usize,
    phases: [&[f32]; 3],
    confs: [&[f32]; 3],
    gauss_kernel: &[f32],
    inv_2sigma2: f32,
    n_hyps: usize,
    sum_gauss: f32,
    xmult: f32,
    zmult: f32,
    params: &DepthProcessorParams,
    kde_threshold: f32,
) -> f32 {
    if sum_gauss <= 0.5_f32 && 2.0_f32 * sum_gauss < kde_threshold {
        return 0.0_f32;
    }
    let center = out_y * DEPTH_WIDTH + x;
    let p_c = [
        phases[0][center],
        phases[1][center],
        if n_hyps >= 3 {
            phases[2][center]
        } else {
            0.0_f32
        },
    ];
    let mut sum = [0.0_f32; 3];

    let oy_i = isize::try_from(out_y).unwrap_or(0);
    let x_i = isize::try_from(x).unwrap_or(0);
    let r_i = isize::try_from(radius).unwrap_or(16);

    for dy in from_y..=to_y {
        let ny = usize::try_from(oy_i + dy).unwrap_or(0);
        let gy = gauss_kernel[usize::try_from(dy + r_i).unwrap_or(0)];
        let row_off = ny * DEPTH_WIDTH;
        for dx in from_x..=to_x {
            let nx = usize::try_from(x_i + dx).unwrap_or(0);
            let ind = row_off + nx;
            let gauss = gy * gauss_kernel[usize::try_from(dx + r_i).unwrap_or(0)];
            for h_nb in 0..n_hyps {
                let c_nb = confs[h_nb][ind];
                if c_nb > 0.0_f32 {
                    let p_nb = phases[h_nb][ind];
                    let gc = gauss * c_nb;
                    for h_c in 0..n_hyps {
                        let d = p_nb - p_c[h_c];
                        sum[h_c] += gc * (d * d * inv_2sigma2).exp();
                    }
                }
            }
        }
    }

    finalize_kde_pixel(
        p_c,
        sum,
        sum_gauss,
        n_hyps,
        xmult,
        zmult,
        params,
        kde_threshold,
    )
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn min_max_8(v: [f32; 8]) -> (f32, f32) {
    let mut mn = v[0];
    let mut mx = v[0];
    for &x in &v[1..] {
        if x < mn {
            mn = x;
        }
        if x > mx {
            mx = x;
        }
    }
    (mn, mx)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_kde_poly_x8<const USE_FMA: bool>(
    np: [f32; 8],
    cp: [f32; 8],
    gc: [f32; 8],
    poly_k: [f32; 5],
    sum: &mut [f32; 8],
) {
    let k1 = poly_k[0];
    let k2 = poly_k[1];
    let k3 = poly_k[2];
    let k4 = poly_k[3];
    let k5 = poly_k[4];
    for i in 0..8 {
        let d = np[i] - cp[i];
        let d2 = d * d;
        let d4 = d2 * d2;
        let p01 = fma_f32::<USE_FMA>(d2, k1, 1.0_f32);
        let p23 = fma_f32::<USE_FMA>(d2, k3, k2);
        let p45 = fma_f32::<USE_FMA>(d2, k5, k4);
        let k = fma_f32::<USE_FMA>(d4, fma_f32::<USE_FMA>(d4, p45, p23), p01);
        sum[i] = fma_f32::<USE_FMA>(gc[i], k, sum[i]);
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_kde_hyp_x8_uncond<const USE_FMA: bool>(
    np: [f32; 8],
    cp: [f32; 8],
    gc: [f32; 8],
    inv_2sigma2_log2: f32,
    sum: &mut [f32; 8],
) {
    let mut y = [0.0_f32; 8];
    for i in 0..8 {
        let d = np[i] - cp[i];
        y[i] = (d * d) * inv_2sigma2_log2;
    }
    let k = fast_exp2_neg_x8_clamped::<USE_FMA>(y);
    for i in 0..8 {
        sum[i] = fma_f32::<USE_FMA>(gc[i], k[i], sum[i]);
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_kde_hyp_x8_checked<const USE_FMA: bool>(
    np: [f32; 8],
    cp: [f32; 8],
    gc: [f32; 8],
    d2_cutoff: f32,
    inv_2sigma2_log2: f32,
    sum: &mut [f32; 8],
) {
    let mut sq = [0.0_f32; 8];
    let mut min_sq = f32::INFINITY;
    for i in 0..8 {
        let d = np[i] - cp[i];
        let s = d * d;
        sq[i] = s;
        if s < min_sq {
            min_sq = s;
        }
    }
    if min_sq >= d2_cutoff {
        return;
    }
    let mut y = [0.0_f32; 8];
    for i in 0..8 {
        y[i] = sq[i] * inv_2sigma2_log2;
    }
    let k = fast_exp2_neg_x8::<USE_FMA>(y);
    for i in 0..8 {
        sum[i] = fma_f32::<USE_FMA>(gc[i], k[i], sum[i]);
    }
}

/// Fused multi-hypothesis horizontal KDE strip accumulation over 8-wide lanes: loads `c_strip`
/// and `p_strip` and computes `gx * c` **once** per tap, evaluating all overlapping center
/// hypotheses (`ov0`, `ov1`, `ov2`) in the same pass.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::inline_always,
    clippy::similar_names
)]
fn accum_kde_strip_fused_x8<const N_HYPS: usize, const USE_FMA: bool>(
    gk: &[f32],
    gy: f32,
    c_strip: &[f32],
    p_strip: &[f32],
    cp: [[f32; 8]; 3],
    ov: [bool; 3],
    small: [bool; 3],
    uncond: [bool; 3],
    poly_k: [f32; 5],
    d2_cutoff: f32,
    inv_2sigma2_log2: f32,
    check_sparse_c: bool,
    sums: &mut [[f32; 8]; 3],
) {
    let mut acc = [[0.0_f32; 8]; 3];
    for ((&gx, c_sub), p_sub) in gk.iter().zip(c_strip.windows(8)).zip(p_strip.windows(8)) {
        let mut c8 = [0.0_f32; 8];
        c8.copy_from_slice(c_sub);
        if check_sparse_c {
            let mut csum = 0.0_f32;
            for &cv in &c8 {
                csum += cv;
            }
            if csum == 0.0_f32 {
                continue;
            }
        }
        let mut gc = [0.0_f32; 8];
        let mut np = [0.0_f32; 8];
        for i in 0..8 {
            gc[i] = gx * c8[i];
            np[i] = p_sub[i];
        }
        for h in 0..N_HYPS {
            if !ov[h] {
                continue;
            }
            if small[h] {
                eval_kde_poly_x8::<USE_FMA>(np, cp[h], gc, poly_k, &mut acc[h]);
            } else if uncond[h] {
                eval_kde_hyp_x8_uncond::<USE_FMA>(np, cp[h], gc, inv_2sigma2_log2, &mut acc[h]);
            } else {
                eval_kde_hyp_x8_checked::<USE_FMA>(
                    np,
                    cp[h],
                    gc,
                    d2_cutoff,
                    inv_2sigma2_log2,
                    &mut acc[h],
                );
            }
        }
    }
    for h in 0..N_HYPS {
        if ov[h] {
            for i in 0..8 {
                sums[h][i] = fma_f32::<USE_FMA>(gy, acc[h][i], sums[h][i]);
            }
        }
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::inline_always
)]
fn eval_nb_hyp_x8<const N_HYPS: usize, const USE_FMA: bool>(
    h_nb: usize,
    oy_i: isize,
    from_y: isize,
    to_y: isize,
    r_i: isize,
    strip_start: usize,
    strip_len: usize,
    b_lo: usize,
    b_hi: usize,
    gk: &[f32],
    gauss_kernel: &[f32],
    phases: [&[f32]; 3],
    confs: [&[f32]; 3],
    row_has_conf: &[u8],
    block_mask: &[u8],
    block_min_p: [&[f32]; 3],
    block_max_p: [&[f32]; 3],
    cp: [[f32; 8]; 3],
    cp_min: [f32; 3],
    cp_max: [f32; 3],
    d_cutoff: f32,
    d2_cutoff: f32,
    d_small: f32,
    poly_k: [f32; 5],
    inv_2sigma2_log2: f32,
    sums: &mut [[f32; 8]; 3],
) {
    let h_bit = 1_u8 << h_nb;
    let check_sparse_c = h_nb > 0;
    let p_nb_plane = phases[h_nb];
    let c_nb_plane = confs[h_nb];
    let bmin_plane = block_min_p[h_nb];
    let bmax_plane = block_max_p[h_nb];

    for dy in from_y..=to_y {
        let ny = usize::try_from(oy_i + dy).unwrap_or(0);
        if (row_has_conf[ny] & h_bit) == 0 {
            continue;
        }
        let b_row = ny * KDE_BLOCKS_PER_ROW;
        let mut strip_bmask = 0_u8;
        for b in b_lo..=b_hi {
            strip_bmask |= block_mask[b_row + b];
        }
        if (strip_bmask & h_bit) == 0 {
            continue;
        }

        let mut nb_min = f32::INFINITY;
        let mut nb_max = f32::NEG_INFINITY;
        for b in b_lo..=b_hi {
            let mn = bmin_plane[b_row + b];
            let mx = bmax_plane[b_row + b];
            if mn < nb_min {
                nb_min = mn;
            }
            if mx > nb_max {
                nb_max = mx;
            }
        }

        let mut ov = [false; 3];
        let mut small = [false; 3];
        let mut uncond = [false; 3];
        let mut any_ov = false;
        for h in 0..N_HYPS {
            let o = (cp_max[h] + d_cutoff > nb_min) && (cp_min[h] - d_cutoff < nb_max);
            ov[h] = o;
            any_ov |= o;
            if o {
                let span_a = nb_max - cp_min[h];
                let span_b = cp_max[h] - nb_min;
                small[h] = span_a < d_small && span_b < d_small;
                uncond[h] = span_a < d_cutoff && span_b < d_cutoff;
            }
        }
        if !any_ov {
            continue;
        }

        let gy = gauss_kernel[usize::try_from(dy + r_i).unwrap_or(0)];
        let base = ny * DEPTH_WIDTH + strip_start;
        let p_strip = &p_nb_plane[base..base + strip_len];
        let c_strip = &c_nb_plane[base..base + strip_len];

        accum_kde_strip_fused_x8::<N_HYPS, USE_FMA>(
            gk,
            gy,
            c_strip,
            p_strip,
            cp,
            ov,
            small,
            uncond,
            poly_k,
            d2_cutoff,
            inv_2sigma2_log2,
            check_sparse_c,
            sums,
        );
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::inline_always
)]
fn filter_kde_x8<const N_HYPS: usize, const USE_FMA: bool>(
    out_y: usize,
    x0: usize,
    from_y: isize,
    to_y: isize,
    radius: usize,
    phases: [&[f32]; 3],
    confs: [&[f32]; 3],
    row_has_conf: &[u8],
    block_mask: &[u8],
    block_min_p: [&[f32]; 3],
    block_max_p: [&[f32]; 3],
    gauss_kernel: &[f32],
    inv_2sigma2_log2: f32,
    d_cutoff: f32,
    d2_cutoff: f32,
    d_small: f32,
    poly_k: [f32; 5],
    sg_rows: [&[f32]; 3],
    x_row: &[f32],
    z_row: &[f32],
    params: &DepthProcessorParams,
    kde_threshold: f32,
    out_slice: &mut [f32],
) {
    let g0: [f32; 8] = sg_rows[0][..8].try_into().unwrap_or([0.0; 8]);
    let g1: [f32; 8] = sg_rows[1][..8].try_into().unwrap_or([0.0; 8]);
    let g2: [f32; 8] = if N_HYPS >= 3 {
        sg_rows[2][..8].try_into().unwrap_or([0.0; 8])
    } else {
        [0.0_f32; 8]
    };
    let mut sg = [0.0_f32; 8];
    let mut max_sg = 0.0_f32;
    for i in 0..8 {
        let s = g0[i] + g1[i] + g2[i];
        sg[i] = s;
        if s > max_sg {
            max_sg = s;
        }
    }
    if max_sg <= 0.5_f32 && 2.0_f32 * max_sg < kde_threshold {
        out_slice[..8].fill(0.0_f32);
        return;
    }

    let c_off = out_y * DEPTH_WIDTH + x0;
    let cp0: [f32; 8] = phases[0][c_off..c_off + 8].try_into().unwrap_or([0.0; 8]);
    let cp1: [f32; 8] = phases[1][c_off..c_off + 8].try_into().unwrap_or([0.0; 8]);
    let cp2: [f32; 8] = if N_HYPS >= 3 {
        phases[2][c_off..c_off + 8].try_into().unwrap_or([0.0; 8])
    } else {
        [0.0_f32; 8]
    };
    let cp = [cp0, cp1, cp2];

    let (cp0_min, cp0_max) = min_max_8(cp0);
    let (cp1_min, cp1_max) = min_max_8(cp1);
    let (cp2_min, cp2_max) = if N_HYPS >= 3 {
        min_max_8(cp2)
    } else {
        (0.0_f32, 0.0_f32)
    };
    let cp_min = [cp0_min, cp1_min, cp2_min];
    let cp_max = [cp0_max, cp1_max, cp2_max];

    let mut sums = [[0.0_f32; 8]; 3];

    let oy_i = isize::try_from(out_y).unwrap_or(0);
    let r_i = isize::try_from(radius).unwrap_or(16);
    let kw = 2 * radius + 1;
    let strip_start = x0 - radius;
    let strip_len = kw + 7;
    let b_lo = strip_start >> KDE_BLOCK_SHIFT;
    let b_hi = (strip_start + strip_len - 1) >> KDE_BLOCK_SHIFT;
    let gk = &gauss_kernel[..kw];

    // Pass 0: evaluate primary neighbor hypothesis `h_nb == 0`.
    eval_nb_hyp_x8::<N_HYPS, USE_FMA>(
        0,
        oy_i,
        from_y,
        to_y,
        r_i,
        strip_start,
        strip_len,
        b_lo,
        b_hi,
        gk,
        gauss_kernel,
        phases,
        confs,
        row_has_conf,
        block_mask,
        block_min_p,
        block_max_p,
        cp,
        cp_min,
        cp_max,
        d_cutoff,
        d2_cutoff,
        d_small,
        poly_k,
        inv_2sigma2_log2,
        &mut sums,
    );

    let thr_safe = kde_threshold.max(0.0_f32) * 1.001_f32;
    let mut skip_after_h0 = true;
    for i in 0..8 {
        let rem = g1[i] + g2[i];
        if rem == 0.0_f32 {
            continue;
        }
        let norm = if sg[i] > 0.5_f32 {
            1.0_f32 / sg[i]
        } else {
            2.0_f32
        };
        let s0 = sums[0][i];
        let beats_1 = s0 > (sums[1][i] + rem) * 1.001_f32;
        let beats_2 = N_HYPS < 3 || s0 > (sums[2][i] + rem) * 1.001_f32;
        let passes_thr = s0 * norm > thr_safe;
        if !(beats_1 && beats_2 && passes_thr) {
            skip_after_h0 = false;
            break;
        }
    }

    if !skip_after_h0 {
        eval_nb_hyp_x8::<N_HYPS, USE_FMA>(
            1,
            oy_i,
            from_y,
            to_y,
            r_i,
            strip_start,
            strip_len,
            b_lo,
            b_hi,
            gk,
            gauss_kernel,
            phases,
            confs,
            row_has_conf,
            block_mask,
            block_min_p,
            block_max_p,
            cp,
            cp_min,
            cp_max,
            d_cutoff,
            d2_cutoff,
            d_small,
            poly_k,
            inv_2sigma2_log2,
            &mut sums,
        );

        if N_HYPS >= 3 {
            let mut skip_h2 = true;
            for i in 0..8 {
                let rem2 = g2[i];
                if rem2 == 0.0_f32 {
                    continue;
                }
                let norm = if sg[i] > 0.5_f32 {
                    1.0_f32 / sg[i]
                } else {
                    2.0_f32
                };
                let (best, second) = if sums[0][i] >= sums[1][i] {
                    (sums[0][i], sums[1][i])
                } else {
                    (sums[1][i], sums[0][i])
                };
                if !(best > (second + rem2) * 1.001_f32
                    && best > (sums[2][i] + rem2) * 1.001_f32
                    && best * norm > thr_safe)
                {
                    skip_h2 = false;
                    break;
                }
            }
            if !skip_h2 {
                eval_nb_hyp_x8::<N_HYPS, USE_FMA>(
                    2,
                    oy_i,
                    from_y,
                    to_y,
                    r_i,
                    strip_start,
                    strip_len,
                    b_lo,
                    b_hi,
                    gk,
                    gauss_kernel,
                    phases,
                    confs,
                    row_has_conf,
                    block_mask,
                    block_min_p,
                    block_max_p,
                    cp,
                    cp_min,
                    cp_max,
                    d_cutoff,
                    d2_cutoff,
                    d_small,
                    poly_k,
                    inv_2sigma2_log2,
                    &mut sums,
                );
            }
        }
    }

    for i in 0..8 {
        out_slice[i] = finalize_kde_pixel(
            [cp0[i], cp1[i], cp2[i]],
            [sums[0][i], sums[1][i], sums[2][i]],
            sg[i],
            N_HYPS,
            x_row[i],
            z_row[i],
            params,
            kde_threshold,
        );
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::inline_always
)]
pub(super) fn finalize_kde_pixel(
    p_c: [f32; 3],
    sum: [f32; 3],
    sum_gauss: f32,
    n_hyps: usize,
    xmult: f32,
    zmult: f32,
    params: &DepthProcessorParams,
    kde_threshold: f32,
) -> f32 {
    let norm = if sum_gauss > 0.5_f32 {
        1.0_f32 / sum_gauss
    } else {
        2.0_f32
    };
    let k0 = sum[0] * norm;
    let k1 = sum[1] * norm;
    let k2 = if n_hyps >= 3 { sum[2] * norm } else { -1.0_f32 };

    let (phase_final, mut max_val) = if n_hyps >= 3 && k2 > k0 && k2 >= k1 {
        (p_c[2], k2)
    } else if k1 > k0 {
        (p_c[1], k1)
    } else {
        (p_c[0], k0)
    };

    let depth_linear = zmult * phase_final;
    let max_depth = phase_final * params.unambiguous_dist * 2.0_f32;
    let cond1 = 0.0_f32 < depth_linear && 0.0_f32 < max_depth;
    let x_scale = (xmult * 90.0_f32) / (max_depth * max_depth * 8192.0_f32);
    let depth_fit = (depth_linear / (-depth_linear * x_scale + 1.0_f32)).max(0.0_f32);
    let d = if cond1 { depth_fit } else { depth_linear };

    if d < params.min_depth || d > params.max_depth {
        max_val = 0.0_f32;
    }
    if max_val >= kde_threshold { d } else { 0.0_f32 }
}
