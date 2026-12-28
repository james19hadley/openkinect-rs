//! Range-guarded Poisson-summation Fourier-separable KDE (`O(R * K)` fast path).

#![forbid(unsafe_code)]

use super::kernel::finalize_kde_pixel;
use super::tables::{
    FOURIER_MAX_R, FOURIER_STRIP_W, FourierPlan, FourierWorkerScratch, KDE_BLOCK_SHIFT,
    KDE_BLOCKS_PER_ROW, KdeParams, build_fourier_plan,
};
use crate::pool::fma_f32;
use crate::tof_cpu::DepthProcessorParams;
use crate::tof_cpu::simd_math::fast_sincos_f32;
use crate::types::{DEPTH_HEIGHT, DEPTH_WIDTH};

/// Evaluate one extended row `ny` of Fourier moments `(A_0, A_1, B_1, ..., A_K, B_K)` for
/// columns `[x_base - radius .. x_base + strip_w + radius]` and perform separable horizontal
/// symmetric Gaussian blur directly into `h_slot` (`n_planes * FOURIER_STRIP_W`).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::inline_always,
    clippy::similar_names
)]
fn fourier_splat_and_blur_h_row<const N_HYPS: usize, const USE_FMA: bool>(
    ny: usize,
    x_base: usize,
    radius: usize,
    phases: [&[f32]; 3],
    confs: [&[f32]; 3],
    row_has_conf: &[u8],
    gauss_kernel: &[f32],
    plan: &FourierPlan,
    row_ext: &mut [f32],
    h_slot: &mut [f32],
) {
    let k_max = plan.k_max;
    let n_planes = 1 + 2 * k_max;
    let ext_w = FOURIER_STRIP_W + 2 * radius;
    let h_slice = &mut h_slot[..n_planes * FOURIER_STRIP_W];

    // Rows with zero active confidences (or border row 0 when clamped) produce zero moments.
    if row_has_conf[ny] == 0 {
        h_slice.fill(0.0_f32);
        return;
    }

    // Clamp extended horizontal span against `[1..=510]` (border cols 0 and 511 already have c==0).
    let ext_start = x_base.saturating_sub(radius);
    let left_pad = radius.saturating_sub(x_base);
    let avail = (DEPTH_WIDTH - ext_start).min(ext_w - left_pad);

    let row_off = ny * DEPTH_WIDTH + ext_start;
    let p_mid = plan.p_mid;
    let w0 = plan.w0;

    // Zero pad regions if near left/right image border.
    if left_pad > 0 || left_pad + avail < ext_w {
        for plane in 0..n_planes {
            let p_row = &mut row_ext[plane * ext_w..(plane + 1) * ext_w];
            p_row[..left_pad].fill(0.0_f32);
            p_row[left_pad + avail..ext_w].fill(0.0_f32);
        }
    }

    // Splat `h = 0` (overwrite) and `h = 1..N_HYPS` (accumulate) using fixed 16-lane vector loops
    // so LLVM emits full 512-bit/256-bit SIMD with zero dynamic-length scalar fallback loops.
    let mut lx = 0_usize;
    while lx < avail {
        let len = (avail - lx).min(16);
        let gx = row_off + lx;
        let dst_x = left_pad + lx;

        let mut c0 = [0.0_f32; 16];
        let mut p0 = [0.0_f32; 16];
        c0[..len].copy_from_slice(&confs[0][gx..gx + len]);
        p0[..len].copy_from_slice(&phases[0][gx..gx + len]);

        let mut cs1 = [0.0_f32; 16];
        let mut sn1 = [0.0_f32; 16];
        for i in 0..16 {
            let th = (p0[i] - p_mid) * w0;
            let (cs, sn) = fast_sincos_f32::<USE_FMA>(th);
            cs1[i] = cs;
            sn1[i] = sn;
        }
        row_ext[dst_x..dst_x + len].copy_from_slice(&c0[..len]);
        let mut ck_a = c0;
        let mut sk_b = [0.0_f32; 16];
        for k in 0..k_max {
            for i in 0..16 {
                let na = fma_f32::<USE_FMA>(ck_a[i], cs1[i], -(sk_b[i] * sn1[i]));
                let nb = fma_f32::<USE_FMA>(sk_b[i], cs1[i], ck_a[i] * sn1[i]);
                ck_a[i] = na;
                sk_b[i] = nb;
            }
            let pa = (1 + 2 * k) * ext_w + dst_x;
            let pb = (2 + 2 * k) * ext_w + dst_x;
            row_ext[pa..pa + len].copy_from_slice(&ck_a[..len]);
            row_ext[pb..pb + len].copy_from_slice(&sk_b[..len]);
        }

        // Accumulate hypotheses `1..N_HYPS` (skipping completely zero chunks).
        for h in 1..N_HYPS {
            let mut ch = [0.0_f32; 16];
            ch[..len].copy_from_slice(&confs[h][gx..gx + len]);
            let mut any_h = false;
            for &cv in &ch {
                any_h |= cv > 0.0_f32;
            }
            if !any_h {
                continue;
            }
            let mut ph = [0.0_f32; 16];
            ph[..len].copy_from_slice(&phases[h][gx..gx + len]);
            let mut cs1_h = [0.0_f32; 16];
            let mut sn1_h = [0.0_f32; 16];
            for i in 0..16 {
                let th = (ph[i] - p_mid) * w0;
                let (cs, sn) = fast_sincos_f32::<USE_FMA>(th);
                cs1_h[i] = cs;
                sn1_h[i] = sn;
            }
            for i in 0..len {
                row_ext[dst_x + i] += ch[i];
            }
            let mut ha = ch;
            let mut hb = [0.0_f32; 16];
            for k in 0..k_max {
                for i in 0..16 {
                    let na = fma_f32::<USE_FMA>(ha[i], cs1_h[i], -(hb[i] * sn1_h[i]));
                    let nb = fma_f32::<USE_FMA>(hb[i], cs1_h[i], ha[i] * sn1_h[i]);
                    ha[i] = na;
                    hb[i] = nb;
                }
                let pa = (1 + 2 * k) * ext_w + dst_x;
                let pb = (2 + 2 * k) * ext_w + dst_x;
                if len == 16 {
                    for (d, &v) in row_ext[pa..pa + 16].iter_mut().zip(&ha) {
                        *d += v;
                    }
                    for (d, &v) in row_ext[pb..pb + 16].iter_mut().zip(&hb) {
                        *d += v;
                    }
                } else {
                    for i in 0..len {
                        row_ext[pa + i] += ha[i];
                        row_ext[pb + i] += hb[i];
                    }
                }
            }
        }
        lx += len;
    }

    // Separable symmetric horizontal Gaussian blur from `row_ext` -> `h_slot`.
    // Specialized unrolled `R == 5` fast path for default Kinect v2 KDE.
    if radius == 5 {
        let g0 = gauss_kernel[5];
        let g1 = gauss_kernel[4];
        let g2 = gauss_kernel[3];
        let g3 = gauss_kernel[2];
        let g4 = gauss_kernel[1];
        let g5 = gauss_kernel[0];
        for plane in 0..n_planes {
            let src = &row_ext[plane * ext_w..(plane + 1) * ext_w];
            let dst = &mut h_slice[plane * FOURIER_STRIP_W..(plane + 1) * FOURIER_STRIP_W];
            for (x, out) in dst.iter_mut().enumerate() {
                let c = x + 5;
                let mut acc = g0 * src[c];
                acc = fma_f32::<USE_FMA>(g1, src[c - 1] + src[c + 1], acc);
                acc = fma_f32::<USE_FMA>(g2, src[c - 2] + src[c + 2], acc);
                acc = fma_f32::<USE_FMA>(g3, src[c - 3] + src[c + 3], acc);
                acc = fma_f32::<USE_FMA>(g4, src[c - 4] + src[c + 4], acc);
                acc = fma_f32::<USE_FMA>(g5, src[c - 5] + src[c + 5], acc);
                *out = acc;
            }
        }
    } else {
        let g0 = gauss_kernel[radius];
        for plane in 0..n_planes {
            let src = &row_ext[plane * ext_w..(plane + 1) * ext_w];
            let dst = &mut h_slice[plane * FOURIER_STRIP_W..(plane + 1) * FOURIER_STRIP_W];
            for x in 0..FOURIER_STRIP_W {
                dst[x] = g0 * src[x + radius];
            }
            for d in 1..=radius {
                let gd = gauss_kernel[radius - d];
                let lo = radius - d;
                let hi = radius + d;
                for x in 0..FOURIER_STRIP_W {
                    dst[x] = fma_f32::<USE_FMA>(gd, src[lo + x] + src[hi + x], dst[x]);
                }
            }
        }
    }
}

/// Range-guarded Poisson-summation Fourier-separable KDE over one vertical row band `[y0..y1)`.
///
/// Processes `64`-pixel-wide vertical strips so the `(2R + 1)` horizontal-blur ring buffer
/// remains L2-resident (`~70..130 KiB/worker`), adapts `K` per strip to the strip's actual active
/// phase range `[p_min, p_max]`, and enforces the mandatory slice-side guard
/// `p_c < p_min - d_cut || p_c > p_max + d_cut => S = 0.0` so out-of-range hypotheses never wrap
/// modulo `T`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::inline_always
)]
pub(super) fn filter_kde_band_fourier<const N_HYPS: usize, const USE_FMA: bool>(
    y0: usize,
    y1: usize,
    phases: [&[f32]; 3],
    confs: [&[f32]; 3],
    row_has_conf: &[u8],
    block_mask: &[u8],
    block_min_p: [&[f32]; 3],
    block_max_p: [&[f32]; 3],
    scratch: &mut FourierWorkerScratch,
    gauss_kernel: &[f32],
    x_table: &[f32],
    z_table: &[f32],
    params: &DepthProcessorParams,
    kde: &KdeParams,
    out_band: &mut [f32],
) {
    let radius = kde.kde_neighborhood_size.clamp(1, FOURIER_MAX_R);
    let r_i = isize::try_from(radius).unwrap_or(5);
    let kw = 2 * radius + 1;
    let band_rows = y1 - y0;
    let ny_min = y0.saturating_sub(radius).max(1);
    let ny_max = (y1 - 1 + radius).min(DEPTH_HEIGHT - 1);

    let h_ring = &mut scratch.h_ring[..];
    let row_ext = &mut scratch.row_ext[..];
    let v_out = &mut scratch.v_out[..];

    for strip_idx in 0..(DEPTH_WIDTH / FOURIER_STRIP_W) {
        let x_base = strip_idx * FOURIER_STRIP_W;

        // Compute exact active `[p_min, p_max]` over all 8-pixel blocks touching this strip's
        // `(x_base - radius .. x_base + 64 + radius)` x `[ny_min..=ny_max]` neighborhood.
        let bx_lo = x_base.saturating_sub(radius) >> KDE_BLOCK_SHIFT;
        let bx_hi = (x_base + FOURIER_STRIP_W + radius - 1).min(DEPTH_WIDTH - 1) >> KDE_BLOCK_SHIFT;
        let mut p_min = f32::INFINITY;
        let mut p_max = f32::NEG_INFINITY;
        for (ny, &has_conf) in row_has_conf
            .iter()
            .enumerate()
            .take(ny_max + 1)
            .skip(ny_min)
        {
            if has_conf == 0 {
                continue;
            }
            let b_row = ny * KDE_BLOCKS_PER_ROW;
            for b in bx_lo..=bx_hi {
                let bm = block_mask[b_row + b];
                if bm == 0 {
                    continue;
                }
                for h in 0..N_HYPS {
                    if (bm & (1_u8 << h)) != 0 {
                        let mn = block_min_p[h][b_row + b];
                        let mx = block_max_p[h][b_row + b];
                        if mn < p_min {
                            p_min = mn;
                        }
                        if mx > p_max {
                            p_max = mx;
                        }
                    }
                }
            }
        }

        // Completely empty strip: zero all 64 output columns in this band.
        if !p_min.is_finite() || p_min > p_max {
            for local_y in 0..band_rows {
                let dst = local_y * DEPTH_WIDTH + x_base;
                out_band[dst..dst + FOURIER_STRIP_W].fill(0.0_f32);
            }
            continue;
        }

        let Some(plan) = build_fourier_plan(p_min, p_max, kde.kde_sigma_sqr) else {
            // Strip phase span exceeds `FOURIER_MAX_K` (should not happen when global check passed).
            continue;
        };
        let k_max = plan.k_max;
        let n_planes = 1 + 2 * k_max;
        let slot_stride = n_planes * FOURIER_STRIP_W;
        let p_lo_guard = plan.p_min - plan.d_cut;
        let p_hi_guard = plan.p_max + plan.d_cut;
        let p_mid = plan.p_mid;
        let w0 = plan.w0;
        let c0 = plan.c0;

        // Prime ring slots for rows `ny_min ..= (y0 + radius).min(DEPTH_HEIGHT - 1)`.
        let init_end = (y0 + radius).min(DEPTH_HEIGHT - 1);
        for ny in ny_min..=init_end {
            let slot = ny % kw;
            let h_slot = &mut h_ring[slot * slot_stride..(slot + 1) * slot_stride];
            fourier_splat_and_blur_h_row::<N_HYPS, USE_FMA>(
                ny,
                x_base,
                radius,
                phases,
                confs,
                row_has_conf,
                gauss_kernel,
                &plan,
                row_ext,
                h_slot,
            );
        }
        let mut primed_up_to = init_end;

        for local_y in 0..band_rows {
            let out_y = y0 + local_y;
            let oy_i = isize::try_from(out_y).unwrap_or(0);
            let from_y = if out_y > radius { -r_i } else { -oy_i + 1 };
            let to_y = if out_y + radius < 423 {
                r_i
            } else {
                423 - oy_i
            };
            let need_end = usize::try_from(oy_i + to_y).unwrap_or(DEPTH_HEIGHT - 1);
            while primed_up_to < need_end {
                primed_up_to += 1;
                let slot = primed_up_to % kw;
                let h_slot = &mut h_ring[slot * slot_stride..(slot + 1) * slot_stride];
                fourier_splat_and_blur_h_row::<N_HYPS, USE_FMA>(
                    primed_up_to,
                    x_base,
                    radius,
                    phases,
                    confs,
                    row_has_conf,
                    gauss_kernel,
                    &plan,
                    row_ext,
                    h_slot,
                );
            }

            // Separable vertical blur over `[from_y..=to_y]` into `v_out[plane * 64 + lx]`.
            let v_slice = &mut v_out[..slot_stride];
            if from_y == -r_i && to_y == r_i {
                let s_mid = out_y % kw;
                let g0 = gauss_kernel[radius];
                let mid_slot = &h_ring[s_mid * slot_stride..(s_mid + 1) * slot_stride];
                for i in 0..slot_stride {
                    v_slice[i] = g0 * mid_slot[i];
                }
                for d in 1..=radius {
                    let gd = gauss_kernel[radius - d];
                    let s_lo = (out_y - d) % kw;
                    let s_hi = (out_y + d) % kw;
                    let lo_slot = &h_ring[s_lo * slot_stride..(s_lo + 1) * slot_stride];
                    let hi_slot = &h_ring[s_hi * slot_stride..(s_hi + 1) * slot_stride];
                    for i in 0..slot_stride {
                        v_slice[i] = fma_f32::<USE_FMA>(gd, lo_slot[i] + hi_slot[i], v_slice[i]);
                    }
                }
            } else {
                v_slice.fill(0.0_f32);
                for dy in from_y..=to_y {
                    let ny = usize::try_from(oy_i + dy).unwrap_or(0);
                    let gy = gauss_kernel[usize::try_from(dy + r_i).unwrap_or(0)];
                    let s = ny % kw;
                    let src_slot = &h_ring[s * slot_stride..(s + 1) * slot_stride];
                    for i in 0..slot_stride {
                        v_slice[i] = fma_f32::<USE_FMA>(gy, src_slot[i], v_slice[i]);
                    }
                }
            }

            // Slice blurred Fourier moments at each center hypothesis `p_c` in 16-lane chunks.
            let c_row_off = out_y * DEPTH_WIDTH + x_base;
            let xz_off = (DEPTH_HEIGHT - 1 - out_y) * DEPTH_WIDTH + x_base;
            let dst_off = local_y * DEPTH_WIDTH + x_base;
            let row_out = &mut out_band[dst_off..dst_off + FOURIER_STRIP_W];
            let x_row = &x_table[xz_off..xz_off + FOURIER_STRIP_W];
            let z_row = &z_table[xz_off..xz_off + FOURIER_STRIP_W];

            for chunk in 0..(FOURIER_STRIP_W / 16) {
                let lx = chunk * 16;
                let mut sg = [0.0_f32; 16];
                sg.copy_from_slice(&v_slice[lx..lx + 16]);

                let mut max_sg = 0.0_f32;
                for &v in &sg {
                    if v > max_sg {
                        max_sg = v;
                    }
                }
                if max_sg <= 0.5_f32 && 2.0_f32 * max_sg < kde.kde_threshold {
                    row_out[lx..lx + 16].fill(0.0_f32);
                    continue;
                }

                let mut pc = [[0.0_f32; 16]; 3];
                let mut sums = [[0.0_f32; 16]; 3];
                for h in 0..N_HYPS {
                    pc[h].copy_from_slice(&phases[h][c_row_off + lx..c_row_off + lx + 16]);
                    let mut in_guard = [false; 16];
                    let mut any_in = false;
                    let mut cs1 = [0.0_f32; 16];
                    let mut sn1 = [0.0_f32; 16];
                    let mut acc = [0.0_f32; 16];
                    for i in 0..16 {
                        let pv = pc[h][i];
                        let ok = pv >= p_lo_guard && pv <= p_hi_guard;
                        in_guard[i] = ok;
                        any_in |= ok;
                    }
                    if !any_in {
                        continue;
                    }
                    for i in 0..16 {
                        let th = if in_guard[i] {
                            (pc[h][i] - p_mid) * w0
                        } else {
                            0.0_f32
                        };
                        let (cs, sn) = fast_sincos_f32::<USE_FMA>(th);
                        cs1[i] = cs;
                        sn1[i] = sn;
                        acc[i] = c0 * sg[i];
                    }
                    let mut ck_a = [1.0_f32; 16];
                    let mut sk_b = [0.0_f32; 16];
                    for k in 0..k_max {
                        let w_k = plan.ck[k];
                        let va = &v_slice[(1 + 2 * k) * FOURIER_STRIP_W + lx
                            ..(1 + 2 * k) * FOURIER_STRIP_W + lx + 16];
                        let vb = &v_slice[(2 + 2 * k) * FOURIER_STRIP_W + lx
                            ..(2 + 2 * k) * FOURIER_STRIP_W + lx + 16];
                        for i in 0..16 {
                            let na = fma_f32::<USE_FMA>(ck_a[i], cs1[i], -(sk_b[i] * sn1[i]));
                            let nb = fma_f32::<USE_FMA>(sk_b[i], cs1[i], ck_a[i] * sn1[i]);
                            ck_a[i] = na;
                            sk_b[i] = nb;
                            let dot = fma_f32::<USE_FMA>(va[i], na, vb[i] * nb);
                            acc[i] = fma_f32::<USE_FMA>(w_k, dot, acc[i]);
                        }
                    }
                    for i in 0..16 {
                        // Mandatory slice-side range guard: out-of-range `p_c` yields exact `0.0`.
                        sums[h][i] = if in_guard[i] && acc[i] > 0.0_f32 {
                            acc[i]
                        } else {
                            0.0_f32
                        };
                    }
                }

                for i in 0..16 {
                    row_out[lx + i] = finalize_kde_pixel(
                        [pc[0][i], pc[1][i], pc[2][i]],
                        [sums[0][i], sums[1][i], sums[2][i]],
                        sg[i],
                        N_HYPS,
                        x_row[lx + i],
                        z_row[lx + i],
                        params,
                        kde.kde_threshold,
                    );
                }
            }

            // Preserve exact border zeroing at image columns 0 and 511.
            if x_base == 0 {
                row_out[0] = 0.0_f32;
            }
            if x_base + FOURIER_STRIP_W == DEPTH_WIDTH {
                row_out[FOURIER_STRIP_W - 1] = 0.0_f32;
            }
        }
    }
}
