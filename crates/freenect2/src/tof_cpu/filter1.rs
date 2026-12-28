//! Filter 1: 3x3 joint bilateral phase filter over Stage 1 complex demodulated rows.

#![forbid(unsafe_code)]

use super::simd_math::simd_fast_exp_clamped;
use super::tables::PAD_WIDTH;
use crate::types::DEPTH_WIDTH;

/// C++ `libfreenect2` literal `1.442695f` used in stage-1 bilateral exponential scaling
/// (`expf(-1.442695f * joint_bilateral_exp * dist)`).
#[allow(clippy::approx_constant)]
pub(super) const CPP_BILATERAL_LOG2_E: f32 = 1.442_695_f32;

#[inline(always)]
#[allow(clippy::inline_always)]
pub(super) fn is_sym_gauss(g: &[f32; 9]) -> bool {
    g[0].to_bits() == g[8].to_bits()
        && g[1].to_bits() == g[7].to_bits()
        && g[2].to_bits() == g[6].to_bits()
        && g[3].to_bits() == g[5].to_bits()
}

/// Explicit `pulp::Simd` undirected edge weight + phase-distance computation for one direction.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::inline_always
)]
#[inline(always)]
fn compute_edge_dir_padded<S: pulp::Simd, const USE_FMA: bool, const PRE_SCALE_W: bool>(
    simd: S,
    cur_n2: &[f32; PAD_WIDTH],
    cur_na: &[f32; PAD_WIDTH],
    cur_nb: &[f32; PAD_WIDTH],
    nbr_n2: &[f32; PAD_WIDTH],
    nbr_na: &[f32; PAD_WIDTH],
    nbr_nb: &[f32; PAD_WIDTH],
    nbr_shift: usize,
    base_threshold: f32,
    exp_scale: f32,
    gw_scale: f32,
    out_w: &mut [f32; PAD_WIDTH],
    out_d: &mut [f32; PAD_WIDTH],
) {
    let v_thr = simd.splat_f32s(base_threshold);
    let v_one = simd.splat_f32s(1.0_f32);
    let v_half = simd.splat_f32s(0.5_f32);
    let v_zero = simd.splat_f32s(0.0_f32);
    let v_scale = simd.splat_f32s(exp_scale);
    let v_gw = simd.splat_f32s(gw_scale);

    let (cn2_v, _) = S::as_simd_f32s(&cur_n2[1..=DEPTH_WIDTH]);
    let (cna_v, _) = S::as_simd_f32s(&cur_na[1..=DEPTH_WIDTH]);
    let (cnb_v, _) = S::as_simd_f32s(&cur_nb[1..=DEPTH_WIDTH]);
    let (nn2_v, _) = S::as_simd_f32s(&nbr_n2[nbr_shift..nbr_shift + DEPTH_WIDTH]);
    let (nna_v, _) = S::as_simd_f32s(&nbr_na[nbr_shift..nbr_shift + DEPTH_WIDTH]);
    let (nnb_v, _) = S::as_simd_f32s(&nbr_nb[nbr_shift..nbr_shift + DEPTH_WIDTH]);
    let (ow_v, _) = S::as_mut_simd_f32s(&mut out_w[1..=DEPTH_WIDTH]);
    let (od_v, _) = S::as_mut_simd_f32s(&mut out_d[1..=DEPTH_WIDTH]);

    let n_chunks = DEPTH_WIDTH / S::F32_LANES;
    for i in 0..n_chunks {
        let cn2 = cn2_v[i];
        let cna = cna_v[i];
        let cnb = cnb_v[i];
        let nn2 = nn2_v[i];
        let nna = nna_v[i];
        let nnb = nnb_v[i];

        let act = simd.and_m32s(
            simd.greater_than_or_equal_f32s(cn2, v_thr),
            simd.greater_than_or_equal_f32s(nn2, v_thr),
        );
        let dot = simd.add_f32s(simd.mul_f32s(nna, cna), simd.mul_f32s(nnb, cnb));
        let d = simd.mul_f32s(simd.sub_f32s(v_one, dot), v_half);
        let arg = simd.select_f32s(act, simd.mul_f32s(v_scale, d), v_zero);
        let mut exps = simd_fast_exp_clamped::<S, USE_FMA>(simd, arg);
        if PRE_SCALE_W {
            exps = simd.mul_f32s(exps, v_gw);
        }
        od_v[i] = d;
        ow_v[i] = exps;
    }
}

/// Compute downward `(SW, S, SE)` exponential weights and phase distances between padded rows
/// `y` and `y + 1` in separate tight SIMD loops.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::inline_always
)]
#[inline(always)]
pub(super) fn compute_down_edges_padded<
    S: pulp::Simd,
    const USE_FMA: bool,
    const PRE_SCALE_W: bool,
>(
    simd: S,
    cur_n2: &[f32; PAD_WIDTH],
    cur_na: &[f32; PAD_WIDTH],
    cur_nb: &[f32; PAD_WIDTH],
    nxt_n2: &[f32; PAD_WIDTH],
    nxt_na: &[f32; PAD_WIDTH],
    nxt_nb: &[f32; PAD_WIDTH],
    base_threshold: f32,
    exp_scale: f32,
    g_down: [f32; 3],
    sw_w: &mut [f32; PAD_WIDTH],
    sw_d: &mut [f32; PAD_WIDTH],
    s_w: &mut [f32; PAD_WIDTH],
    s_d: &mut [f32; PAD_WIDTH],
    se_w: &mut [f32; PAD_WIDTH],
    se_d: &mut [f32; PAD_WIDTH],
) {
    let dsts_w = [sw_w, s_w, se_w];
    let dsts_d = [sw_d, s_d, se_d];
    for dir in 0..3 {
        compute_edge_dir_padded::<S, USE_FMA, PRE_SCALE_W>(
            simd,
            cur_n2,
            cur_na,
            cur_nb,
            nxt_n2,
            nxt_na,
            nxt_nb,
            dir,
            base_threshold,
            exp_scale,
            g_down[dir],
            dsts_w[dir],
            dsts_d[dir],
        );
    }
}

/// Compute all 4 forward undirected edge weights + distances `(E, SW, S, SE)` for padded row `y`.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::inline_always
)]
#[inline(always)]
pub(super) fn compute_forward_edges_padded<
    S: pulp::Simd,
    const USE_FMA: bool,
    const PRE_SCALE_W: bool,
>(
    simd: S,
    cur_n2: &[f32; PAD_WIDTH],
    cur_na: &[f32; PAD_WIDTH],
    cur_nb: &[f32; PAD_WIDTH],
    nxt_n2: &[f32; PAD_WIDTH],
    nxt_na: &[f32; PAD_WIDTH],
    nxt_nb: &[f32; PAD_WIDTH],
    base_threshold: f32,
    exp_scale: f32,
    g_east: f32,
    g_down: [f32; 3],
    e_w: &mut [f32; PAD_WIDTH],
    e_d: &mut [f32; PAD_WIDTH],
    sw_w: &mut [f32; PAD_WIDTH],
    sw_d: &mut [f32; PAD_WIDTH],
    s_w: &mut [f32; PAD_WIDTH],
    s_d: &mut [f32; PAD_WIDTH],
    se_w: &mut [f32; PAD_WIDTH],
    se_d: &mut [f32; PAD_WIDTH],
) {
    compute_edge_dir_padded::<S, USE_FMA, PRE_SCALE_W>(
        simd,
        cur_n2,
        cur_na,
        cur_nb,
        cur_n2,
        cur_na,
        cur_nb,
        2,
        base_threshold,
        exp_scale,
        g_east,
        e_w,
        e_d,
    );
    compute_down_edges_padded::<S, USE_FMA, PRE_SCALE_W>(
        simd,
        cur_n2,
        cur_na,
        cur_nb,
        nxt_n2,
        nxt_na,
        nxt_nb,
        base_threshold,
        exp_scale,
        g_down,
        sw_w,
        sw_d,
        s_w,
        s_d,
        se_w,
        se_d,
    );
}

/// Branchless register-resident `pulp::Simd` accumulation of one bilateral neighbor direction,
/// keeping all 5 accumulators (`w_acc, wa_acc, wb_acc, dist_acc, poison`) in vector registers
/// (zero stack spills on both AVX2 and AVX-512) and preserving exact C++ summation order.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::inline_always
)]
#[inline(always)]
fn accum_bilateral_dir_simd<S: pulp::Simd, const PRE_SCALE_W: bool>(
    simd: S,
    oa_v: S::f32s,
    ob_v: S::f32s,
    n2: S::f32s,
    ew_v: S::f32s,
    ed_v: S::f32s,
    gw: f32,
    thresh: S::f32s,
    v_zero: S::f32s,
    w_acc: &mut S::f32s,
    wa_acc: &mut S::f32s,
    wb_acc: &mut S::f32s,
    dist_acc: &mut S::f32s,
    poison: &mut S::m32s,
) {
    let act = simd.greater_than_or_equal_f32s(n2, thresh);
    *poison = simd.or_m32s(*poison, simd.and_m32s(act, simd.equal_f32s(n2, v_zero)));

    let w_raw = if PRE_SCALE_W {
        ew_v
    } else {
        simd.mul_f32s(simd.splat_f32s(gw), ew_v)
    };
    let w = simd.select_f32s(act, w_raw, v_zero);
    let d = simd.select_f32s(act, ed_v, v_zero);

    *wa_acc = simd.add_f32s(*wa_acc, simd.mul_f32s(w, oa_v));
    *wb_acc = simd.add_f32s(*wb_acc, simd.mul_f32s(w, ob_v));
    *w_acc = simd.add_f32s(*w_acc, w);
    *dist_acc = simd.add_f32s(*dist_acc, d);
}

#[allow(
    clippy::too_many_arguments,
    clippy::approx_constant,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::inline_always
)]
#[inline(always)]
pub(super) fn bilateral_freq_row_padded<S: pulp::Simd, const PRE_SCALE_W: bool>(
    simd: S,
    rows_a: [&[f32; PAD_WIDTH]; 3],
    rows_b: [&[f32; PAD_WIDTH]; 3],
    rows_n2: [&[f32; PAD_WIDTH]; 3],
    prev_sw_w: &[f32; PAD_WIDTH],
    prev_sw_d: &[f32; PAD_WIDTH],
    prev_s_w: &[f32; PAD_WIDTH],
    prev_s_d: &[f32; PAD_WIDTH],
    prev_se_w: &[f32; PAD_WIDTH],
    prev_se_d: &[f32; PAD_WIDTH],
    east_w: &[f32; PAD_WIDTH],
    east_d: &[f32; PAD_WIDTH],
    cur_sw_w: &[f32; PAD_WIDTH],
    cur_sw_d: &[f32; PAD_WIDTH],
    cur_s_w: &[f32; PAD_WIDTH],
    cur_s_d: &[f32; PAD_WIDTH],
    cur_se_w: &[f32; PAD_WIDTH],
    cur_se_d: &[f32; PAD_WIDTH],
    base_threshold: f32,
    jb_max_edge: f32,
    g: &[f32; 9],
    out_a: &mut [f32; DEPTH_WIDTH],
    out_b: &mut [f32; DEPTH_WIDTH],
    edge_ok: &mut [u8; DEPTH_WIDTH],
) {
    let lanes = S::F32_LANES;
    let n_chunks = DEPTH_WIDTH / lanes;
    let r0a = rows_a[0];
    let r0b = rows_b[0];
    let r0n = rows_n2[0];
    let r1a = rows_a[1];
    let r1b = rows_b[1];
    let r1n = rows_n2[1];
    let r2a = rows_a[2];
    let r2b = rows_b[2];
    let r2n = rows_n2[2];

    // Pre-slice all shifted SIMD views once outside the loop (zero per-chunk bounds checks).
    let (r0a_0, _) = S::as_simd_f32s(&r0a[0..DEPTH_WIDTH]);
    let (r0b_0, _) = S::as_simd_f32s(&r0b[0..DEPTH_WIDTH]);
    let (r0n_0, _) = S::as_simd_f32s(&r0n[0..DEPTH_WIDTH]);
    let (r0a_1, _) = S::as_simd_f32s(&r0a[1..=DEPTH_WIDTH]);
    let (r0b_1, _) = S::as_simd_f32s(&r0b[1..=DEPTH_WIDTH]);
    let (r0n_1, _) = S::as_simd_f32s(&r0n[1..=DEPTH_WIDTH]);
    let (r0a_2, _) = S::as_simd_f32s(&r0a[2..DEPTH_WIDTH + 2]);
    let (r0b_2, _) = S::as_simd_f32s(&r0b[2..DEPTH_WIDTH + 2]);
    let (r0n_2, _) = S::as_simd_f32s(&r0n[2..DEPTH_WIDTH + 2]);

    let (r1a_0, _) = S::as_simd_f32s(&r1a[0..DEPTH_WIDTH]);
    let (r1b_0, _) = S::as_simd_f32s(&r1b[0..DEPTH_WIDTH]);
    let (r1n_0, _) = S::as_simd_f32s(&r1n[0..DEPTH_WIDTH]);
    let (r1a_1, _) = S::as_simd_f32s(&r1a[1..=DEPTH_WIDTH]);
    let (r1b_1, _) = S::as_simd_f32s(&r1b[1..=DEPTH_WIDTH]);
    let (r1n_1, _) = S::as_simd_f32s(&r1n[1..=DEPTH_WIDTH]);
    let (r1a_2, _) = S::as_simd_f32s(&r1a[2..DEPTH_WIDTH + 2]);
    let (r1b_2, _) = S::as_simd_f32s(&r1b[2..DEPTH_WIDTH + 2]);
    let (r1n_2, _) = S::as_simd_f32s(&r1n[2..DEPTH_WIDTH + 2]);

    let (r2a_0, _) = S::as_simd_f32s(&r2a[0..DEPTH_WIDTH]);
    let (r2b_0, _) = S::as_simd_f32s(&r2b[0..DEPTH_WIDTH]);
    let (r2n_0, _) = S::as_simd_f32s(&r2n[0..DEPTH_WIDTH]);
    let (r2a_1, _) = S::as_simd_f32s(&r2a[1..=DEPTH_WIDTH]);
    let (r2b_1, _) = S::as_simd_f32s(&r2b[1..=DEPTH_WIDTH]);
    let (r2n_1, _) = S::as_simd_f32s(&r2n[1..=DEPTH_WIDTH]);
    let (r2a_2, _) = S::as_simd_f32s(&r2a[2..DEPTH_WIDTH + 2]);
    let (r2b_2, _) = S::as_simd_f32s(&r2b[2..DEPTH_WIDTH + 2]);
    let (r2n_2, _) = S::as_simd_f32s(&r2n[2..DEPTH_WIDTH + 2]);

    let (pse_w_0, _) = S::as_simd_f32s(&prev_se_w[0..DEPTH_WIDTH]);
    let (pse_d_0, _) = S::as_simd_f32s(&prev_se_d[0..DEPTH_WIDTH]);
    let (ps_w_1, _) = S::as_simd_f32s(&prev_s_w[1..=DEPTH_WIDTH]);
    let (ps_d_1, _) = S::as_simd_f32s(&prev_s_d[1..=DEPTH_WIDTH]);
    let (psw_w_2, _) = S::as_simd_f32s(&prev_sw_w[2..DEPTH_WIDTH + 2]);
    let (psw_d_2, _) = S::as_simd_f32s(&prev_sw_d[2..DEPTH_WIDTH + 2]);
    let (ew_0, _) = S::as_simd_f32s(&east_w[0..DEPTH_WIDTH]);
    let (ed_0, _) = S::as_simd_f32s(&east_d[0..DEPTH_WIDTH]);
    let (ew_1, _) = S::as_simd_f32s(&east_w[1..=DEPTH_WIDTH]);
    let (ed_1, _) = S::as_simd_f32s(&east_d[1..=DEPTH_WIDTH]);
    let (csw_w_1, _) = S::as_simd_f32s(&cur_sw_w[1..=DEPTH_WIDTH]);
    let (csw_d_1, _) = S::as_simd_f32s(&cur_sw_d[1..=DEPTH_WIDTH]);
    let (cs_w_1, _) = S::as_simd_f32s(&cur_s_w[1..=DEPTH_WIDTH]);
    let (cs_d_1, _) = S::as_simd_f32s(&cur_s_d[1..=DEPTH_WIDTH]);
    let (cse_w_1, _) = S::as_simd_f32s(&cur_se_w[1..=DEPTH_WIDTH]);
    let (cse_d_1, _) = S::as_simd_f32s(&cur_se_d[1..=DEPTH_WIDTH]);

    let (out_a_v, _) = S::as_mut_simd_f32s(out_a);
    let (out_b_v, _) = S::as_mut_simd_f32s(out_b);

    let v_zero = simd.splat_f32s(0.0_f32);
    let v_one = simd.splat_f32s(1.0_f32);
    let v_base_thr = simd.splat_f32s(base_threshold);
    let v_max_edge = simd.splat_f32s(jb_max_edge);
    let v_g4 = simd.splat_f32s(g[4]);

    for ci in 0..n_chunks {
        let cn2 = r1n_1[ci];
        let ca = r1a_1[ci];
        let cb = r1b_1[ci];

        let mut poison = simd.equal_f32s(cn2, v_zero);
        let thresh = simd.select_f32s(
            simd.greater_than_or_equal_f32s(cn2, v_base_thr),
            v_base_thr,
            v_zero,
        );
        let mut w_acc = v_zero;
        let mut wa_acc = v_zero;
        let mut wb_acc = v_zero;
        let mut dist_acc = v_zero;

        // NW (y-1, x-1), N (y-1, x), NE (y-1, x+1), W (y, x-1)
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r0a_0[ci],
            r0b_0[ci],
            r0n_0[ci],
            pse_w_0[ci],
            pse_d_0[ci],
            g[0],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r0a_1[ci],
            r0b_1[ci],
            r0n_1[ci],
            ps_w_1[ci],
            ps_d_1[ci],
            g[1],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r0a_2[ci],
            r0b_2[ci],
            r0n_2[ci],
            psw_w_2[ci],
            psw_d_2[ci],
            g[2],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r1a_0[ci],
            r1b_0[ci],
            r1n_0[ci],
            ew_0[ci],
            ed_0[ci],
            g[3],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );

        // Center (y, x) in exact C++ summation order between W and E.
        w_acc = simd.add_f32s(w_acc, v_g4);
        wa_acc = simd.add_f32s(wa_acc, simd.mul_f32s(v_g4, ca));
        wb_acc = simd.add_f32s(wb_acc, simd.mul_f32s(v_g4, cb));

        // E (y, x+1), SW (y+1, x-1), S (y+1, x), SE (y+1, x+1)
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r1a_2[ci],
            r1b_2[ci],
            r1n_2[ci],
            ew_1[ci],
            ed_1[ci],
            g[5],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r2a_0[ci],
            r2b_0[ci],
            r2n_0[ci],
            csw_w_1[ci],
            csw_d_1[ci],
            g[6],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r2a_1[ci],
            r2b_1[ci],
            r2n_1[ci],
            cs_w_1[ci],
            cs_d_1[ci],
            g[7],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );
        accum_bilateral_dir_simd::<S, PRE_SCALE_W>(
            simd,
            r2a_2[ci],
            r2b_2[ci],
            r2n_2[ci],
            cse_w_1[ci],
            cse_d_1[ci],
            g[8],
            thresh,
            v_zero,
            &mut w_acc,
            &mut wa_acc,
            &mut wb_acc,
            &mut dist_acc,
            &mut poison,
        );

        let clean = simd.not_m32s(poison);
        let valid_w = simd.and_m32s(clean, simd.greater_than_f32s(w_acc, v_zero));
        let denom = simd.select_f32s(valid_w, w_acc, v_one);
        out_a_v[ci] = simd.select_f32s(valid_w, simd.div_f32s(wa_acc, denom), v_zero);
        out_b_v[ci] = simd.select_f32s(valid_w, simd.div_f32s(wb_acc, denom), v_zero);

        let fail_edge = simd.or_m32s(
            poison,
            simd.greater_than_or_equal_f32s(dist_acc, v_max_edge),
        );
        // Only touch `edge_ok` when any lane fails the edge test (almost all interior chunks pass).
        if simd.first_true_m32s(fail_edge) < lanes {
            let x0 = ci * lanes;
            let mut fbuf = [0_u32; 16];
            let fail_u32 = simd.select_u32s(fail_edge, simd.splat_u32s(1), simd.splat_u32s(0));
            S::as_mut_simd_u32s(&mut fbuf[..lanes]).0[0] = fail_u32;
            let eo_dst = &mut edge_ok[x0..x0 + lanes];
            for i in 0..lanes {
                if fbuf[i] != 0 {
                    eo_dst[i] = 0;
                }
            }
        }
    }

    // Restore untouched border columns x = 0 and x = 511.
    out_a[0] = r1a[1];
    out_b[0] = r1b[1];
    out_a[DEPTH_WIDTH - 1] = r1a[DEPTH_WIDTH];
    out_b[DEPTH_WIDTH - 1] = r1b[DEPTH_WIDTH];
}
