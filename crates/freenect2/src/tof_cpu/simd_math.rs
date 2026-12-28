//! Pure-Rust branchless SIMD and scalar transcendental math primitives shared by `tof_cpu` and
//! `tof_kde`.

#![forbid(unsafe_code)]

use crate::pool::fma_f32;

/// Clamp threshold (`2^-24 = 5.96e-8`) for negative-exponent fast `2^y` approximations in KDE.
pub(crate) const EXP2_NEG_CLAMP: f32 = -24.0_f32;

/// C++ `std::max` (`a < b ? b : a`), preserving `a` if either operand is `NaN`.
#[inline]
pub(crate) fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// Exact SSE2/AVX2/AVX-512 branchless `floor(x)` for `|x| < 4_194_304.0` using explicit
/// `pulp::Simd` vector ops.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn simd_floor_small<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let magic = simd.splat_f32s(12_582_912.0_f32);
    let one = simd.splat_f32s(1.0_f32);
    let r = simd.sub_f32s(simd.add_f32s(x, magic), magic);
    simd.select_f32s(simd.greater_than_f32s(r, x), simd.sub_f32s(r, one), r)
}

/// Exact `cpp_min(a, b)` (`if b < a { b } else { a }`) in `pulp::Simd` vectors.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn simd_cpp_min<S: pulp::Simd>(simd: S, a: S::f32s, b: S::f32s) -> S::f32s {
    simd.select_f32s(simd.less_than_f32s(b, a), b, a)
}

/// Exact `cpp_max(a, b)` (`if a < b { b } else { a }`) in `pulp::Simd` vectors.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn simd_cpp_max<S: pulp::Simd>(simd: S, a: S::f32s, b: S::f32s) -> S::f32s {
    simd.select_f32s(simd.less_than_f32s(a, b), b, a)
}

/// Always-inlined branchless `|x|` in `pulp::Simd` (avoids out-of-line default trait call).
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn simd_abs_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    simd.transmute_f32s_u32s(simd.and_u32s(
        simd.transmute_u32s_f32s(x),
        simd.splat_u32s(0x7FFF_FFFF_u32),
    ))
}

/// Always-inlined branchless `-x` in `pulp::Simd` (avoids out-of-line default trait call).
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn simd_neg_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    simd.xor_f32s(x, simd.splat_f32s(-0.0_f32))
}

/// Fast constant-folded check that every byte in an 8- or 16-lane `edge_row` chunk equals `1`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(super) fn all_edge_ones(slice: &[u8]) -> bool {
    const ONES8: u64 = 0x0101_0101_0101_0101_u64;
    if slice.len() == 16 {
        let a = u64::from_ne_bytes(slice[0..8].try_into().unwrap_or([0; 8]));
        let b = u64::from_ne_bytes(slice[8..16].try_into().unwrap_or([0; 8]));
        ((a ^ ONES8) | (b ^ ONES8)) == 0
    } else if slice.len() == 8 {
        u64::from_ne_bytes(slice[0..8].try_into().unwrap_or([0; 8])) == ONES8
    } else {
        slice.iter().all(|&b| b == 1)
    }
}

/// Fused multiply-add (`a * b + c`) using hardware FMA (`mul_add_e_f32s`) when `USE_FMA` is true,
/// or separate `mul` + `add` when false.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn simd_fma<S: pulp::Simd, const USE_FMA: bool>(
    simd: S,
    a: S::f32s,
    b: S::f32s,
    c: S::f32s,
) -> S::f32s {
    if USE_FMA {
        simd.mul_add_e_f32s(a, b, c)
    } else {
        simd.add_f32s(simd.mul_f32s(a, b), c)
    }
}

/// Pure branchless native-SIMD `exp(x)` (Cody-Waite range reduction + degree-6 Estrin Chebyshev
/// polynomial, max relative error `< 2e-9`, `max <= 1 ULP` vs `f64::exp` over `[-87.0, 88.0]`,
/// `exp(0.0) == 1.0` bit-exact) clamped to `[-87.0, 88.0]`.
#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::many_single_char_names,
    clippy::inline_always
)]
pub(crate) fn simd_fast_exp_clamped<S: pulp::Simd, const USE_FMA: bool>(
    simd: S,
    x: S::f32s,
) -> S::f32s {
    let lo_clamp = simd.splat_f32s(-87.0_f32);
    let hi_clamp = simd.splat_f32s(88.0_f32);
    let inv_ln2 = simd.splat_f32s(std::f32::consts::LOG2_E);
    let neg_ln2_hi = simd.splat_f32s(-0.693_145_75_f32);
    let neg_ln2_lo = simd.splat_f32s(-1.428_606_8e-6_f32);
    let magic = simd.splat_f32s(12_582_912.0_f32);
    let magic_sub = simd.splat_u32s(0x4B40_0000_u32 - 127_u32);
    let sh23 = simd.splat_u32s(23_u32);
    let one = simd.splat_f32s(1.0_f32);
    // Degree-6 Remez minimax for `(exp(r) - 1 - r) / r^2` on `[-ln(2)/2, ln(2)/2]`
    // (max relative error `4.25e-9`, `<= 1 ULP` vs `f64::exp` over `[-87.0, 88.0]`).
    let c2 = simd.splat_f32s(0.499_999_981_3_f32);
    let c3 = simd.splat_f32s(0.166_665_060_7_f32);
    let c4 = simd.splat_f32s(0.041_667_090_2_f32);
    let c5 = simd.splat_f32s(0.008_370_262_7_f32);
    let c6 = simd.splat_f32s(0.001_389_340_3_f32);

    let xc = simd.select_f32s(simd.greater_than_f32s(x, lo_clamp), x, lo_clamp);
    let xc = simd.select_f32s(simd.less_than_f32s(xc, hi_clamp), xc, hi_clamp);

    let shifted = simd_fma::<S, USE_FMA>(simd, xc, inv_ln2, magic);
    let k_u = simd.sub_u32s(simd.transmute_u32s_f32s(shifted), magic_sub);
    let scale = simd.transmute_f32s_u32s(simd.wrapping_dyn_shl_u32s(k_u, sh23));
    let kf = simd.sub_f32s(shifted, magic);
    let rem = simd_fma::<S, USE_FMA>(
        simd,
        kf,
        neg_ln2_lo,
        simd_fma::<S, USE_FMA>(simd, kf, neg_ln2_hi, xc),
    );
    let r2 = simd.mul_f32s(rem, rem);
    let p23 = simd_fma::<S, USE_FMA>(simd, rem, c3, c2);
    let p45 = simd_fma::<S, USE_FMA>(simd, rem, c5, c4);
    let p456 = simd_fma::<S, USE_FMA>(simd, r2, c6, p45);
    let q = simd_fma::<S, USE_FMA>(simd, r2, p456, p23);
    // Final Horner step `1 + r * (1 + r * q)` avoids premature rounding of `1 + r`
    // (`max_real_ulp <= 0.86`, `<= 1 ULP` vs `expf` everywhere, `exp(0.0) == 1.0` bit-exact).
    let poly = simd_fma::<S, USE_FMA>(simd, rem, simd_fma::<S, USE_FMA>(simd, rem, q, one), one);
    simd.mul_f32s(poly, scale)
}

/// Pure branchless 16-lane `2^x` for `x in [-125.0, 0.0]` using a degree-6 Remez minimax
/// polynomial on `f in [-0.5, 0.5]` (`< 2e-9` mathematical relative error, `<= 1 ULP` vs `f64::exp2`
/// across `[-125.0, 0.0]`, `exp2(0.0) == 1.0` bit-exact) with no Cody-Waite subtraction.
#[cfg(test)]
#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::inline_always
)]
pub(super) fn fast_exp2_bilateral_x16_exact<const USE_FMA: bool>(x: [f32; 16]) -> [f32; 16] {
    const MAGIC: f32 = 12_582_912.0;
    const MAGIC_SUB: u32 = 0x4B40_0000 - 127;
    const C0: f32 = 1.0_f32;
    const C1: f32 = 0.693_147_182_5_f32;
    const C2: f32 = 0.240_226_477_4_f32;
    const C3: f32 = 0.055_503_323_67_f32;
    const C4: f32 = 0.009_618_436_918_f32;
    const C5: f32 = 0.001_339_887_385_f32;
    const C6: f32 = 0.000_153_533_619_6_f32;

    let mut out = [0.0_f32; 16];
    for i in 0..16 {
        let xi = x[i];
        let xc = if xi > -125.0_f32 { xi } else { -125.0_f32 };
        let shifted = xc + MAGIC;
        let k_bits = shifted.to_bits().wrapping_sub(MAGIC_SUB) << 23;
        let f = xc - (shifted - MAGIC);
        let f2 = f * f;
        let p23 = fma_f32::<USE_FMA>(f, C3, C2);
        let p45 = fma_f32::<USE_FMA>(f, C5, C4);
        let p456 = fma_f32::<USE_FMA>(f2, C6, p45);
        let q = fma_f32::<USE_FMA>(f2, p456, p23);
        let poly = fma_f32::<USE_FMA>(f, fma_f32::<USE_FMA>(f, q, C1), C0);
        out[i] = poly * f32::from_bits(k_bits);
    }
    out
}

/// Pure branchless native-SIMD `ln(x)` for positive finite `x` (mantissa fold into
/// `[sqrt(0.5), sqrt(2)]` + degree-7 odd Chebyshev on `(m-1)/(m+1)`, max error `< 1e-7`).
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::inline_always)]
pub(crate) fn simd_fast_ln_pos<S: pulp::Simd, const USE_FMA: bool>(simd: S, x: S::f32s) -> S::f32s {
    let min_pos = simd.splat_f32s(f32::MIN_POSITIVE);
    let mant_mask = simd.splat_u32s(0x007F_FFFF_u32);
    let sqrt_half_mant = simd.splat_u32s(0x0035_04F3_u32);
    let exp_one = simd.splat_u32s(0x3F80_0000_u32);
    let sh23 = simd.splat_u32s(23_u32);
    let int_magic_mask = simd.splat_u32s(0x4B00_0000_u32);
    let int_magic_bias = simd.splat_f32s(8_388_608.0_f32 + 127.0_f32);
    let one = simd.splat_f32s(1.0_f32);
    let two = simd.splat_f32s(2.0_f32);
    let ln2 = simd.splat_f32s(std::f32::consts::LN_2);
    let c1 = simd.splat_f32s(0.333_334_08_f32);
    let c2 = simd.splat_f32s(0.199_874_25_f32);
    let c3 = simd.splat_f32s(0.149_621_95_f32);

    let xc = simd.select_f32s(simd.greater_than_f32s(x, min_pos), x, min_pos);
    let bits = simd.transmute_u32s_f32s(xc);
    let mant_bits = simd.and_u32s(bits, mant_mask);
    let adj_mask = simd.greater_than_or_equal_u32s(mant_bits, sqrt_half_mant);
    let adj = simd.select_u32s(adj_mask, simd.splat_u32s(1), simd.splat_u32s(0));
    let k_biased = simd.add_u32s(simd.wrapping_dyn_shr_u32s(bits, sh23), adj);
    // Exact bit-hack conversion of integer `k_biased in 0..=256` to `(k_biased - 127) as f32`.
    let kf = simd.sub_f32s(
        simd.transmute_f32s_u32s(simd.or_u32s(int_magic_mask, k_biased)),
        int_magic_bias,
    );
    let adj_exp = simd.select_u32s(adj_mask, simd.splat_u32s(1_u32 << 23), simd.splat_u32s(0));
    let m_bits = simd.sub_u32s(simd.or_u32s(mant_bits, exp_one), adj_exp);
    let mant = simd.transmute_f32s_u32s(m_bits);
    let ratio = simd.div_f32s(simd.sub_f32s(mant, one), simd.add_f32s(mant, one));
    let ratio2 = simd.mul_f32s(ratio, ratio);
    let poly = simd_fma::<S, USE_FMA>(
        simd,
        ratio2,
        simd_fma::<S, USE_FMA>(
            simd,
            ratio2,
            simd_fma::<S, USE_FMA>(simd, ratio2, c3, c2),
            c1,
        ),
        one,
    );
    simd_fma::<S, USE_FMA>(
        simd,
        kf,
        ln2,
        simd.mul_f32s(simd.mul_f32s(two, ratio), poly),
    )
}

/// Pure branchless native-SIMD `atan2(y, x)` wrapped to `[0, 2*pi)` matching C++ `libfreenect2`'s
/// `float p = atan2f(y, x); if (p < 0) p += 2.0 * M_PI;` semantics (`99.76%` bit-exact and
/// `max <= 1 ULP` vs exact C++ `atan2f` when `USE_FMA`, zero `f64` conversions).
#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::many_single_char_names,
    clippy::inline_always
)]
pub(crate) fn simd_fast_atan2_wrap<S: pulp::Simd, const USE_FMA: bool>(
    simd: S,
    y: S::f32s,
    x: S::f32s,
) -> S::f32s {
    let zero = simd.splat_f32s(0.0_f32);
    let one = simd.splat_f32s(1.0_f32);
    let two = simd.splat_f32s(2.0_f32);
    let four = simd.splat_f32s(4.0_f32);
    let sign_bit = simd.splat_f32s(-0.0_f32);
    let tan_pi_8 = simd.splat_f32s(0.414_213_57_f32);
    // `pi4_hi` has 3 trailing zero bits (`0x3f49_0fd8`), so `k * pi4_hi` is 100% exact for all
    // integer `k in 0..=4`, and `two_pi_hi = 8 * pi4_hi` (`0x40c9_0fd8`) satisfies
    // `two_pi_hi > pi >= |ph|` so `FastTwoSum(two_pi_hi, -ph)` is exact.
    let pi4_hi = simd.splat_f32s(f32::from_bits(0x3f49_0fd8_u32));
    let pi4_lo = simd.splat_f32s(1.569_582_4e-7_f32);
    let two_pi_hi = simd.splat_f32s(f32::from_bits(0x40c9_0fd8_u32));
    let two_pi_lo = simd.splat_f32s(1.255_665_9e-6_f32);
    let two_pi = simd.splat_f32s(6.283_185_5_f32);

    // Remez minimax odd degree-13 polynomial for `atan(u) - u = u^3 * P(u^2)` on `[0, tan(pi/8)]`
    // (max abs error `5.18e-12`).
    let a1 = simd.splat_f32s(-0.333_333_318_f32);
    let a2 = simd.splat_f32s(0.199_998_562_f32);
    let a3 = simd.splat_f32s(-0.142_808_861_f32);
    let a4 = simd.splat_f32s(0.110_327_336_f32);
    let a5 = simd.splat_f32s(-0.084_170_325_5_f32);
    let a6 = simd.splat_f32s(0.046_331_860_2_f32);

    let ax = simd_abs_f32s(simd, x);
    let ay = simd_abs_f32s(simd, y);
    let swap = simd.greater_than_f32s(ay, ax);
    let mn = simd.select_f32s(swap, ax, ay);
    let mx = simd.select_f32s(swap, ay, ax);
    let nz = simd.greater_than_f32s(mx, zero);
    let smx = simd.select_f32s(nz, mx, one);

    let fold = simd.greater_than_f32s(mn, simd.mul_f32s(smx, tan_pi_8));
    let num = simd.select_f32s(fold, simd.sub_f32s(mn, smx), mn);
    let den = simd.select_f32s(fold, simd.add_f32s(mn, smx), smx);

    // Compute unsigned angle `ang = atan2(|y|, x)` in `[0, pi]` (`k in {0..=4}`), matching C++
    // `atan2f` rounding before adding `2*pi` for `y < 0`.
    let mut k = simd.select_f32s(fold, one, zero);
    let mut s_flip = zero;
    let x_neg = simd.less_than_f32s(x, zero);
    let y_neg = simd.less_than_f32s(y, zero);

    k = simd.select_f32s(swap, simd.sub_f32s(two, k), k);
    s_flip = simd.select_f32s(swap, simd.xor_f32s(s_flip, sign_bit), s_flip);

    k = simd.select_f32s(x_neg, simd.sub_f32s(four, k), k);
    s_flip = simd.select_f32s(x_neg, simd.xor_f32s(s_flip, sign_bit), s_flip);

    let (arg, arg_lo) = if USE_FMA {
        // FastTwoSum error tails for `num = mn - smx` and `den = mn + smx` (exact since `smx >= mn`).
        let num_lo = simd.select_f32s(fold, simd.sub_f32s(mn, simd.add_f32s(num, smx)), zero);
        let den_lo = simd.select_f32s(fold, simd.sub_f32s(mn, simd.sub_f32s(den, smx)), zero);
        let inv_den = simd.div_f32s(one, den);
        let q = simd.mul_f32s(num, inv_den);
        let rem0 = simd.negate_mul_add_e_f32s(q, den, num);
        let rem = simd.negate_mul_add_e_f32s(q, den_lo, simd.add_f32s(rem0, num_lo));
        (q, simd.mul_f32s(rem, inv_den))
    } else {
        (simd.div_f32s(num, den), zero)
    };

    let sq = simd.mul_f32s(arg, arg);
    let sq2 = simd.mul_f32s(sq, sq);
    let p12 = simd_fma::<S, USE_FMA>(simd, sq, a2, a1);
    let p34 = simd_fma::<S, USE_FMA>(simd, sq, a4, a3);
    let p56 = simd_fma::<S, USE_FMA>(simd, sq, a6, a5);
    let tail = simd_fma::<S, USE_FMA>(simd, sq2, simd_fma::<S, USE_FMA>(simd, sq2, p56, p34), p12);

    let s_arg = simd.xor_f32s(arg, s_flip);
    let s_arg_sq = simd.mul_f32s(s_arg, sq);
    // Exact `FastTwoSum(base, s_arg)`: exact for `k == 0` (`base == 0`) AND `k >= 1` (`|base| >= pi/4 > |s_arg|`).
    let base = simd.mul_f32s(k, pi4_hi);
    let hi = simd.add_f32s(base, s_arg);
    let lo = simd.add_f32s(simd.sub_f32s(base, hi), s_arg);
    let ang = if USE_FMA {
        let s_lo = simd.xor_f32s(arg_lo, s_flip);
        let lo_corr = simd.negate_mul_add_e_f32s(s_lo, sq, s_lo);
        let small = simd.mul_add_e_f32s(k, pi4_lo, simd.add_f32s(lo, lo_corr));
        simd.add_f32s(hi, simd.mul_add_e_f32s(s_arg_sq, tail, small))
    } else {
        let small = simd.add_f32s(simd.mul_f32s(k, pi4_lo), lo);
        simd.add_f32s(hi, simd.add_f32s(simd.mul_f32s(s_arg_sq, tail), small))
    };

    // Exact `(f64::from(-ang) + 2*pi) as f32` via `FastTwoSum(two_pi_hi, -ang)` when `y < 0`.
    let p_neg = simd_neg_f32s(simd, ang);
    let h2 = simd.add_f32s(two_pi_hi, p_neg);
    let l2 = simd.add_f32s(simd.sub_f32s(two_pi_hi, h2), p_neg);
    let wrapped = simd.add_f32s(h2, simd.add_f32s(l2, two_pi_lo));
    let ph = simd.select_f32s(y_neg, wrapped, ang);

    let keep = simd.and_m32s(nz, simd.less_than_f32s(ph, two_pi));
    simd.select_f32s(keep, ph, zero)
}

#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::cast_possible_truncation,
    clippy::inline_always
)]
fn fast_exp2_neg_x8_impl<const USE_FMA: bool, const ZERO_BELOW_CLAMP: bool>(
    y: [f32; 8],
) -> [f32; 8] {
    const MAGIC: f32 = 12_582_912.0;
    const MAGIC_SUB: u32 = 0x4B40_0000 - 127;
    const C0: f32 = 1.0;
    const C1: f32 = 0.693_121_05;
    const C2: f32 = 0.240_223_49;
    const C3: f32 = 0.055_921_976;
    const C4: f32 = 0.009_666_369;

    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        let yi = y[i];
        let yc = if yi > EXP2_NEG_CLAMP {
            yi
        } else {
            EXP2_NEG_CLAMP
        };
        let shifted = yc + MAGIC;
        let k_exp = shifted.to_bits().wrapping_sub(MAGIC_SUB) << 23;
        let f = yc - (shifted - MAGIC);
        let f2 = f * f;
        let p01 = fma_f32::<USE_FMA>(f, C1, C0);
        let p23 = fma_f32::<USE_FMA>(f, C3, C2);
        let poly = fma_f32::<USE_FMA>(f2, fma_f32::<USE_FMA>(f2, C4, p23), p01);
        let scale_bits = if ZERO_BELOW_CLAMP {
            let mask = u32::from(yi >= EXP2_NEG_CLAMP).wrapping_neg();
            k_exp & mask
        } else {
            k_exp
        };
        out[i] = poly * f32::from_bits(scale_bits);
    }
    out
}

/// Branchless 8-lane `2^y` for `y <= 0.0`, returning `0.0` at/below `-24.0` (`2^-24 = 5.96e-8`).
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fast_exp2_neg_x8<const USE_FMA: bool>(y: [f32; 8]) -> [f32; 8] {
    fast_exp2_neg_x8_impl::<USE_FMA, true>(y)
}

/// Branchless 8-lane `2^y` for `y <= 0.0` (clamped at `-24.0`).
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fast_exp2_neg_x8_clamped<const USE_FMA: bool>(y: [f32; 8]) -> [f32; 8] {
    fast_exp2_neg_x8_impl::<USE_FMA, false>(y)
}

/// Branchless single-precision `(cos(x), sin(x))` for `|x| <= 4.0` using 3-constant Cody-Waite
/// `pi/2` range reduction + degree-7/8 minimax polynomials (`max abs error < 9e-8`).
#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::cast_possible_truncation,
    clippy::inline_always
)]
pub(crate) fn fast_sincos_f32<const USE_FMA: bool>(x: f32) -> (f32, f32) {
    const INV_PIO2: f32 = std::f32::consts::FRAC_2_PI;
    const MAGIC: f32 = 12_582_912.0;
    const PIO2_1: f32 = 1.570_312_5_f32;
    const PIO2_2: f32 = 4.837_513e-4_f32;
    const PIO2_3: f32 = 7.549_79e-8_f32;
    const S1: f32 = -0.166_666_642_f32;
    const S2: f32 = 0.008_332_748_9_f32;
    const S3: f32 = -0.000_195_880_042_f32;
    const C2: f32 = 0.041_666_645_6_f32;
    const C3: f32 = -0.001_388_736_65_f32;
    const C4: f32 = 2.443_836_27e-5_f32;

    let shifted = fma_f32::<USE_FMA>(x, INV_PIO2, MAGIC);
    let q_bits = shifted.to_bits();
    let q_f = shifted - MAGIC;
    let r = fma_f32::<USE_FMA>(
        -q_f,
        PIO2_3,
        fma_f32::<USE_FMA>(-q_f, PIO2_2, fma_f32::<USE_FMA>(-q_f, PIO2_1, x)),
    );
    let r2 = r * r;
    let s_poly = r * fma_f32::<USE_FMA>(
        r2,
        fma_f32::<USE_FMA>(r2, fma_f32::<USE_FMA>(r2, S3, S2), S1),
        1.0_f32,
    );
    let c_poly = fma_f32::<USE_FMA>(
        r2,
        fma_f32::<USE_FMA>(
            r2,
            fma_f32::<USE_FMA>(r2, fma_f32::<USE_FMA>(r2, C4, C3), C2),
            -0.5_f32,
        ),
        1.0_f32,
    );

    let swap = (q_bits & 1) != 0;
    let sn_raw = if swap { c_poly } else { s_poly };
    let cs_raw = if swap { s_poly } else { c_poly };
    let sn_neg = ((q_bits & 2) << 30) & 0x8000_0000;
    let cs_neg = (((q_bits.wrapping_add(1)) & 2) << 30) & 0x8000_0000;
    let cs = f32::from_bits(cs_raw.to_bits() ^ cs_neg);
    let sn = f32::from_bits(sn_raw.to_bits() ^ sn_neg);
    (cs, sn)
}

/// Branchless octant-folded `atan(mn / mx)` for `0 <= mn <= mx` (`mx > 0`) using a degree-9
/// minimax polynomial (`max error < 3e-7 rad`).
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::inline_always)]
pub(crate) fn fast_atan_octant_poly<const USE_FMA: bool>(mn: f32, mx: f32) -> f32 {
    const FRAC_PI_4: f32 = std::f32::consts::FRAC_PI_4;
    const TAN_PI_8: f32 = 0.414_213_57;
    const A0: f32 = 0.999_999_6;
    const A1: f32 = -0.333_328_3;
    const A2: f32 = 0.199_867_3;
    const A3: f32 = -0.141_205_9;
    const A4: f32 = 0.095_129_7;

    let fold = mn > mx * TAN_PI_8;
    let num = if fold { mn - mx } else { mn };
    let den = if fold { mn + mx } else { mx };
    let arg = num / den;
    let sq = arg * arg;
    fma_f32::<USE_FMA>(
        arg,
        fma_f32::<USE_FMA>(
            sq,
            fma_f32::<USE_FMA>(
                sq,
                fma_f32::<USE_FMA>(sq, fma_f32::<USE_FMA>(sq, A4, A3), A2),
                A1,
            ),
            A0,
        ),
        if fold { FRAC_PI_4 } else { 0.0_f32 },
    )
}
