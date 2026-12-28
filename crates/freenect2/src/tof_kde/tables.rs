//! Precomputed hypothesis tables, KDE parameters, Gaussian kernels, and Poisson-summation
//! Fourier plans for [`KdeDepthPacketProcessor`].

#![forbid(unsafe_code)]

#[cfg(doc)]
use super::KdeDepthPacketProcessor;
use crate::types::{DEPTH_HEIGHT, DEPTH_WIDTH};

pub(super) const NUM_HYPOTHESES: usize = 30;
pub(super) const INV_TWO_PI_F32: f32 = 1.0_f32 / (2.0_f32 * std::f32::consts::PI);
pub(super) const LOG2_E_F32: f32 = std::f32::consts::LOG2_E;
pub(super) const KDE_BLOCK_SHIFT: usize = 3; // 8 pixels per pruning block
pub(super) const KDE_BLOCKS_PER_ROW: usize = DEPTH_WIDTH >> KDE_BLOCK_SHIFT; // 64
pub(super) const KDE_TOTAL_BLOCKS: usize = DEPTH_HEIGHT * KDE_BLOCKS_PER_ROW;
pub(super) const FOURIER_MAX_K: usize = 32;
pub(super) const FOURIER_MAX_PLANES: usize = 1 + 2 * FOURIER_MAX_K; // 65
pub(super) const FOURIER_STRIP_W: usize = 64;
pub(super) const FOURIER_MAX_R: usize = 16;
pub(super) const FOURIER_EXT_W: usize = FOURIER_STRIP_W + 2 * FOURIER_MAX_R; // 96
pub(super) const FOURIER_MAX_RING: usize = 2 * FOURIER_MAX_R + 1; // 33
/// Target Poisson-summation density accuracy (`<= 2e-6` Gaussian kernel error -> `<= 1e-5` mm).
pub(super) const FOURIER_TARGET_EPS: f64 = 2.0e-6;
pub(super) const HYP_W1: f32 = 1.0_f32;
pub(super) const HYP_W2: f32 = 10.0_f32;
pub(super) const HYP_W3: f32 = 1.0218_f32;

pub(super) const HYPOTHESES_KNM: [(f32, f32, f32); NUM_HYPOTHESES] = [
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 1.0),
    (0.0, 1.0, 2.0),
    (0.0, 2.0, 2.0),
    (0.0, 1.0, 3.0),
    (0.0, 2.0, 3.0),
    (0.0, 2.0, 4.0),
    (0.0, 3.0, 4.0),
    (0.0, 3.0, 5.0),
    (0.0, 4.0, 5.0),
    (0.0, 4.0, 6.0),
    (0.0, 3.0, 6.0),
    (0.0, 4.0, 7.0),
    (1.0, 4.0, 7.0),
    (0.0, 5.0, 7.0),
    (1.0, 5.0, 7.0),
    (1.0, 5.0, 8.0),
    (1.0, 6.0, 8.0),
    (1.0, 5.0, 9.0),
    (1.0, 6.0, 9.0),
    (1.0, 6.0, 10.0),
    (1.0, 7.0, 10.0),
    (1.0, 7.0, 11.0),
    (1.0, 8.0, 11.0),
    (1.0, 8.0, 12.0),
    (1.0, 7.0, 12.0),
    (1.0, 8.0, 13.0),
    (1.0, 9.0, 13.0),
    (1.0, 9.0, 14.0),
];

pub(super) struct HypTable {
    pub(super) c1: [f32; NUM_HYPOTHESES],
    pub(super) c2: [f32; NUM_HYPOTHESES],
    pub(super) c3: [f32; NUM_HYPOTHESES],
    pub(super) k_const: [f32; NUM_HYPOTHESES],
    pub(super) u_coeff: [f32; NUM_HYPOTHESES],
    pub(super) v_coeff: [f32; NUM_HYPOTHESES],
    pub(super) ph_off: [f32; NUM_HYPOTHESES],
}

const fn build_hyp_constants() -> HypTable {
    let mut c1 = [0.0_f32; NUM_HYPOTHESES];
    let mut c2 = [0.0_f32; NUM_HYPOTHESES];
    let mut c3 = [0.0_f32; NUM_HYPOTHESES];
    let mut k_const = [0.0_f32; NUM_HYPOTHESES];
    let mut u_coeff = [0.0_f32; NUM_HYPOTHESES];
    let mut v_coeff = [0.0_f32; NUM_HYPOTHESES];
    let mut ph_off = [0.0_f32; NUM_HYPOTHESES];
    let mut i = 0;
    while i < NUM_HYPOTHESES {
        let (k, n, m) = HYPOTHESES_KNM[i];
        let a1 = 3.0 * n - 15.0 * k;
        let a2 = 3.0 * n - 2.0 * m;
        let a3 = 15.0 * k - 2.0 * m;
        c1[i] = a1;
        c2[i] = a2;
        c3[i] = a3;
        k_const[i] = HYP_W1 * a1 * a1 + HYP_W2 * a2 * a2 + HYP_W3 * a3 * a3;
        u_coeff[i] = -2.0 * HYP_W1 * a1 + 2.0 * HYP_W3 * a3;
        v_coeff[i] = -2.0 * HYP_W2 * a2 - 2.0 * HYP_W3 * a3;
        ph_off[i] = (k + n + m) / 3.0;
        i += 1;
    }
    HypTable {
        c1,
        c2,
        c3,
        k_const,
        u_coeff,
        v_coeff,
        ph_off,
    }
}

pub(super) const HYP_CONSTANTS: HypTable = build_hyp_constants();

/// Tuning parameters for Kernel Density Estimation phase unwrapping
/// ([`KdeDepthPacketProcessor`]), supporting extended range beyond `4.5 m`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdeParams {
    /// Gaussian phase-space kernel variance `h = kde_sigma_sqr` (default `0.023928223`).
    pub kde_sigma_sqr: f32,
    /// Unwrapping residual likelihood scale `s_1^2` (default `2.0`).
    pub unwrapping_likelihood_scale: f32,
    /// Phase noise confidence scale `s_2^2` (default `3.0`).
    pub phase_confidence_scale: f32,
    /// Minimum normalized KDE density required to accept depth (default `0.5`).
    pub kde_threshold: f32,
    /// Spatial window radius `R` yielding a `(2R + 1) x (2R + 1)` kernel (default `5`).
    pub kde_neighborhood_size: usize,
    /// Number of phase-unwrapping hypotheses per pixel (`2` or `3`, default `2`).
    pub num_hypotheses: u8,
}

impl Default for KdeParams {
    fn default() -> Self {
        Self {
            kde_sigma_sqr: 0.023_928_223,
            unwrapping_likelihood_scale: 2.0,
            phase_confidence_scale: 3.0,
            kde_threshold: 0.5,
            kde_neighborhood_size: 5,
            num_hypotheses: 2,
        }
    }
}

/// Per-worker reusable L2-resident Fourier-separable KDE strip scratch (~190 KiB/worker,
/// pre-allocated once so `process()` performs zero heap allocations).
pub(super) struct FourierWorkerScratch {
    /// Horizontal-blurred ring buffer: `slot (0..2R+1)` × `plane (0..2K+1)` × `FOURIER_STRIP_W`.
    /// Sized for max `FOURIER_MAX_RING` × `FOURIER_MAX_PLANES`? For L2 efficiency we index
    /// tightly by active `n_planes` (`slot * n_planes * FOURIER_STRIP_W`), so worst-case
    /// `33 * 65 * 64` fits in `536 KiB` pre-allocated while default `R=5, K=12..19` uses only
    /// `11 * (25..39) * 64 * 4 = 70..110 KiB` contiguous at the front of the buffer (L2 hot!).
    pub(super) h_ring: Box<[f32]>,
    /// Temporary extended row of unblurred plane values (`n_planes * FOURIER_EXT_W`).
    pub(super) row_ext: Box<[f32]>,
    /// Vertical-blurred output row (`n_planes * FOURIER_STRIP_W`).
    pub(super) v_out: Box<[f32]>,
}

impl FourierWorkerScratch {
    pub(super) fn new() -> Self {
        Self {
            h_ring: vec![0.0_f32; FOURIER_MAX_RING * FOURIER_MAX_PLANES * FOURIER_STRIP_W]
                .into_boxed_slice(),
            row_ext: vec![0.0_f32; FOURIER_MAX_PLANES * FOURIER_EXT_W].into_boxed_slice(),
            v_out: vec![0.0_f32; FOURIER_MAX_PLANES * FOURIER_STRIP_W].into_boxed_slice(),
        }
    }
}

pub(super) fn build_gauss_kernel(radius: usize) -> Vec<f32> {
    let r = radius.clamp(1, 16);
    #[allow(clippy::cast_precision_loss)]
    let sigma = 0.5_f32 * (r as f32);
    let inv_two_sigma2 = -0.5_f32 / (sigma * sigma);
    let r_i32 = i32::try_from(r).unwrap_or(16);
    let mut k = Vec::with_capacity(2 * r + 1);
    for d in -r_i32..=r_i32 {
        #[allow(clippy::cast_precision_loss)]
        let df = d as f32;
        k.push((inv_two_sigma2 * df * df).exp());
    }
    k
}

/// Precomputed Poisson-summation Fourier expansion parameters for one strip/band.
pub(super) struct FourierPlan {
    pub(super) k_max: usize,
    pub(super) p_min: f32,
    pub(super) p_max: f32,
    pub(super) p_mid: f32,
    pub(super) d_cut: f32,
    pub(super) w0: f32,
    pub(super) c0: f32,
    pub(super) ck: [f32; FOURIER_MAX_K],
}

/// Build an exact-tolerance Poisson-summation Fourier plan for active neighbor phases in
/// `[p_min, p_max]`, returning `None` if `K > FOURIER_MAX_K` (requiring exact spatial fallback).
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(super) fn build_fourier_plan(p_min: f32, p_max: f32, sigma_sqr: f32) -> Option<FourierPlan> {
    let sigma = f64::from(sigma_sqr).sqrt();
    let d_cut = sigma * (2.0 * (2.0 / FOURIER_TARGET_EPS).ln()).sqrt();
    let span = f64::from((p_max - p_min).max(0.0_f32));
    // Exact anti-aliasing period: `T >= span + 2 * d_cut`, ensuring that any guarded center
    // phase `p_c in [p_min - d_cut, p_max + d_cut]` stays at distance `>= d_cut` from every
    // periodic wraparound image of every active neighbor `p_nb in [p_min, p_max]`.
    let period = span + 2.0 * d_cut;
    let w0 = (2.0 * std::f64::consts::PI) / period;
    let c0 = (2.0 * std::f64::consts::PI).sqrt() * sigma / period;

    let mut ck = [0.0_f32; FOURIER_MAX_K];
    let mut k_max = 0_usize;
    for (idx, slot) in ck.iter_mut().enumerate() {
        let k = (idx + 1) as f64;
        let coeff = 2.0 * c0 * (-0.5 * (k * w0 * sigma).powi(2)).exp();
        if coeff < FOURIER_TARGET_EPS * 0.25 {
            break;
        }
        *slot = coeff as f32;
        k_max = idx + 1;
    }
    if k_max == FOURIER_MAX_K {
        let next_k = (FOURIER_MAX_K + 1) as f64;
        let next_coeff = 2.0 * c0 * (-0.5 * (next_k * w0 * sigma).powi(2)).exp();
        if next_coeff >= FOURIER_TARGET_EPS * 0.25 {
            return None;
        }
    }

    Some(FourierPlan {
        k_max,
        p_min,
        p_max,
        p_mid: f32::midpoint(p_min, p_max),
        d_cut: d_cut as f32,
        w0: w0 as f32,
        c0: c0 as f32,
        ck,
    })
}
