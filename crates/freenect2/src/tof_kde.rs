#![forbid(unsafe_code)]

use crate::calibration::P0Tables;
use crate::error::Freenect2Error;
use crate::tof_cpu::{
    CpuDepthPacketProcessor, DepthProcessorConfig, DepthProcessorParams, IrCameraTables,
    MAX_TOF_WORKERS, build_row_bands, worker_count,
};
use crate::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams};

const NUM_HYPOTHESES: usize = 30;
const INV_TWO_PI_F32: f32 = 1.0_f32 / (2.0_f32 * std::f32::consts::PI);
const LOG2_E_F32: f32 = std::f32::consts::LOG2_E;
const EXP2_NEG_CLAMP: f32 = -24.0_f32;
const KDE_BLOCK_SHIFT: usize = 4; // 16 pixels per pruning block
const KDE_BLOCKS_PER_ROW: usize = DEPTH_WIDTH >> KDE_BLOCK_SHIFT; // 32
const KDE_TOTAL_BLOCKS: usize = DEPTH_HEIGHT * KDE_BLOCKS_PER_ROW;
const HYP_W1: f32 = 1.0_f32;
const HYP_W2: f32 = 10.0_f32;
const HYP_W3: f32 = 1.0218_f32;

const HYPOTHESES_KNM: [(f32, f32, f32); NUM_HYPOTHESES] = [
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

struct HypTable {
    c1: [f32; NUM_HYPOTHESES],
    c2: [f32; NUM_HYPOTHESES],
    c3: [f32; NUM_HYPOTHESES],
    k_const: [f32; NUM_HYPOTHESES],
    u_coeff: [f32; NUM_HYPOTHESES],
    v_coeff: [f32; NUM_HYPOTHESES],
    ph_off: [f32; NUM_HYPOTHESES],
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

const HYP_CONSTANTS: HypTable = build_hyp_constants();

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

/// Pure-Rust SIMD multi-threaded Kernel Density Estimation (KDE) depth processor (`> 4.5 m`).
///
/// Ported from `OpenCLKdeDepthPacketProcessor` ("Efficient Phase Unwrapping using Kernel Density
/// Estimation", ECCV 2016) reusing [`CpuDepthPacketProcessor`] Stage 1 and joint bilateral Filter 1.
/// Performs zero per-frame heap allocations during [`Self::process`].
pub struct KdeDepthPacketProcessor {
    cpu_front: CpuDepthPacketProcessor,
    phases: [Box<[f32]>; 3],
    confs: [Box<[f32]>; 3],
    horiz_gauss_h: [Box<[f32]>; 3],
    sum_gauss_h: [Box<[f32]>; 3],
    row_has_conf: Box<[u8]>,
    block_mask: Box<[u8]>,
    block_min_p: [Box<[f32]>; 3],
    block_max_p: [Box<[f32]>; 3],
    gauss_kernel: Vec<f32>,
    kde_params: KdeParams,
}

impl KdeDepthPacketProcessor {
    /// Allocate an uninitialized KDE processor with default configuration and calibration unset.
    #[must_use]
    pub fn uninitialized() -> Self {
        let kde_params = KdeParams::default();
        Self {
            cpu_front: CpuDepthPacketProcessor::uninitialized(),
            phases: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            confs: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            horiz_gauss_h: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            sum_gauss_h: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            row_has_conf: vec![0_u8; DEPTH_HEIGHT].into_boxed_slice(),
            block_mask: vec![0_u8; KDE_TOTAL_BLOCKS].into_boxed_slice(),
            block_min_p: [
                vec![f32::INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
            ],
            block_max_p: [
                vec![f32::NEG_INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::NEG_INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::NEG_INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
            ],
            gauss_kernel: build_gauss_kernel(kde_params.kde_neighborhood_size),
            kde_params,
        }
    }

    /// Construct a ready-to-run KDE processor from IR intrinsics, vertically-flipped `P0Tables`,
    /// and configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if `ir_params` is invalid.
    pub fn new(
        ir_params: IrCameraParams,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Result<Self, Freenect2Error> {
        let mut proc = Self::uninitialized();
        proc.set_configuration(config);
        proc.load_ir_camera_params(ir_params)?;
        proc.load_p0_tables(p0_tables);
        Ok(proc)
    }

    /// Construct a ready-to-run KDE processor from precomputed [`IrCameraTables`] and
    /// vertically-flipped [`P0Tables`].
    #[must_use]
    pub fn from_tables(
        ir_tables: &IrCameraTables,
        p0_tables: &P0Tables,
        config: DepthProcessorConfig,
    ) -> Self {
        let kde_params = KdeParams::default();
        Self {
            cpu_front: CpuDepthPacketProcessor::from_tables(ir_tables, p0_tables, config),
            phases: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            confs: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            horiz_gauss_h: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            sum_gauss_h: [
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
                vec![0.0_f32; DEPTH_PIXELS].into_boxed_slice(),
            ],
            row_has_conf: vec![0_u8; DEPTH_HEIGHT].into_boxed_slice(),
            block_mask: vec![0_u8; KDE_TOTAL_BLOCKS].into_boxed_slice(),
            block_min_p: [
                vec![f32::INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
            ],
            block_max_p: [
                vec![f32::NEG_INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::NEG_INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
                vec![f32::NEG_INFINITY; KDE_TOTAL_BLOCKS].into_boxed_slice(),
            ],
            gauss_kernel: build_gauss_kernel(kde_params.kde_neighborhood_size),
            kde_params,
        }
    }

    /// Update depth clipping and filter flags.
    pub fn set_configuration(&mut self, config: DepthProcessorConfig) {
        self.cpu_front.set_configuration(config);
    }

    /// Current high-level depth processor configuration.
    #[must_use]
    pub const fn configuration(&self) -> DepthProcessorConfig {
        self.cpu_front.configuration()
    }

    /// Override low-level [`DepthProcessorParams`].
    pub fn set_parameters(&mut self, params: DepthProcessorParams) {
        self.cpu_front.set_parameters(params);
    }

    /// Current low-level `ToF` parameters.
    #[must_use]
    pub const fn parameters(&self) -> &DepthProcessorParams {
        self.cpu_front.parameters()
    }

    /// Update KDE-specific parameters, rebuilding the spatial kernel if neighborhood radius changed.
    pub fn set_kde_parameters(&mut self, params: KdeParams) {
        let def = KdeParams::default();
        let r = params.kde_neighborhood_size.clamp(1, 16);
        let sanitize_pos = |v: f32, fallback: f32| -> f32 {
            if v.is_finite() && v > 0.0 {
                v.max(1e-6)
            } else {
                fallback
            }
        };
        let normalized = KdeParams {
            kde_sigma_sqr: sanitize_pos(params.kde_sigma_sqr, def.kde_sigma_sqr),
            unwrapping_likelihood_scale: sanitize_pos(
                params.unwrapping_likelihood_scale,
                def.unwrapping_likelihood_scale,
            ),
            phase_confidence_scale: sanitize_pos(
                params.phase_confidence_scale,
                def.phase_confidence_scale,
            ),
            kde_threshold: if params.kde_threshold.is_finite() {
                params.kde_threshold
            } else {
                def.kde_threshold
            },
            kde_neighborhood_size: r,
            num_hypotheses: if params.num_hypotheses >= 3 { 3 } else { 2 },
        };
        if normalized.kde_neighborhood_size != self.kde_params.kde_neighborhood_size
            || self.gauss_kernel.len() != 2 * r + 1
        {
            self.gauss_kernel = build_gauss_kernel(r);
        }
        self.kde_params = normalized;
    }

    /// Current KDE parameters.
    #[must_use]
    pub const fn kde_parameters(&self) -> KdeParams {
        self.kde_params
    }

    /// Parse `P0TablesResponse` with vertical row flip.
    ///
    /// # Errors
    ///
    /// Returns protocol error on truncated response buffer.
    pub fn load_p0_tables_from_command_response(
        &mut self,
        buf: &[u8],
    ) -> Result<(), Freenect2Error> {
        self.cpu_front.load_p0_tables_from_command_response(buf)
    }

    /// Install vertically-flipped [`P0Tables`].
    pub fn load_p0_tables(&mut self, tables: &P0Tables) {
        self.cpu_front.load_p0_tables(tables);
    }

    /// Build `x_table`, `z_table`, and `lut11to16` from `IrCameraParams`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidIrCameraParams`] if parameters are invalid.
    pub fn load_ir_camera_params(
        &mut self,
        params: IrCameraParams,
    ) -> Result<usize, Freenect2Error> {
        self.cpu_front.load_ir_camera_params(params)
    }

    /// Copy precomputed `x_table` and `z_table` (`512 * 424` floats each).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] on length mismatch.
    pub fn load_xz_tables(
        &mut self,
        x_table: &[f32],
        z_table: &[f32],
    ) -> Result<(), Freenect2Error> {
        self.cpu_front.load_xz_tables(x_table, z_table)
    }

    /// Copy custom 11-bit-to-16-bit lookup table (`2048` entries).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if length is not `2048`.
    pub fn load_lookup_table(&mut self, lut: &[i16]) -> Result<(), Freenect2Error> {
        self.cpu_front.load_lookup_table(lut)
    }

    /// Decode one raw depth packet into `ir_out` (`512x424`) and KDE-unwrapped `depth_out` (`512x424`).
    ///
    /// Performs zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns missing-calibration, truncated-packet, or buffer-length errors.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn process(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        let params = *self.cpu_front.parameters();
        let kde = self.kde_params;
        let use_three = kde.num_hypotheses >= 3;
        let n_workers = worker_count();
        let bands = build_row_bands(n_workers);
        let radius = kde.kde_neighborhood_size.clamp(1, 16);
        let gauss_kernel = &self.gauss_kernel;

        // Partition flipped output buffers per band so Stage 1 + Filter 1 + KDE Stage 2 execute
        // in ONE single fused parallel scope with zero full-frame `stage1_planes`/`filtered_ab` I/O.
        let [p1, p2, p3] = &mut self.phases;
        let [c1, c2, c3] = &mut self.confs;
        let [hg1, hg2, hg3] = &mut self.horiz_gauss_h;
        let [bmin1, bmin2, bmin3] = &mut self.block_min_p;
        let [bmax1, bmax2, bmax3] = &mut self.block_max_p;
        let mut rem_p = [&mut p1[..], &mut p2[..], &mut p3[..]];
        let mut rem_c = [&mut c1[..], &mut c2[..], &mut c3[..]];
        let mut rem_hg = [&mut hg1[..], &mut hg2[..], &mut hg3[..]];
        let mut rem_bmin = [&mut bmin1[..], &mut bmin2[..], &mut bmin3[..]];
        let mut rem_bmax = [&mut bmax1[..], &mut bmax2[..], &mut bmax3[..]];
        let mut rem_rhc = &mut self.row_has_conf[..];
        let mut rem_bmask = &mut self.block_mask[..];

        let mut band_states: [Option<KdeStage2BandState<'_>>; MAX_TOF_WORKERS] =
            [const { None }; MAX_TOF_WORKERS];
        for (slot, &(y0, y1)) in band_states.iter_mut().zip(bands.iter().take(n_workers)) {
            let rows = y1 - y0;
            let count = rows * DEPTH_WIDTH;
            let bcount = rows * KDE_BLOCKS_PER_ROW;
            let mut bp = [&mut [][..], &mut [][..], &mut [][..]];
            let mut bc = [&mut [][..], &mut [][..], &mut [][..]];
            let mut bhg = [&mut [][..], &mut [][..], &mut [][..]];
            let mut bbmin = [&mut [][..], &mut [][..], &mut [][..]];
            let mut bbmax = [&mut [][..], &mut [][..], &mut [][..]];
            for h in 0..3 {
                let take_p = std::mem::take(&mut rem_p[h]);
                let (head_p, tail_p) = take_p.split_at_mut(take_p.len() - count);
                bp[h] = tail_p;
                rem_p[h] = head_p;

                let take_c = std::mem::take(&mut rem_c[h]);
                let (head_c, tail_c) = take_c.split_at_mut(take_c.len() - count);
                bc[h] = tail_c;
                rem_c[h] = head_c;

                let take_hg = std::mem::take(&mut rem_hg[h]);
                let (head_hg, tail_hg) = take_hg.split_at_mut(take_hg.len() - count);
                bhg[h] = tail_hg;
                rem_hg[h] = head_hg;

                let take_mn = std::mem::take(&mut rem_bmin[h]);
                let (head_mn, tail_mn) = take_mn.split_at_mut(take_mn.len() - bcount);
                bbmin[h] = tail_mn;
                rem_bmin[h] = head_mn;

                let take_mx = std::mem::take(&mut rem_bmax[h]);
                let (head_mx, tail_mx) = take_mx.split_at_mut(take_mx.len() - bcount);
                bbmax[h] = tail_mx;
                rem_bmax[h] = head_mx;
            }
            let (head_rhc, tail_rhc) = rem_rhc.split_at_mut(rem_rhc.len() - rows);
            rem_rhc = head_rhc;
            let (head_bm, tail_bm) = rem_bmask.split_at_mut(rem_bmask.len() - bcount);
            rem_bmask = head_bm;

            *slot = Some(KdeStage2BandState {
                band_rows: rows,
                out_p_rev: bp,
                out_c_rev: bc,
                out_hg_rev: bhg,
                out_rhc_rev: tail_rhc,
                out_bmask_rev: tail_bm,
                out_bmin_rev: bbmin,
                out_bmax_rev: bbmax,
            });
        }

        self.cpu_front.run_stage1_filter1_streaming(
            packet,
            ir_out,
            depth_out.len(),
            n_workers,
            &bands,
            &mut band_states,
            |state, local_y, _y, ab_planes| {
                kde_stage2_row(
                    local_y,
                    ab_planes,
                    &params,
                    &kde,
                    gauss_kernel,
                    radius,
                    use_three,
                    state,
                );
            },
        )?;

        let (x_table, z_table) = self.cpu_front.kde_xz_tables();
        run_kde_filter_parallel(
            &self.phases,
            &self.confs,
            &self.horiz_gauss_h,
            &mut self.sum_gauss_h,
            &self.row_has_conf,
            &self.block_mask,
            &self.block_min_p,
            &self.block_max_p,
            &self.gauss_kernel,
            x_table,
            z_table,
            &params,
            &kde,
            use_three,
            n_workers,
            &bands,
            depth_out,
        );
        Ok(())
    }
}

fn build_gauss_kernel(radius: usize) -> Vec<f32> {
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

/// Branchless 4-lane `2^y` for `y <= 0.0`, returning `0.0` at/below `-24.0` (`2^-24 = 5.96e-8`).
///
/// Uses a degree-4 Chebyshev polynomial for `2^f` on `f in [-0.5, 0.5]` (max relative error `< 4e-6`)
/// and a bitwise exponent zero-mask so LLVM emits 100% packed SIMD with zero scalar branches.
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::cast_possible_truncation)]
fn fast_exp2_neg_x4(y: [f32; 4]) -> [f32; 4] {
    const MAGIC: f32 = 12_582_912.0;
    const MAGIC_SUB: u32 = 0x4B40_0000 - 127;
    const C0: f32 = 1.0;
    const C1: f32 = 0.693_121_05;
    const C2: f32 = 0.240_223_49;
    const C3: f32 = 0.055_921_976;
    const C4: f32 = 0.009_666_369;

    let mut out = [0.0_f32; 4];
    for i in 0..4 {
        let yi = y[i];
        let yc = if yi > EXP2_NEG_CLAMP {
            yi
        } else {
            EXP2_NEG_CLAMP
        };
        let shifted = yc + MAGIC;
        let k_exp = shifted.to_bits().wrapping_sub(MAGIC_SUB) << 23;
        let mask = u32::from(yi >= EXP2_NEG_CLAMP).wrapping_neg();
        let f = yc - (shifted - MAGIC);
        let poly = C0 + f * (C1 + f * (C2 + f * (C3 + f * C4)));
        out[i] = poly * f32::from_bits(k_exp & mask);
    }
    out
}

/// Branchless 4-lane `2^y` for `y <= 0.0` (clamped at `-24.0`, returning `2^-24` at clamp — used
/// inside `all_close` KDE blocks where every active pixel satisfies `y > -24.0` and inactive pixels
/// have `gc == 0.0`). Uses Estrin's evaluation scheme to halve polynomial latency.
#[inline(always)]
#[allow(
    clippy::excessive_precision,
    clippy::cast_possible_truncation,
    clippy::inline_always
)]
fn fast_exp2_neg_x4_clamped(y: [f32; 4]) -> [f32; 4] {
    const MAGIC: f32 = 12_582_912.0;
    const MAGIC_SUB: u32 = 0x4B40_0000 - 127;
    const C0: f32 = 1.0;
    const C1: f32 = 0.693_121_05;
    const C2: f32 = 0.240_223_49;
    const C3: f32 = 0.055_921_976;
    const C4: f32 = 0.009_666_369;

    let mut out = [0.0_f32; 4];
    for i in 0..4 {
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
        let p01 = C0 + f * C1;
        let p23 = C2 + f * C3;
        let poly = p01 + f2 * (p23 + f2 * C4);
        out[i] = poly * f32::from_bits(k_exp);
    }
    out
}

/// Branchless 4-lane `atan2(y, x)` wrapped to `[0, 2*pi)` in `f32` (`max error < 3e-7 rad`).
#[cfg(test)]
#[inline]
#[allow(clippy::excessive_precision, clippy::needless_bitwise_bool)]
fn fast_atan2_wrap_x4(y: [f32; 4], x: [f32; 4]) -> [f32; 4] {
    const PI: f32 = std::f32::consts::PI;
    const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
    const FRAC_PI_2: f32 = std::f32::consts::FRAC_PI_2;
    const FRAC_PI_4: f32 = std::f32::consts::FRAC_PI_4;
    const TAN_PI_8: f32 = 0.414_213_57;
    const A0: f32 = 0.999_999_6;
    const A1: f32 = -0.333_328_3;
    const A2: f32 = 0.199_867_3;
    const A3: f32 = -0.141_205_9;
    const A4: f32 = 0.095_129_7;

    let mut out = [0.0_f32; 4];
    for i in 0..4 {
        let fx = x[i];
        let fy = y[i];
        let abs_x = fx.abs();
        let abs_y = fy.abs();
        let mn = if abs_x < abs_y { abs_x } else { abs_y };
        let mx = if abs_x > abs_y { abs_x } else { abs_y };
        let safe_mx = if mx > 0.0 { mx } else { 1.0 };
        let ratio = mn / safe_mx;
        let fold = ratio > TAN_PI_8;
        let folded = (ratio - 1.0) / (ratio + 1.0);
        let arg = if fold { folded } else { ratio };
        let sq = arg * arg;
        let poly = arg * (A0 + sq * (A1 + sq * (A2 + sq * (A3 + sq * A4))))
            + if fold { FRAC_PI_4 } else { 0.0 };
        let mut ang = if abs_y > abs_x {
            FRAC_PI_2 - poly
        } else {
            poly
        };
        if fx < 0.0 {
            ang = PI - ang;
        }
        let phase = if fy < 0.0 { TWO_PI - ang } else { ang };
        let zero_or_wrap = (mx == 0.0) | (phase >= TWO_PI);
        out[i] = if zero_or_wrap { 0.0_f32 } else { phase };
    }
    out
}

/// Branchless 4-lane `atan(u)` for `u >= 0` (`max error < 5e-7 rad`).
#[cfg(test)]
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::inline_always)]
fn fast_atan_pos_x4(u: [f32; 4]) -> [f32; 4] {
    const FRAC_PI_2: f32 = std::f32::consts::FRAC_PI_2;
    const FRAC_PI_4: f32 = std::f32::consts::FRAC_PI_4;
    const TAN_PI_8: f32 = 0.414_213_57;
    const A0: f32 = 0.999_999_6;
    const A1: f32 = -0.333_328_3;
    const A2: f32 = 0.199_867_3;
    const A3: f32 = -0.141_205_9;
    const A4: f32 = 0.095_129_7;

    let mut out = [0.0_f32; 4];
    for i in 0..4 {
        let ui = u[i];
        let inv = ui > 1.0_f32;
        let safe_ui = if inv { ui } else { 1.0_f32 };
        let inv_u = 1.0_f32 / safe_ui;
        let r = if inv { inv_u } else { ui };
        let fold = r > TAN_PI_8;
        let folded = (r - 1.0) / (r + 1.0);
        let arg = if fold { folded } else { r };
        let sq = arg * arg;
        let poly = arg * (A0 + sq * (A1 + sq * (A2 + sq * (A3 + sq * A4))))
            + if fold { FRAC_PI_4 } else { 0.0 };
        out[i] = if inv { FRAC_PI_2 - poly } else { poly };
    }
    out
}

/// Branchless 512-pixel `atan2(b, a)` wrapped to `[0, 2*pi)` scaled by `t_scale` plus amplitude
/// `sqrt(a^2 + b^2) * ab_mult`. Flat 512-element loop lets LLVM's loop vectorizer emit 100% packed
/// 4-wide SSE2 (`divps`, `sqrtps`, `cmpps`, `andps`) with zero scalar `ss` ops.
#[inline(never)]
#[allow(clippy::excessive_precision, clippy::needless_bitwise_bool)]
fn kde_atan2_amp_row_512(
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
    const FRAC_PI_4: f32 = std::f32::consts::FRAC_PI_4;
    const TAN_PI_8: f32 = 0.414_213_57;
    const A0: f32 = 0.999_999_6;
    const A1: f32 = -0.333_328_3;
    const A2: f32 = 0.199_867_3;
    const A3: f32 = -0.141_205_9;
    const A4: f32 = 0.095_129_7;

    for i in 0..DEPTH_WIDTH {
        let fx = a[i];
        let fy = b[i];
        out_amp[i] = (fx * fx + fy * fy).sqrt() * ab_mult;

        let abs_x = fx.abs();
        let abs_y = fy.abs();
        let mn = if abs_x < abs_y { abs_x } else { abs_y };
        let mx = if abs_x > abs_y { abs_x } else { abs_y };
        let safe_mx = if mx > 0.0_f32 { mx } else { 1.0_f32 };
        let ratio = mn / safe_mx;
        let fold = ratio > TAN_PI_8;
        let folded = (ratio - 1.0_f32) / (ratio + 1.0_f32);
        let arg = if fold { folded } else { ratio };
        let sq = arg * arg;
        let poly = arg * (A0 + sq * (A1 + sq * (A2 + sq * (A3 + sq * A4))))
            + if fold { FRAC_PI_4 } else { 0.0_f32 };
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
        out_t[i] = (ph * INV_TWO_PI_F32) * freq_mult;
    }
}

/// Branchless 512-pixel phase-unwrapping variance accumulator across one frequency channel.
#[inline(never)]
#[allow(clippy::excessive_precision)]
fn kde_phase_var_accum_row_512(
    ir: &[f32; DEPTH_WIDTH],
    ch: usize,
    var_sum: &mut [f32; DEPTH_WIDTH],
) {
    const HALF_PI: f32 = std::f32::consts::FRAC_PI_2;
    const FRAC_PI_4: f32 = std::f32::consts::FRAC_PI_4;
    const TAN_PI_8: f32 = 0.414_213_57;
    const A0: f32 = 0.999_999_6;
    const A1: f32 = -0.333_328_3;
    const A2: f32 = 0.199_867_3;
    const A3: f32 = -0.141_205_9;
    const A4: f32 = 0.095_129_7;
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
        let qi = g0 * a + g1 * a * a + g2;
        let q2i = qi * qi;
        let gt1 = q2i > 1.0_f32;
        let denom = if gt1 { q2i - 1.0_f32 } else { 1.0_f32 };
        let raw = (1.0_f32 / denom).sqrt();
        let ui = if gt1 { raw } else { 0.0_f32 };

        let inv = ui > 1.0_f32;
        let safe_ui = if inv { ui } else { 1.0_f32 };
        let r = if inv { 1.0_f32 / safe_ui } else { ui };
        let fold = r > TAN_PI_8;
        let folded = (r - 1.0_f32) / (r + 1.0_f32);
        let arg = if fold { folded } else { r };
        let sq = arg * arg;
        let poly = arg * (A0 + sq * (A1 + sq * (A2 + sq * (A3 + sq * A4))))
            + if fold { FRAC_PI_4 } else { 0.0_f32 };
        let atan_val = if inv { HALF_PI - poly } else { poly };

        let safe_a = if root < a { a } else { 1.0_f32 };
        let fallback = if root < a {
            root_half_pi / safe_a
        } else {
            HALF_PI
        };
        let sigma = if gt1 { atan_val } else { fallback };
        let clamped = if sigma > 0.001_f32 { sigma } else { 0.001_f32 };
        var_sum[i] += clamped * clamped;
    }
}

struct KdeStage2BandState<'a> {
    band_rows: usize,
    out_p_rev: [&'a mut [f32]; 3],
    out_c_rev: [&'a mut [f32]; 3],
    out_hg_rev: [&'a mut [f32]; 3],
    out_rhc_rev: &'a mut [u8],
    out_bmask_rev: &'a mut [u8],
    out_bmin_rev: [&'a mut [f32]; 3],
    out_bmax_rev: [&'a mut [f32]; 3],
}

#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_bitwise_bool
)]
fn kde_stage2_row(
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

    kde_atan2_amp_row_512(
        in_planes[0],
        in_planes[1],
        ab_mult,
        3.0_f32,
        &mut amp0_row,
        &mut t0_row,
    );
    kde_atan2_amp_row_512(
        in_planes[2],
        in_planes[3],
        ab_mult,
        15.0_f32,
        &mut amp1_row,
        &mut t1_row,
    );
    kde_atan2_amp_row_512(
        in_planes[4],
        in_planes[5],
        ab_mult,
        2.0_f32,
        &mut amp2_row,
        &mut t2_row,
    );

    kde_phase_var_accum_row_512(&amp0_row, 0, &mut var_row);
    kde_phase_var_accum_row_512(&amp1_row, 1, &mut var_row);
    kde_phase_var_accum_row_512(&amp2_row, 2, &mut var_row);

    let dst_row = state.band_rows - 1 - local_y;
    let dst_off = dst_row * DEPTH_WIDTH;
    let mut row_mask = 0_u8;

    for chunk in (0..DEPTH_WIDTH).step_by(4) {
        let t0: [f32; 4] = t0_row[chunk..chunk + 4].try_into().unwrap_or([0.0; 4]);
        let t1: [f32; 4] = t1_row[chunk..chunk + 4].try_into().unwrap_or([0.0; 4]);
        let t2: [f32; 4] = t2_row[chunk..chunk + 4].try_into().unwrap_or([0.0; 4]);
        let mut ir_sum = [0.0_f32; 4];
        let mut var_sum = [0.0_f32; 4];
        for i in 0..4 {
            let x = chunk + i;
            ir_sum[i] = amp0_row[x] + amp1_row[x] + amp2_row[x];
            var_sum[i] = var_row[x] * inv_phase_scale_log2;
        }

        let (ph_hyp, errs) = if use_three {
            rank_hypotheses_x4::<true>(t0, t1, t2)
        } else {
            rank_hypotheses_x4::<false>(t0, t1, t2)
        };
        let mut ue0 = [0.0_f32; 4];
        let mut ue1 = [0.0_f32; 4];
        let mut ue2 = [0.0_f32; 4];
        for i in 0..4 {
            ue0[i] = errs[0][i] * inv_unwrap_scale_log2;
            ue1[i] = errs[1][i] * inv_unwrap_scale_log2;
            ue2[i] = errs[2][i] * inv_unwrap_scale_log2;
        }

        let plike = fast_exp2_neg_x4(var_sum);
        let u0 = fast_exp2_neg_x4(ue0);
        let u1 = fast_exp2_neg_x4(ue1);
        let u2 = if use_three {
            fast_exp2_neg_x4(ue2)
        } else {
            [0.0_f32; 4]
        };

        let d_off = dst_off + chunk;
        for i in 0..4 {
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

    // Build exact 16-pixel block phase bounds `[min_p, max_p]` and active hypothesis masks
    // for zero-overhead spatial-phase pruning in `filter_kde_band`.
    let b_row_off = dst_row * KDE_BLOCKS_PER_ROW;
    for blk in 0..KDE_BLOCKS_PER_ROW {
        let x_start = dst_off + (blk << KDE_BLOCK_SHIFT);
        let mut bm = 0_u8;
        for h in 0..n_hyps {
            let ps = &state.out_p_rev[h][x_start..x_start + 16];
            let cs = &state.out_c_rev[h][x_start..x_start + 16];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            let mut any = false;
            for i in 0..16 {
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

    // Compute per-hypothesis horizontal Gaussian sums for exact branch-and-bound pruning.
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

#[inline]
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
    while x + 4 <= fast_end {
        let src = &csum[x - radius..x + radius + 4];
        let mut acc = [0.0_f32; 4];
        for (k, &g) in gauss_kernel.iter().enumerate().take(kw) {
            for i in 0..4 {
                acc[i] += g * src[k + i];
            }
        }
        out[x..x + 4].copy_from_slice(&acc);
        x += 4;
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

#[inline]
#[allow(clippy::many_single_char_names)]
fn rank_hypotheses_x4<const USE_THREE: bool>(
    t0: [f32; 4],
    t1: [f32; 4],
    t2: [f32; 4],
) -> ([[f32; 4]; 3], [[f32; 4]; 3]) {
    let mut d1 = [0.0_f32; 4];
    let mut d2 = [0.0_f32; 4];
    let mut d3 = [0.0_f32; 4];
    let mut base_ph = [0.0_f32; 4];
    for lane in 0..4 {
        d1[lane] = t1[lane] - t0[lane];
        d2[lane] = t2[lane] - t0[lane];
        d3[lane] = t2[lane] - t1[lane];
        base_ph[lane] = (t2[lane] * 0.5_f32 + t1[lane] / 15.0_f32 + t0[lane] / 3.0_f32) / 3.0_f32;
    }

    let mut err_min0 = [100_000.0_f32; 4];
    let mut err_min1 = [200_000.0_f32; 4];
    let mut err_min2 = [300_000.0_f32; 4];
    let mut ind_min0 = [0_u32; 4];
    let mut ind_min1 = [0_u32; 4];
    let mut ind_min2 = [0_u32; 4];

    for i in 0..NUM_HYPOTHESES {
        let kc = HYP_CONSTANTS.k_const[i];
        let uc = HYP_CONSTANTS.u_coeff[i];
        let vc = HYP_CONSTANTS.v_coeff[i];
        #[allow(clippy::cast_possible_truncation)]
        let idx = i as u32;
        for lane in 0..4 {
            let err = kc + uc * d1[lane] + vc * d2[lane];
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

    let mut phases = [[0.0_f32; 4]; 3];
    let mut errs = [[0.0_f32; 4]; 3];
    for lane in 0..4 {
        let eval = |idx: usize| -> (f32, f32) {
            let e1 = HYP_CONSTANTS.c1[idx] - d1[lane];
            let e2 = HYP_CONSTANTS.c2[idx] - d2[lane];
            let e3 = HYP_CONSTANTS.c3[idx] - d3[lane];
            let err = HYP_W1 * e1 * e1 + HYP_W2 * e2 * e2 + HYP_W3 * e3 * e3;
            (base_ph[lane] + HYP_CONSTANTS.ph_off[idx], err)
        };
        let (p0, e0) = eval(ind_min0[lane] as usize);
        let (p1, e1) = eval(ind_min1[lane] as usize);
        phases[0][lane] = p0;
        phases[1][lane] = p1;
        errs[0][lane] = e0;
        errs[1][lane] = e1;
        if USE_THREE {
            let (p2, e2) = eval(ind_min2[lane] as usize);
            phases[2][lane] = p2;
            errs[2][lane] = e2;
        }
    }
    (phases, errs)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_kde_filter_parallel(
    phases: &[Box<[f32]>; 3],
    confs: &[Box<[f32]>; 3],
    horiz_gauss_h: &[Box<[f32]>; 3],
    sum_gauss_h: &mut [Box<[f32]>; 3],
    row_has_conf: &[u8],
    block_mask: &[u8],
    block_min_p: &[Box<[f32]>; 3],
    block_max_p: &[Box<[f32]>; 3],
    gauss_kernel: &[f32],
    x_table: &[f32],
    z_table: &[f32],
    params: &DepthProcessorParams,
    kde: &KdeParams,
    use_three: bool,
    n_workers: usize,
    bands: &[(usize, usize); MAX_TOF_WORKERS],
    depth_out: &mut [f32],
) {
    type FilterBandSlice<'a> = (usize, usize, &'a mut [f32], [&'a mut [f32]; 3]);

    let phase_refs = [&phases[0][..], &phases[1][..], &phases[2][..]];
    let conf_refs = [&confs[0][..], &confs[1][..], &confs[2][..]];
    let hg_refs = [
        &horiz_gauss_h[0][..],
        &horiz_gauss_h[1][..],
        &horiz_gauss_h[2][..],
    ];
    let bmin_refs = [
        &block_min_p[0][..],
        &block_min_p[1][..],
        &block_min_p[2][..],
    ];
    let bmax_refs = [
        &block_max_p[0][..],
        &block_max_p[1][..],
        &block_max_p[2][..],
    ];

    let [sg0, sg1, sg2] = sum_gauss_h;
    let mut rem_sg = [&mut sg0[..], &mut sg1[..], &mut sg2[..]];
    let mut rem_depth = depth_out;
    let mut slices: [Option<FilterBandSlice<'_>>; MAX_TOF_WORKERS] =
        [const { None }; MAX_TOF_WORKERS];
    for (slot, &(y0, y1)) in slices.iter_mut().zip(bands.iter().take(n_workers)) {
        let count = (y1 - y0) * DEPTH_WIDTH;
        let (head, tail) = rem_depth.split_at_mut(count);
        rem_depth = tail;
        let mut bsg = [&mut [][..], &mut [][..], &mut [][..]];
        for h in 0..3 {
            let take = std::mem::take(&mut rem_sg[h]);
            let (sg_head, sg_tail) = take.split_at_mut(count);
            bsg[h] = sg_head;
            rem_sg[h] = sg_tail;
        }
        *slot = Some((y0, y1, head, bsg));
    }

    std::thread::scope(|scope| {
        let mut iter = slices.iter_mut().filter_map(Option::take);
        let first = iter.next();
        for (y0, y1, out_band, sg_band_h) in iter {
            scope.spawn(move || {
                if use_three {
                    filter_kde_band::<3>(
                        y0,
                        y1,
                        phase_refs,
                        conf_refs,
                        hg_refs,
                        sg_band_h,
                        row_has_conf,
                        block_mask,
                        bmin_refs,
                        bmax_refs,
                        gauss_kernel,
                        x_table,
                        z_table,
                        params,
                        kde,
                        out_band,
                    );
                } else {
                    filter_kde_band::<2>(
                        y0,
                        y1,
                        phase_refs,
                        conf_refs,
                        hg_refs,
                        sg_band_h,
                        row_has_conf,
                        block_mask,
                        bmin_refs,
                        bmax_refs,
                        gauss_kernel,
                        x_table,
                        z_table,
                        params,
                        kde,
                        out_band,
                    );
                }
            });
        }
        if let Some((y0, y1, out_band, sg_band_h)) = first {
            if use_three {
                filter_kde_band::<3>(
                    y0,
                    y1,
                    phase_refs,
                    conf_refs,
                    hg_refs,
                    sg_band_h,
                    row_has_conf,
                    block_mask,
                    bmin_refs,
                    bmax_refs,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                );
            } else {
                filter_kde_band::<2>(
                    y0,
                    y1,
                    phase_refs,
                    conf_refs,
                    hg_refs,
                    sg_band_h,
                    row_has_conf,
                    block_mask,
                    bmin_refs,
                    bmax_refs,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                );
            }
        }
    });
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn filter_kde_band<const N_HYPS: usize>(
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
    // Exact-at-0 degree-3 minimax polynomial for `exp(u)` on `u in [-0.20, 0.0]`
    // (`max abs error = 1.89e-6`, `max rel error = 2.30e-6`, `k(0) == 1.0` bit-exact)
    // with `inv_2sigma2` absorbed into `(k1, k2, k3)` for 15-instruction range-reduction-free SIMD.
    const SMALL_U_LIMIT: f32 = 0.20_f32;
    const POLY_C1: f32 = 0.999_990_17_f32;
    const POLY_C2: f32 = 0.499_114_72_f32;
    const POLY_C3: f32 = 0.154_710_59_f32;
    let radius = kde.kde_neighborhood_size.clamp(1, 16);
    let r_i = isize::try_from(radius).unwrap_or(16);
    let inv_2sigma2 = -0.5_f32 / kde.kde_sigma_sqr;
    let inv_2sigma2_log2 = inv_2sigma2 * LOG2_E_F32;
    let d_small = if -inv_2sigma2 < 1.0e5_f32 {
        (SMALL_U_LIMIT / (-inv_2sigma2)).sqrt()
    } else {
        0.0_f32
    };
    let s2 = inv_2sigma2 * inv_2sigma2;
    let poly_k = [
        POLY_C1 * inv_2sigma2,
        POLY_C2 * s2,
        POLY_C3 * s2 * inv_2sigma2,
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
                    *dst += gy * src;
                }
            }
        }
    }

    let fast_start = (radius + 1).min(DEPTH_WIDTH - 1);
    let fast_end = (DEPTH_WIDTH - 1 - radius).max(fast_start);
    let x4_end = fast_start + ((fast_end - fast_start) & !3);

    // Borders and non-multiple-of-4 tail.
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

        for xr in x4_end..(DEPTH_WIDTH - 1) {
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

    // Fast register-resident SIMD `4`-wide interior processed in 64-pixel-wide vertical strips
    // with exact 16-pixel-block phase-range pruning AND exact per-hypothesis branch-and-bound.
    let mut tile_x = fast_start;
    while tile_x < x4_end {
        let tile_end = (tile_x + STRIP_WIDTH).min(x4_end);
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
            while x + 4 <= tile_end {
                filter_kde_x4::<N_HYPS>(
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
                    d_small,
                    poly_k,
                    [&sg0_row[x..x + 4], &sg1_row[x..x + 4], &sg2_row[x..x + 4]],
                    &x_row[x..x + 4],
                    &z_row[x..x + 4],
                    params,
                    kde.kde_threshold,
                    &mut row_out[x..x + 4],
                );
                x += 4;
            }
        }
        tile_x = tile_end;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_kde_scalar(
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
#[allow(clippy::inline_always, clippy::similar_names)]
fn min_max_4(v: [f32; 4]) -> (f32, f32) {
    let mn01 = if v[0] < v[1] { v[0] } else { v[1] };
    let mn23 = if v[2] < v[3] { v[2] } else { v[3] };
    let mx01 = if v[0] > v[1] { v[0] } else { v[1] };
    let mx23 = if v[2] > v[3] { v[2] } else { v[3] };
    (
        if mn01 < mn23 { mn01 } else { mn23 },
        if mx01 > mx23 { mx01 } else { mx23 },
    )
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_kde_hyp_x4_uncond(
    np: [f32; 4],
    cp: [f32; 4],
    gc: [f32; 4],
    inv_2sigma2_log2: f32,
    sum: &mut [f32; 4],
) {
    let d0 = np[0] - cp[0];
    let d1 = np[1] - cp[1];
    let d2 = np[2] - cp[2];
    let d3 = np[3] - cp[3];
    let y = [
        (d0 * d0) * inv_2sigma2_log2,
        (d1 * d1) * inv_2sigma2_log2,
        (d2 * d2) * inv_2sigma2_log2,
        (d3 * d3) * inv_2sigma2_log2,
    ];
    let k = fast_exp2_neg_x4_clamped(y);
    sum[0] += gc[0] * k[0];
    sum[1] += gc[1] * k[1];
    sum[2] += gc[2] * k[2];
    sum[3] += gc[3] * k[3];
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn eval_kde_hyp_x4_checked(
    np: [f32; 4],
    cp: [f32; 4],
    gc: [f32; 4],
    d2_cutoff: f32,
    inv_2sigma2_log2: f32,
    sum: &mut [f32; 4],
) {
    let d0 = np[0] - cp[0];
    let d1 = np[1] - cp[1];
    let d2 = np[2] - cp[2];
    let d3 = np[3] - cp[3];
    let sq = [d0 * d0, d1 * d1, d2 * d2, d3 * d3];
    let m01 = if sq[0] < sq[1] { sq[0] } else { sq[1] };
    let m23 = if sq[2] < sq[3] { sq[2] } else { sq[3] };
    let min_sq = if m01 < m23 { m01 } else { m23 };
    if min_sq >= d2_cutoff {
        return;
    }
    let y = [
        sq[0] * inv_2sigma2_log2,
        sq[1] * inv_2sigma2_log2,
        sq[2] * inv_2sigma2_log2,
        sq[3] * inv_2sigma2_log2,
    ];
    let k = fast_exp2_neg_x4(y);
    sum[0] += gc[0] * k[0];
    sum[1] += gc[1] * k[1];
    sum[2] += gc[2] * k[2];
    sum[3] += gc[3] * k[3];
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::inline_always,
    clippy::similar_names
)]
fn accum_kde_strip_x4(
    gk: &[f32],
    gy: f32,
    c_strip: &[f32],
    p_strip: &[f32],
    cp: [f32; 4],
    cp_min: f32,
    cp_max: f32,
    nb_min: f32,
    nb_max: f32,
    d_small: f32,
    poly_k: [f32; 3],
    d_cutoff: f32,
    d2_cutoff: f32,
    inv_2sigma2_log2: f32,
    check_sparse_c: bool,
    sum: &mut [f32; 4],
) {
    let max_span_a = nb_max - cp_min;
    let max_span_b = cp_max - nb_min;
    if max_span_a < d_small && max_span_b < d_small {
        let k1 = poly_k[0];
        let k2 = poly_k[1];
        let k3 = poly_k[2];
        let mut row_acc = [0.0_f32; 4];
        for ((&gx, c_sub), p_sub) in gk.iter().zip(c_strip.windows(4)).zip(p_strip.windows(4)) {
            for i in 0..4 {
                let d = p_sub[i] - cp[i];
                let d2 = d * d;
                let d4 = d2 * d2;
                let p01 = 1.0_f32 + d2 * k1;
                let p23 = k2 + d2 * k3;
                let k = p01 + d4 * p23;
                row_acc[i] += (gx * c_sub[i]) * k;
            }
        }
        sum[0] += gy * row_acc[0];
        sum[1] += gy * row_acc[1];
        sum[2] += gy * row_acc[2];
        sum[3] += gy * row_acc[3];
    } else if max_span_a < d_cutoff && max_span_b < d_cutoff {
        let mut row_acc = [0.0_f32; 4];
        for ((&gx, c_sub), p_sub) in gk.iter().zip(c_strip.windows(4)).zip(p_strip.windows(4)) {
            let gc = [gx * c_sub[0], gx * c_sub[1], gx * c_sub[2], gx * c_sub[3]];
            let np = [p_sub[0], p_sub[1], p_sub[2], p_sub[3]];
            eval_kde_hyp_x4_uncond(np, cp, gc, inv_2sigma2_log2, &mut row_acc);
        }
        sum[0] += gy * row_acc[0];
        sum[1] += gy * row_acc[1];
        sum[2] += gy * row_acc[2];
        sum[3] += gy * row_acc[3];
    } else if check_sparse_c {
        let mut row_acc = [0.0_f32; 4];
        for ((&gx, c_sub), p_sub) in gk.iter().zip(c_strip.windows(4)).zip(p_strip.windows(4)) {
            let c0 = c_sub[0];
            let c1 = c_sub[1];
            let c2 = c_sub[2];
            let c3 = c_sub[3];
            if (c0 + c1) + (c2 + c3) == 0.0_f32 {
                continue;
            }
            let gc = [gx * c0, gx * c1, gx * c2, gx * c3];
            let np = [p_sub[0], p_sub[1], p_sub[2], p_sub[3]];
            eval_kde_hyp_x4_checked(np, cp, gc, d2_cutoff, inv_2sigma2_log2, &mut row_acc);
        }
        sum[0] += gy * row_acc[0];
        sum[1] += gy * row_acc[1];
        sum[2] += gy * row_acc[2];
        sum[3] += gy * row_acc[3];
    } else {
        let mut row_acc = [0.0_f32; 4];
        for ((&gx, c_sub), p_sub) in gk.iter().zip(c_strip.windows(4)).zip(p_strip.windows(4)) {
            let gc = [gx * c_sub[0], gx * c_sub[1], gx * c_sub[2], gx * c_sub[3]];
            let np = [p_sub[0], p_sub[1], p_sub[2], p_sub[3]];
            eval_kde_hyp_x4_checked(np, cp, gc, d2_cutoff, inv_2sigma2_log2, &mut row_acc);
        }
        sum[0] += gy * row_acc[0];
        sum[1] += gy * row_acc[1];
        sum[2] += gy * row_acc[2];
        sum[3] += gy * row_acc[3];
    }
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn filter_kde_x4<const N_HYPS: usize>(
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
    d_small: f32,
    poly_k: [f32; 3],
    sg_rows: [&[f32]; 3],
    x_row: &[f32],
    z_row: &[f32],
    params: &DepthProcessorParams,
    kde_threshold: f32,
    out_slice: &mut [f32],
) {
    let g0: [f32; 4] = sg_rows[0][..4].try_into().unwrap_or([0.0; 4]);
    let g1: [f32; 4] = sg_rows[1][..4].try_into().unwrap_or([0.0; 4]);
    let g2: [f32; 4] = if N_HYPS >= 3 {
        sg_rows[2][..4].try_into().unwrap_or([0.0; 4])
    } else {
        [0.0_f32; 4]
    };
    let sg = [
        g0[0] + g1[0] + g2[0],
        g0[1] + g1[1] + g2[1],
        g0[2] + g1[2] + g2[2],
        g0[3] + g1[3] + g2[3],
    ];
    let mx01 = if sg[0] > sg[1] { sg[0] } else { sg[1] };
    let mx23 = if sg[2] > sg[3] { sg[2] } else { sg[3] };
    let max_sg = if mx01 > mx23 { mx01 } else { mx23 };
    if max_sg <= 0.5_f32 && 2.0_f32 * max_sg < kde_threshold {
        out_slice[..4].fill(0.0_f32);
        return;
    }

    let c_off = out_y * DEPTH_WIDTH + x0;
    let cp0: [f32; 4] = phases[0][c_off..c_off + 4].try_into().unwrap_or([0.0; 4]);
    let cp1: [f32; 4] = phases[1][c_off..c_off + 4].try_into().unwrap_or([0.0; 4]);
    let cp2: [f32; 4] = if N_HYPS >= 3 {
        phases[2][c_off..c_off + 4].try_into().unwrap_or([0.0; 4])
    } else {
        [0.0_f32; 4]
    };

    let (cp0_min, cp0_max) = min_max_4(cp0);
    let (cp1_min, cp1_max) = min_max_4(cp1);
    let (cp2_min, cp2_max) = if N_HYPS >= 3 {
        min_max_4(cp2)
    } else {
        (0.0_f32, 0.0_f32)
    };

    let mut sum0 = [0.0_f32; 4];
    let mut sum1 = [0.0_f32; 4];
    let mut sum2 = [0.0_f32; 4];

    let d2_cutoff = (EXP2_NEG_CLAMP / inv_2sigma2_log2).max(0.0_f32);
    let d_cutoff = d2_cutoff.sqrt();
    let oy_i = isize::try_from(out_y).unwrap_or(0);
    let r_i = isize::try_from(radius).unwrap_or(16);
    let kw = 2 * radius + 1;
    let strip_start = x0 - radius;
    let strip_len = kw + 3;
    let b_lo = strip_start >> KDE_BLOCK_SHIFT;
    let b_hi = (strip_start + strip_len - 1) >> KDE_BLOCK_SHIFT;
    let gk = &gauss_kernel[..kw];

    let eval_nb_hyp = |h_nb: usize, s0: &mut [f32; 4], s1: &mut [f32; 4], s2: &mut [f32; 4]| {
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

            let ov0 = (cp0_max + d_cutoff > nb_min) && (cp0_min - d_cutoff < nb_max);
            let ov1 = (cp1_max + d_cutoff > nb_min) && (cp1_min - d_cutoff < nb_max);
            let ov2 = N_HYPS >= 3 && (cp2_max + d_cutoff > nb_min) && (cp2_min - d_cutoff < nb_max);
            if !(ov0 || ov1 || ov2) {
                continue;
            }

            let gy = gauss_kernel[usize::try_from(dy + r_i).unwrap_or(0)];
            let base = ny * DEPTH_WIDTH + strip_start;
            let p_strip = &p_nb_plane[base..base + strip_len];
            let c_strip = &c_nb_plane[base..base + strip_len];

            if ov0 {
                accum_kde_strip_x4(
                    gk,
                    gy,
                    c_strip,
                    p_strip,
                    cp0,
                    cp0_min,
                    cp0_max,
                    nb_min,
                    nb_max,
                    d_small,
                    poly_k,
                    d_cutoff,
                    d2_cutoff,
                    inv_2sigma2_log2,
                    check_sparse_c,
                    s0,
                );
            }
            if ov1 {
                accum_kde_strip_x4(
                    gk,
                    gy,
                    c_strip,
                    p_strip,
                    cp1,
                    cp1_min,
                    cp1_max,
                    nb_min,
                    nb_max,
                    d_small,
                    poly_k,
                    d_cutoff,
                    d2_cutoff,
                    inv_2sigma2_log2,
                    check_sparse_c,
                    s1,
                );
            }
            if ov2 {
                accum_kde_strip_x4(
                    gk,
                    gy,
                    c_strip,
                    p_strip,
                    cp2,
                    cp2_min,
                    cp2_max,
                    nb_min,
                    nb_max,
                    d_small,
                    poly_k,
                    d_cutoff,
                    d2_cutoff,
                    inv_2sigma2_log2,
                    check_sparse_c,
                    s2,
                );
            }
        }
    };

    // Pass 0: evaluate primary neighbor hypothesis `h_nb == 0`.
    eval_nb_hyp(0, &mut sum0, &mut sum1, &mut sum2);

    // Exact mathematical branch-and-bound pruning: since every kernel weight lies in `[0, 1]`,
    // remaining hypotheses `h_nb >= 1` can add at most `rem = g1 + g2` to any hypothesis score.
    // Whenever `sum0` already strictly exceeds `sum1 + rem` (and `sum2 + rem`) AND clears
    // `kde_threshold`, hypothesis `0` is provably the winning hypothesis with zero approximation.
    let thr_safe = kde_threshold.max(0.0_f32) * 1.001_f32;
    let mut skip_after_h0 = true;
    for i in 0..4 {
        let rem = g1[i] + g2[i];
        if rem == 0.0_f32 {
            continue;
        }
        let norm = if sg[i] > 0.5_f32 {
            1.0_f32 / sg[i]
        } else {
            2.0_f32
        };
        let s0 = sum0[i];
        let beats_1 = s0 > (sum1[i] + rem) * 1.001_f32;
        let beats_2 = N_HYPS < 3 || s0 > (sum2[i] + rem) * 1.001_f32;
        let passes_thr = s0 * norm > thr_safe;
        if !(beats_1 && beats_2 && passes_thr) {
            skip_after_h0 = false;
            break;
        }
    }

    if !skip_after_h0 {
        eval_nb_hyp(1, &mut sum0, &mut sum1, &mut sum2);

        if N_HYPS >= 3 {
            let mut skip_h2 = true;
            for i in 0..4 {
                let rem2 = g2[i];
                if rem2 == 0.0_f32 {
                    continue;
                }
                let norm = if sg[i] > 0.5_f32 {
                    1.0_f32 / sg[i]
                } else {
                    2.0_f32
                };
                let (best, second) = if sum0[i] >= sum1[i] {
                    (sum0[i], sum1[i])
                } else {
                    (sum1[i], sum0[i])
                };
                if !(best > (second + rem2) * 1.001_f32
                    && best > (sum2[i] + rem2) * 1.001_f32
                    && best * norm > thr_safe)
                {
                    skip_h2 = false;
                    break;
                }
            }
            if !skip_h2 {
                eval_nb_hyp(2, &mut sum0, &mut sum1, &mut sum2);
            }
        }
    }

    for i in 0..4 {
        out_slice[i] = finalize_kde_pixel(
            [cp0[i], cp1[i], cp2[i]],
            [sum0[i], sum1[i], sum2[i]],
            sg[i],
            N_HYPS,
            x_row[i],
            z_row[i],
            params,
            kde_threshold,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn finalize_kde_pixel(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tof_cpu::TWO_PI_F64;

    #[test]
    fn kde_defaults_and_tables_work_without_alloc_after_init() -> Result<(), Freenect2Error> {
        let mut proc = KdeDepthPacketProcessor::uninitialized();
        let ir = vec![0.0_f32; DEPTH_PIXELS];
        let depth = vec![0.0_f32; DEPTH_PIXELS];
        let mut ir_mut = ir;
        let mut depth_mut = depth;
        assert!(matches!(
            proc.process(&[0_u8; 32], &mut ir_mut, &mut depth_mut),
            Err(Freenect2Error::MissingCalibration(_))
        ));

        let cam = IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 255.5,
            cy: 211.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let p0 = P0Tables::allocated();
        let mut kde = KdeDepthPacketProcessor::new(
            cam,
            &p0,
            DepthProcessorConfig {
                min_depth: 0.5,
                max_depth: 8.5,
                enable_bilateral_filter: true,
                enable_edge_aware_filter: true,
            },
        )?;
        kde.set_kde_parameters(KdeParams {
            num_hypotheses: 3,
            ..KdeParams::default()
        });
        assert_eq!(kde.kde_parameters().num_hypotheses, 3);
        let pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
        kde.process(&pkt, &mut ir_mut, &mut depth_mut)?;
        assert!(depth_mut.iter().all(|&d| d == 0.0));
        Ok(())
    }

    #[test]
    fn kde_unwraps_beyond_4500mm_on_synthetic_tof() -> Result<(), Freenect2Error> {
        // Construct uniform synthetic ToF subframes corresponding to ~6200 mm (> 4.5 m).
        let mut lut = [0_i16; crate::DEPTH_LUT_SIZE];
        for i in 0..1024 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            {
                lut[i] = i as i16;
                lut[1024 + i] = -(i as i16);
            }
        }
        let target_depth_mm = 6200.0_f64;
        // In Kinect v2 KDE phase unwrapping: S = phase_total * (1/3 + 1/15 + 1/2) / 3 = depth / 625.0,
        // and each frequency's wrapped phase is phi_f = ((S mod f) / f) * 2*pi for f in [3, 15, 2].
        let s_val = target_depth_mm / 625.0;
        let freqs = [3.0_f64, 15.0, 2.0];
        let phase_p = [
            0.0_f64,
            2.0 * std::f64::consts::PI / 3.0,
            4.0 * std::f64::consts::PI / 3.0,
        ];

        let mut pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
        for (f, &freq) in freqs.iter().enumerate() {
            let phi_f = ((s_val % freq) / freq) * TWO_PI_F64;
            for (p, &pp) in phase_p.iter().enumerate() {
                let sf = f * 3 + p;
                let sample = (80.0_f64 * (phi_f + pp).cos()).round();
                #[allow(clippy::cast_possible_truncation)]
                let s_i16 = sample as i16;
                let code = if s_i16 >= 0 {
                    u16::try_from(s_i16).unwrap_or(0)
                } else {
                    1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                };
                for y in 0..DEPTH_HEIGHT {
                    let row_base =
                        sf * crate::DEPTH_SUBFRAME_BYTES + y * crate::DEPTH_SUBFRAME_ROW_BYTES;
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

        let cam = IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 255.5,
            cy: 211.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let p0 = P0Tables::allocated();
        let mut ir_out = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth_out = vec![0.0_f32; DEPTH_PIXELS];
        for (bilateral, edge_aware, n_hyp) in
            [(false, false, 2_u8), (true, true, 2_u8), (true, true, 3_u8)]
        {
            let mut kde = KdeDepthPacketProcessor::new(
                cam,
                &p0,
                DepthProcessorConfig {
                    min_depth: 0.5,
                    max_depth: 8.5,
                    enable_bilateral_filter: bilateral,
                    enable_edge_aware_filter: edge_aware,
                },
            )?;
            let mut params = *kde.parameters();
            params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
            kde.set_parameters(params);
            kde.set_kde_parameters(KdeParams {
                num_hypotheses: n_hyp,
                ..KdeParams::default()
            });
            kde.load_lookup_table(&lut)?;

            kde.process(&pkt, &mut ir_out, &mut depth_out)?;
            let center_d = depth_out[(DEPTH_HEIGHT / 2) * DEPTH_WIDTH + (DEPTH_WIDTH / 2)];
            assert!(
                (center_d - 6200.0).abs() < 25.0,
                "expected ~6200 mm KDE depth > 4.5 m (bilat={bilateral}, hyp={n_hyp}), got {center_d}"
            );
        }
        Ok(())
    }

    #[test]
    fn fast_math_helpers_match_std_within_tolerance() {
        for base in -26..=0 {
            #[allow(clippy::cast_precision_loss)]
            let ys = [
                base as f32,
                base as f32 + 0.17,
                base as f32 + 0.53,
                (base as f32 + 0.89).min(0.0),
            ];
            let approx = fast_exp2_neg_x4(ys);
            for (&y, &a) in ys.iter().zip(&approx) {
                let exact = 2.0_f32.powf(y);
                if y >= EXP2_NEG_CLAMP {
                    let rel = (a - exact).abs() / exact.max(1e-30);
                    assert!(
                        rel < 5.0e-6,
                        "fast_exp2_neg_x4({y}): approx={a}, exact={exact}, rel={rel}"
                    );
                } else {
                    assert!(
                        (0.0..=1.0e-7).contains(&a),
                        "fast_exp2_neg_x4({y}) clamp failed: {a}"
                    );
                }
            }
        }

        let xs = [1.0_f32, -1.0, -0.35, 0.0];
        let ys = [0.25_f32, 2.5, -0.8, 0.0];
        let angs = fast_atan2_wrap_x4(ys, xs);
        for i in 0..4 {
            let mut exact = ys[i].atan2(xs[i]);
            if exact < 0.0 {
                exact += 2.0 * std::f32::consts::PI;
            }
            if exact >= 2.0 * std::f32::consts::PI {
                exact = 0.0;
            }
            let diff = (angs[i] - exact).abs();
            assert!(
                diff < 2.0e-6,
                "fast_atan2_wrap_x4({}, {}): approx={}, exact={}, diff={diff}",
                ys[i],
                xs[i],
                angs[i],
                exact
            );
        }

        let us = [0.0_f32, 0.2, 1.0, 42.5];
        let atans = fast_atan_pos_x4(us);
        for (&u, &a) in us.iter().zip(&atans) {
            let exact = u.atan();
            assert!(
                (a - exact).abs() < 2.0e-6,
                "fast_atan_pos_x4({u}): approx={a}, exact={exact}"
            );
        }

        let t0 = [0.4_f32, 1.7, 2.6, 0.9];
        let t1 = [1.2_f32, 8.3, 12.1, 4.4];
        let t2 = [0.8_f32, 1.1, 1.9, 0.3];
        let (ph2, err2) = rank_hypotheses_x4::<false>(t0, t1, t2);
        let (ph3, err3) = rank_hypotheses_x4::<true>(t0, t1, t2);
        for lane in 0..4 {
            let mut scored: Vec<(f32, f32)> = HYPOTHESES_KNM
                .iter()
                .map(|&(k, n, m)| {
                    let e1 = 3.0 * n + t0[lane] - 15.0 * k - t1[lane];
                    let e2 = 3.0 * n + t0[lane] - 2.0 * m - t2[lane];
                    let e3 = 15.0 * k + t1[lane] - 2.0 * m - t2[lane];
                    let err = HYP_W1 * e1 * e1 + HYP_W2 * e2 * e2 + HYP_W3 * e3 * e3;
                    let ph = (t0[lane] / 3.0 + n + t1[lane] / 15.0 + k + t2[lane] * 0.5 + m) / 3.0;
                    (err, ph)
                })
                .collect();
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            for h in 0..2 {
                assert!(
                    (err2[h][lane] - scored[h].0).abs() < 1e-4,
                    "2-hyp err mismatch lane={lane} h={h}: got {}, expected {}",
                    err2[h][lane],
                    scored[h].0
                );
                assert!((ph2[h][lane] - scored[h].1).abs() < 1e-5);
            }
            for h in 0..3 {
                assert!(
                    (err3[h][lane] - scored[h].0).abs() < 1e-4,
                    "3-hyp err mismatch lane={lane} h={h}: got {}, expected {}",
                    err3[h][lane],
                    scored[h].0
                );
                assert!((ph3[h][lane] - scored[h].1).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn set_kde_parameters_sanitizes_invalid_and_extreme_values() -> Result<(), Freenect2Error> {
        let mut proc = KdeDepthPacketProcessor::uninitialized();
        proc.set_kde_parameters(KdeParams {
            kde_sigma_sqr: f32::NAN,
            unwrapping_likelihood_scale: -5.0,
            phase_confidence_scale: 0.0,
            kde_threshold: f32::INFINITY,
            kde_neighborhood_size: 0,
            num_hypotheses: 99,
        });
        let p = proc.kde_parameters();
        let def = KdeParams::default();
        assert!((p.kde_sigma_sqr - def.kde_sigma_sqr).abs() < 1e-9);
        assert!((p.unwrapping_likelihood_scale - def.unwrapping_likelihood_scale).abs() < 1e-9);
        assert!((p.phase_confidence_scale - def.phase_confidence_scale).abs() < 1e-9);
        assert!((p.kde_threshold - def.kde_threshold).abs() < 1e-9);
        assert_eq!(p.kde_neighborhood_size, 1);
        assert_eq!(p.num_hypotheses, 3);

        proc.set_kde_parameters(KdeParams {
            kde_neighborhood_size: 128,
            num_hypotheses: 1,
            ..def
        });
        assert_eq!(proc.kde_parameters().kde_neighborhood_size, 16);
        assert_eq!(proc.kde_parameters().num_hypotheses, 2);

        let cam = IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 255.5,
            cy: 211.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let p0 = P0Tables::allocated();
        let mut kde = KdeDepthPacketProcessor::new(cam, &p0, DepthProcessorConfig::default())?;
        kde.set_kde_parameters(KdeParams {
            kde_neighborhood_size: 1,
            num_hypotheses: 3,
            ..def
        });
        let pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
        let mut ir = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth = vec![0.0_f32; DEPTH_PIXELS];
        kde.process(&pkt, &mut ir, &mut depth)?;
        assert!(depth.iter().all(|v| v.is_finite()));
        Ok(())
    }

    fn build_uniform_tof_packet(target_depth_mm: f64, amplitude: f64) -> (Vec<u8>, Vec<i16>) {
        let mut lut = vec![0_i16; crate::DEPTH_LUT_SIZE];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = if i < 1024 {
                i16::try_from(i).unwrap_or(0)
            } else {
                -i16::try_from(i - 1024).unwrap_or(0)
            };
        }
        let s_val = target_depth_mm / 625.0;
        let freqs = [3.0_f64, 15.0, 2.0];
        let phase_p = [
            0.0_f64,
            2.0 * std::f64::consts::PI / 3.0,
            4.0 * std::f64::consts::PI / 3.0,
        ];
        let mut pkt = vec![0_u8; crate::DEPTH_MIN_PACKET_BYTES];
        for (f, &freq) in freqs.iter().enumerate() {
            let phi_f = ((s_val % freq) / freq) * TWO_PI_F64;
            for (p, &pp) in phase_p.iter().enumerate() {
                let sf = f * 3 + p;
                let sample = (amplitude * (phi_f + pp).cos()).round();
                #[allow(clippy::cast_possible_truncation)]
                let s_i16 = sample as i16;
                let code = if s_i16 >= 0 {
                    u16::try_from(s_i16).unwrap_or(0)
                } else {
                    1024_u16 + u16::try_from(-s_i16).unwrap_or(0)
                };
                for y in 0..DEPTH_HEIGHT {
                    let row_base =
                        sf * crate::DEPTH_SUBFRAME_BYTES + y * crate::DEPTH_SUBFRAME_ROW_BYTES;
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
        (pkt, lut)
    }

    #[test]
    fn kde_matches_cpu_below_4500mm_on_synthetic_tof() -> Result<(), Freenect2Error> {
        let (pkt, lut) = build_uniform_tof_packet(2100.0, 120.0);

        let cam = IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 255.5,
            cy: 211.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let p0 = P0Tables::allocated();
        let cfg = DepthProcessorConfig {
            min_depth: 0.5,
            max_depth: 4.5,
            enable_bilateral_filter: true,
            enable_edge_aware_filter: true,
        };
        let mut cpu = CpuDepthPacketProcessor::new(cam, &p0, cfg)?;
        let mut cpu_params = *cpu.parameters();
        cpu_params.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
        cpu.set_parameters(cpu_params);
        cpu.load_lookup_table(&lut)?;

        let mut ir_cpu = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth_cpu = vec![0.0_f32; DEPTH_PIXELS];
        cpu.process(&pkt, &mut ir_cpu, &mut depth_cpu)?;

        let mut ir_kde = vec![0.0_f32; DEPTH_PIXELS];
        let mut depth_kde = vec![0.0_f32; DEPTH_PIXELS];
        for n_hyp in [2_u8, 3_u8] {
            let mut kde = KdeDepthPacketProcessor::new(cam, &p0, cfg)?;
            kde.set_parameters(cpu_params);
            kde.set_kde_parameters(KdeParams {
                num_hypotheses: n_hyp,
                ..KdeParams::default()
            });
            kde.load_lookup_table(&lut)?;
            kde.process(&pkt, &mut ir_kde, &mut depth_kde)?;

            let mut max_err = 0.0_f32;
            let mut checked = 0_usize;
            for y in 16..(DEPTH_HEIGHT - 16) {
                for x in 16..(DEPTH_WIDTH - 16) {
                    let idx = y * DEPTH_WIDTH + x;
                    let c = depth_cpu[idx];
                    let k = depth_kde[idx];
                    assert!(
                        c > 1500.0 && k > 1500.0,
                        "expected valid depth at ({x},{y})"
                    );
                    max_err = max_err.max((k - c).abs());
                    checked += 1;
                }
            }
            assert!(checked > 100_000);
            assert!(
                max_err <= 1.0e-2,
                "KDE ({n_hyp} hyp) diverged from CPU on uniform <4.5m ToF: max_err={max_err}"
            );
        }
        Ok(())
    }

    #[test]
    fn kde_simd_pruning_matches_scalar_reference_on_step_and_deep_scenes()
    -> Result<(), Freenect2Error> {
        // Exercise both `<4.5 m` and `>4.5 m` (second-hypothesis) regimes plus a sharp step edge
        // so small-d minimax, general fast_exp2, block bounds, and branch-and-bound pruning all run.
        let (mut pkt, lut) = build_uniform_tof_packet(2100.0, 120.0);
        let (pkt_deep, _) = build_uniform_tof_packet(6200.0, 120.0);
        // Copy bottom half of every subframe from the 6.2 m scene to create a sharp 4.1 m step.
        for sf in 0..9 {
            let sf_off = sf * crate::DEPTH_SUBFRAME_BYTES;
            let mid = (DEPTH_HEIGHT / 2) * crate::DEPTH_SUBFRAME_ROW_BYTES;
            let end = DEPTH_HEIGHT * crate::DEPTH_SUBFRAME_ROW_BYTES;
            pkt[sf_off + mid..sf_off + end].copy_from_slice(&pkt_deep[sf_off + mid..sf_off + end]);
        }

        let cam = IrCameraParams {
            fx: 365.0,
            fy: 365.0,
            cx: 255.5,
            cy: 211.5,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let p0 = P0Tables::allocated();
        let cfg = DepthProcessorConfig {
            min_depth: 0.5,
            max_depth: 8.5,
            enable_bilateral_filter: true,
            enable_edge_aware_filter: true,
        };
        for n_hyp in [2_u8, 3_u8] {
            let mut kde = KdeDepthPacketProcessor::new(cam, &p0, cfg)?;
            let mut p = *kde.parameters();
            p.ab_multiplier_per_frq = [1.0, 1.0, 1.0];
            kde.set_parameters(p);
            kde.set_kde_parameters(KdeParams {
                num_hypotheses: n_hyp,
                ..KdeParams::default()
            });
            kde.load_lookup_table(&lut)?;

            let mut ir = vec![0.0_f32; DEPTH_PIXELS];
            let mut depth = vec![0.0_f32; DEPTH_PIXELS];
            kde.process(&pkt, &mut ir, &mut depth)?;
            assert!(depth.iter().all(|v| v.is_finite()));

            // Compare SIMD interior pixels directly against `filter_kde_scalar` using the exact
            // stored `phases`/`confs`/`sum_gauss_h` tables.
            let phase_refs = [&kde.phases[0][..], &kde.phases[1][..], &kde.phases[2][..]];
            let conf_refs = [&kde.confs[0][..], &kde.confs[1][..], &kde.confs[2][..]];
            let (x_table, z_table) = kde.cpu_front.kde_xz_tables();
            let radius = kde.kde_params.kde_neighborhood_size;
            let r_i = isize::try_from(radius).unwrap_or(5);
            let inv_2sigma2 = -0.5_f32 / kde.kde_params.kde_sigma_sqr;
            let nh = usize::from(n_hyp);
            for y in [32_usize, 210, 211, 212, 213, 380] {
                let oy_i = isize::try_from(y).unwrap_or(0);
                let from_y = if y > radius { -r_i } else { -oy_i + 1 };
                let to_y = if y + radius < 423 { r_i } else { 423 - oy_i };
                let xz_off = (DEPTH_HEIGHT - 1 - y) * DEPTH_WIDTH;
                for x in (16..496).step_by(7) {
                    let idx = y * DEPTH_WIDTH + x;
                    let sg = kde.sum_gauss_h[0][idx]
                        + kde.sum_gauss_h[1][idx]
                        + if nh >= 3 {
                            kde.sum_gauss_h[2][idx]
                        } else {
                            0.0_f32
                        };
                    let scalar_ref = filter_kde_scalar(
                        y,
                        x,
                        from_y,
                        to_y,
                        -r_i,
                        r_i,
                        radius,
                        phase_refs,
                        conf_refs,
                        &kde.gauss_kernel,
                        inv_2sigma2,
                        nh,
                        sg,
                        x_table[xz_off + x],
                        z_table[xz_off + x],
                        kde.parameters(),
                        kde.kde_params.kde_threshold,
                    );
                    assert!(
                        (depth[idx] - scalar_ref).abs() <= 1e-4,
                        "KDE SIMD vs scalar mismatch (n_hyp={n_hyp}) at ({x},{y}): simd={} scalar={}",
                        depth[idx],
                        scalar_ref
                    );
                }
            }
        }
        Ok(())
    }
}
