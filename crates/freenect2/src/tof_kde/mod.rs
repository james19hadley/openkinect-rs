//! Pure-Rust SIMD multi-threaded Kernel Density Estimation (KDE) depth processor (`> 4.5 m`).
//!
//! Organized into focused submodules:
//! - `tables`: hypothesis constants, [`KdeParams`], spatial Gaussian kernels, and Poisson-summation
//!   Fourier plans.
//! - `stage2`: streaming phase/variance extraction, hypothesis ranking, and 8-pixel pruning blocks.
//! - `fourier`: range-guarded Poisson-summation Fourier-separable KDE (`O(R * K)` fast path).
//! - `kernel`: exact 8-wide SIMD spatial KDE fallback, scalar reference, and pixel finalizer.

#![forbid(unsafe_code)]

mod fourier;
mod kernel;
mod stage2;
mod tables;
#[cfg(test)]
mod tests;

pub use tables::KdeParams;

use fourier::filter_kde_band_fourier;
use kernel::filter_kde_band_spatial;
use stage2::{KdeStage2BandState, kde_stage2_row};
use tables::{
    FourierWorkerScratch, KDE_BLOCKS_PER_ROW, KDE_TOTAL_BLOCKS, build_fourier_plan,
    build_gauss_kernel,
};

use crate::calibration::P0Tables;
use crate::error::Freenect2Error;
use crate::pool::{self, arch_has_fma};
use crate::tof_cpu::{
    CpuDepthPacketProcessor, DepthProcessorConfig, DepthProcessorParams, IrCameraTables,
    MAX_TOF_WORKERS, build_row_bands, worker_count,
};
use crate::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams};

/// Pure-Rust SIMD multi-threaded Kernel Density Estimation (KDE) depth processor (`> 4.5 m`).
///
/// Ported from `OpenCLKdeDepthPacketProcessor` ("Efficient Phase Unwrapping using Kernel Density
/// Estimation", ECCV 2016) reusing [`CpuDepthPacketProcessor`] Stage 1 and joint bilateral Filter 1.
/// Uses range-guarded Poisson-summation Fourier-separable KDE (`O(R * K)`) when `K <= 32` and
/// falls back to 8/16-wide SIMD exact spatial KDE otherwise. Performs zero per-frame heap
/// allocations during [`Self::process`].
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
    fourier_scratch: Vec<FourierWorkerScratch>,
    gauss_kernel: Vec<f32>,
    kde_params: KdeParams,
}

impl KdeDepthPacketProcessor {
    fn with_cpu_front(cpu_front: CpuDepthPacketProcessor) -> Self {
        let kde_params = KdeParams::default();
        let n_workers = worker_count();
        Self {
            cpu_front,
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
            fourier_scratch: (0..n_workers)
                .map(|_| FourierWorkerScratch::new())
                .collect(),
            gauss_kernel: build_gauss_kernel(kde_params.kde_neighborhood_size),
            kde_params,
        }
    }

    /// Allocate an uninitialized KDE processor with default configuration and calibration unset.
    #[must_use]
    pub fn uninitialized() -> Self {
        Self::with_cpu_front(CpuDepthPacketProcessor::uninitialized())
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
        Self::with_cpu_front(CpuDepthPacketProcessor::from_tables(
            ir_tables, p0_tables, config,
        ))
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

        let sink = KdeStage2RowSink {
            params: &params,
            kde: &kde,
            gauss_kernel,
            radius,
            use_three,
        };
        self.cpu_front.run_stage1_filter1_streaming(
            packet,
            ir_out,
            depth_out.len(),
            n_workers,
            &bands,
            &mut band_states,
            &sink,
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
            &mut self.fourier_scratch,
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

struct KdeStage2RowSink<'a> {
    params: &'a DepthProcessorParams,
    kde: &'a KdeParams,
    gauss_kernel: &'a [f32],
    radius: usize,
    use_three: bool,
}

impl crate::tof_cpu::Stage1RowSink<KdeStage2BandState<'_>> for KdeStage2RowSink<'_> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn on_row<const USE_FMA: bool>(
        &self,
        state: &mut KdeStage2BandState<'_>,
        local_y: usize,
        _y: usize,
        ab_planes: [&[f32; DEPTH_WIDTH]; 6],
    ) {
        kde_stage2_row::<USE_FMA>(
            local_y,
            ab_planes,
            self.params,
            self.kde,
            self.gauss_kernel,
            self.radius,
            self.use_three,
            state,
        );
    }
}

struct FourierBandTask<'a, const N_HYPS: usize, const USE_FMA: bool> {
    y0: usize,
    y1: usize,
    phases: [&'a [f32]; 3],
    confs: [&'a [f32]; 3],
    row_has_conf: &'a [u8],
    block_mask: &'a [u8],
    block_min_p: [&'a [f32]; 3],
    block_max_p: [&'a [f32]; 3],
    scratch: &'a mut FourierWorkerScratch,
    gauss_kernel: &'a [f32],
    x_table: &'a [f32],
    z_table: &'a [f32],
    params: &'a DepthProcessorParams,
    kde: &'a KdeParams,
    out_band: &'a mut [f32],
}

impl<const N_HYPS: usize, const USE_FMA: bool> pulp::WithSimd
    for FourierBandTask<'_, N_HYPS, USE_FMA>
{
    type Output = ();

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
        filter_kde_band_fourier::<N_HYPS, USE_FMA>(
            self.y0,
            self.y1,
            self.phases,
            self.confs,
            self.row_has_conf,
            self.block_mask,
            self.block_min_p,
            self.block_max_p,
            self.scratch,
            self.gauss_kernel,
            self.x_table,
            self.z_table,
            self.params,
            self.kde,
            self.out_band,
        );
    }
}

struct SpatialBandTask<'a, const N_HYPS: usize, const USE_FMA: bool> {
    y0: usize,
    y1: usize,
    phases: [&'a [f32]; 3],
    confs: [&'a [f32]; 3],
    horiz_gauss_h: [&'a [f32]; 3],
    sum_gauss_band_h: [&'a mut [f32]; 3],
    row_has_conf: &'a [u8],
    block_mask: &'a [u8],
    block_min_p: [&'a [f32]; 3],
    block_max_p: [&'a [f32]; 3],
    gauss_kernel: &'a [f32],
    x_table: &'a [f32],
    z_table: &'a [f32],
    params: &'a DepthProcessorParams,
    kde: &'a KdeParams,
    out_band: &'a mut [f32],
}

impl<const N_HYPS: usize, const USE_FMA: bool> pulp::WithSimd
    for SpatialBandTask<'_, N_HYPS, USE_FMA>
{
    type Output = ();

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn with_simd<Simd: pulp::Simd>(self, _simd: Simd) {
        filter_kde_band_spatial::<N_HYPS, USE_FMA>(
            self.y0,
            self.y1,
            self.phases,
            self.confs,
            self.horiz_gauss_h,
            self.sum_gauss_band_h,
            self.row_has_conf,
            self.block_mask,
            self.block_min_p,
            self.block_max_p,
            self.gauss_kernel,
            self.x_table,
            self.z_table,
            self.params,
            self.kde,
            self.out_band,
        );
    }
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
    fourier_scratch: &mut [FourierWorkerScratch],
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
    type FilterBandSlice<'a> = (
        usize,
        usize,
        &'a mut [f32],
        [&'a mut [f32]; 3],
        &'a mut FourierWorkerScratch,
    );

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

    let max_phase_allowed = params.max_depth * (9.0_f32 / 18_750.0_f32);
    let use_fourier = build_fourier_plan(0.0_f32, max_phase_allowed, kde.kde_sigma_sqr).is_some();

    let [sg0, sg1, sg2] = sum_gauss_h;
    let mut rem_sg = [&mut sg0[..], &mut sg1[..], &mut sg2[..]];
    let mut rem_depth = depth_out;
    let mut slices: [Option<FilterBandSlice<'_>>; MAX_TOF_WORKERS] =
        [const { None }; MAX_TOF_WORKERS];
    for ((slot, f_scratch), &(y0, y1)) in slices
        .iter_mut()
        .zip(fourier_scratch.iter_mut())
        .zip(bands.iter().take(n_workers))
    {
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
        *slot = Some((y0, y1, head, bsg, f_scratch));
    }

    let arch = pulp::Arch::new();
    let has_fma = arch_has_fma(arch);
    pool::run_parallel_mut(&mut slices[..n_workers], |slot| {
        let Some((y0, y1, out_band, sg_band_h, f_scratch)) = slot.take() else {
            return;
        };
        if use_fourier {
            match (use_three, has_fma) {
                (true, true) => arch.dispatch(FourierBandTask::<3, true> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    scratch: f_scratch,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
                (true, false) => arch.dispatch(FourierBandTask::<3, false> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    scratch: f_scratch,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
                (false, true) => arch.dispatch(FourierBandTask::<2, true> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    scratch: f_scratch,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
                (false, false) => arch.dispatch(FourierBandTask::<2, false> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    scratch: f_scratch,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
            }
        } else {
            match (use_three, has_fma) {
                (true, true) => arch.dispatch(SpatialBandTask::<3, true> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    horiz_gauss_h: hg_refs,
                    sum_gauss_band_h: sg_band_h,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
                (true, false) => arch.dispatch(SpatialBandTask::<3, false> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    horiz_gauss_h: hg_refs,
                    sum_gauss_band_h: sg_band_h,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
                (false, true) => arch.dispatch(SpatialBandTask::<2, true> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    horiz_gauss_h: hg_refs,
                    sum_gauss_band_h: sg_band_h,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
                (false, false) => arch.dispatch(SpatialBandTask::<2, false> {
                    y0,
                    y1,
                    phases: phase_refs,
                    confs: conf_refs,
                    horiz_gauss_h: hg_refs,
                    sum_gauss_band_h: sg_band_h,
                    row_has_conf,
                    block_mask,
                    block_min_p: bmin_refs,
                    block_max_p: bmax_refs,
                    gauss_kernel,
                    x_table,
                    z_table,
                    params,
                    kde,
                    out_band,
                }),
            }
        }
    });
}
