//! Band-partitioned fused streaming pipeline and L1/L2-resident per-worker ring scratch.

#![forbid(unsafe_code)]

#[cfg(doc)]
use super::CpuDepthPacketProcessor;
use super::filter1::{
    CPP_BILATERAL_LOG2_E, bilateral_freq_row_padded, compute_down_edges_padded,
    compute_forward_edges_padded, is_sym_gauss,
};
use super::filter2::filter2_row_padded;
use super::simd_math::simd_cpp_min;
use super::stage1::{stage1_freq_row_aosoa, unpack_subframe_row_lut_f32};
use super::stage2::{Stage2ConfClamp, stage2_row_padded};
use super::tables::{
    DEPTH_LUT_SIZE, DEPTH_SUBFRAME_BYTES, DEPTH_SUBFRAME_ROW_BYTES, DepthProcessorParams,
    MAX_TOF_WORKERS, PAD_WIDTH, TRIG_AOSOA_ROW_STRIDE, TRIG_CHUNK_LANES, TRIG_CHUNKS_PER_ROW,
};
use crate::pool::{self, arch_has_fma};
use crate::types::{DEPTH_HEIGHT, DEPTH_WIDTH};

pub(crate) fn worker_count() -> usize {
    pool::worker_count()
}

pub(crate) fn build_row_bands(n_workers: usize) -> [(usize, usize); MAX_TOF_WORKERS] {
    let mut bands = [(0_usize, 0_usize); MAX_TOF_WORKERS];
    let base = DEPTH_HEIGHT / n_workers;
    let rem = DEPTH_HEIGHT % n_workers;
    let mut y = 0;
    for (t, band) in bands.iter_mut().take(n_workers).enumerate() {
        let h = base + usize::from(t < rem);
        *band = (y, y + h);
        y += h;
    }
    bands
}

/// Per-worker L1/L2-resident ring scratch for the fused single-scope streaming `ToF` pipeline.
///
/// Allocated once per worker in [`CpuDepthPacketProcessor::uninitialized`] (~211 KiB/worker) so
/// every frame executes with zero per-frame heap allocations and zero full-frame intermediate
/// DRAM roundtrips.
pub(crate) struct FusedBandScratch {
    /// Unpacked `f32` measurement rows `[0..3]` for one frequency triple.
    m_rows: Box<[[f32; DEPTH_WIDTH]]>,
    /// Stage 1 3-row ring `[freq * 3 + slot]` (`9` padded rows each).
    s1_a: Box<[[f32; PAD_WIDTH]]>,
    s1_b: Box<[[f32; PAD_WIDTH]]>,
    s1_n2: Box<[[f32; PAD_WIDTH]]>,
    s1_na: Box<[[f32; PAD_WIDTH]]>,
    s1_nb: Box<[[f32; PAD_WIDTH]]>,
    /// Downward edge 2-row ring `[(slot * 3 + freq) * 3 + dir]` (`18` padded rows each).
    down_w: Box<[[f32; PAD_WIDTH]]>,
    down_d: Box<[[f32; PAD_WIDTH]]>,
    east_w: Box<[[f32; PAD_WIDTH]]>,
    east_d: Box<[[f32; PAD_WIDTH]]>,
    /// Filter 1 single-row output `[freq]` (`3` rows).
    f1_a: Box<[[f32; DEPTH_WIDTH]]>,
    f1_b: Box<[[f32; DEPTH_WIDTH]]>,
    f1_edge: Box<[[u8; DEPTH_WIDTH]]>,
    /// Stage 2 3-row ring `[slot]` (`3` rows).
    s2_raw: Box<[[f32; PAD_WIDTH]]>,
    s2_gated: Box<[[f32; PAD_WIDTH]]>,
    s2_ir: Box<[[f32; PAD_WIDTH]]>,
    s2_edge: Box<[[u8; DEPTH_WIDTH]]>,
}

static ZERO_DEPTH_ROW: [f32; DEPTH_WIDTH] = [0.0_f32; DEPTH_WIDTH];

#[inline(always)]
#[allow(clippy::inline_always)]
fn pad_active_row(row: &[f32; PAD_WIDTH]) -> &[f32; DEPTH_WIDTH] {
    row[1..=DEPTH_WIDTH].try_into().unwrap_or(&ZERO_DEPTH_ROW)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn flipped_row_mut(
    buf_rev: &mut [f32],
    y: usize,
    y0: usize,
    y1: usize,
) -> Option<&mut [f32; DEPTH_WIDTH]> {
    if y >= y0 && y < y1 {
        let off = (y1 - 1 - y) * DEPTH_WIDTH;
        (&mut buf_rev[off..off + DEPTH_WIDTH]).try_into().ok()
    } else {
        None
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn pending_ring_rows(
    y_in: usize,
    in_start: usize,
    out_start: usize,
    out_end: usize,
) -> ([usize; 2], usize) {
    let mut pending = [0_usize; 2];
    let mut n_pending = 0_usize;
    if y_in == 0 && out_start == 0 {
        pending[n_pending] = 0;
        n_pending += 1;
    }
    if y_in >= in_start + 2 {
        let y_out = y_in - 1;
        if y_out >= out_start && y_out < out_end {
            pending[n_pending] = y_out;
            n_pending += 1;
        }
    }
    if y_in == DEPTH_HEIGHT - 1 && out_end == DEPTH_HEIGHT {
        pending[n_pending] = DEPTH_HEIGHT - 1;
        n_pending += 1;
    }
    (pending, n_pending)
}

impl FusedBandScratch {
    pub(super) fn new() -> Self {
        Self {
            m_rows: vec![[0.0_f32; DEPTH_WIDTH]; 3].into_boxed_slice(),
            s1_a: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_b: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_n2: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_na: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            s1_nb: vec![[0.0_f32; PAD_WIDTH]; 9].into_boxed_slice(),
            down_w: vec![[0.0_f32; PAD_WIDTH]; 18].into_boxed_slice(),
            down_d: vec![[0.0_f32; PAD_WIDTH]; 18].into_boxed_slice(),
            east_w: vec![[0.0_f32; PAD_WIDTH]; 1].into_boxed_slice(),
            east_d: vec![[0.0_f32; PAD_WIDTH]; 1].into_boxed_slice(),
            f1_a: vec![[0.0_f32; DEPTH_WIDTH]; 3].into_boxed_slice(),
            f1_b: vec![[0.0_f32; DEPTH_WIDTH]; 3].into_boxed_slice(),
            f1_edge: vec![[1_u8; DEPTH_WIDTH]; 1].into_boxed_slice(),
            s2_raw: vec![[0.0_f32; PAD_WIDTH]; 3].into_boxed_slice(),
            s2_gated: vec![[0.0_f32; PAD_WIDTH]; 3].into_boxed_slice(),
            s2_ir: vec![[0.0_f32; PAD_WIDTH]; 3].into_boxed_slice(),
            s2_edge: vec![[1_u8; DEPTH_WIDTH]; 3].into_boxed_slice(),
        }
    }
}

/// Zero-cost trait for streaming Stage 1 (+ optional Filter 1) rows into downstream consumers (such
/// as KDE Stage 2) while guaranteeing `#[inline(always)]` target-feature propagation under `pulp`.
pub(crate) trait Stage1RowSink<B> {
    fn on_row<const USE_FMA: bool>(
        &self,
        state: &mut B,
        local_y: usize,
        y: usize,
        planes: [&[f32; DEPTH_WIDTH]; 6],
    );
}

pub(super) struct FusedBand<'a> {
    pub(super) y0: usize,
    pub(super) y1: usize,
    pub(super) ir_out_rev: &'a mut [f32],
    pub(super) depth_out_rev: &'a mut [f32],
    pub(super) scratch: &'a mut FusedBandScratch,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_stream_stage1_filter1<B, S>(
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    z_table: &[f32],
    trig_aosoa: &[f32],
    params: &DepthProcessorParams,
    bilateral: bool,
    ir_out: &mut [f32],
    worker_scratch: &mut [FusedBandScratch],
    n_workers: usize,
    bands: &[(usize, usize); MAX_TOF_WORKERS],
    band_states: &mut [Option<B>; MAX_TOF_WORKERS],
    sink: &S,
) where
    B: Send,
    S: Stage1RowSink<B> + Sync,
{
    type StreamBandWork<'a, B> = (usize, usize, &'a mut [f32], &'a mut FusedBandScratch, B);

    struct StreamBandTask<'a, B, S, const USE_FMA: bool> {
        y0: usize,
        y1: usize,
        packet: &'a [u8],
        lut_f32: &'a [f32; DEPTH_LUT_SIZE],
        z_table: &'a [f32],
        trig_aosoa: &'a [f32],
        params: &'a DepthProcessorParams,
        bilateral: bool,
        ir_rev: &'a mut [f32],
        scratch: &'a mut FusedBandScratch,
        state: &'a mut B,
        sink: &'a S,
    }

    impl<B, S: Stage1RowSink<B>, const USE_FMA: bool> pulp::WithSimd
        for StreamBandTask<'_, B, S, USE_FMA>
    {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, simd: Simd) {
            stream_stage1_filter1_band::<Simd, USE_FMA, B, S>(
                simd,
                self.y0,
                self.y1,
                self.packet,
                self.lut_f32,
                self.z_table,
                self.trig_aosoa,
                self.params,
                self.bilateral,
                self.ir_rev,
                self.scratch,
                self.state,
                self.sink,
            );
        }
    }

    let mut rem_ir = ir_out;
    let mut work: [Option<StreamBandWork<'_, B>>; MAX_TOF_WORKERS] =
        [const { None }; MAX_TOF_WORKERS];

    for (((slot, scratch), state_slot), &(y0, y1)) in work
        .iter_mut()
        .zip(worker_scratch.iter_mut())
        .zip(band_states.iter_mut())
        .zip(bands.iter().take(n_workers))
    {
        let count = (y1 - y0) * DEPTH_WIDTH;
        let split_ir = rem_ir.len() - count;
        let (head_ir, bir) = rem_ir.split_at_mut(split_ir);
        rem_ir = head_ir;
        if let Some(st) = state_slot.take() {
            *slot = Some((y0, y1, bir, scratch, st));
        }
    }

    let arch = pulp::Arch::new();
    let has_fma = arch_has_fma(arch);
    pool::run_parallel_mut(&mut work[..n_workers], |slot| {
        if let Some((y0, y1, ir_rev, scratch, state)) = slot.as_mut() {
            let y0 = *y0;
            let y1 = *y1;
            if has_fma {
                arch.dispatch(StreamBandTask::<B, S, true> {
                    y0,
                    y1,
                    packet,
                    lut_f32,
                    z_table,
                    trig_aosoa,
                    params,
                    bilateral,
                    ir_rev,
                    scratch,
                    state,
                    sink,
                });
            } else {
                arch.dispatch(StreamBandTask::<B, S, false> {
                    y0,
                    y1,
                    packet,
                    lut_f32,
                    z_table,
                    trig_aosoa,
                    params,
                    bilateral,
                    ir_rev,
                    scratch,
                    state,
                    sink,
                });
            }
        }
    });
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn dispatch_fused_bands(
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    x_table: &[f32],
    z_table: &[f32],
    trig_aosoa: &[f32],
    params: &DepthProcessorParams,
    bilateral: bool,
    edge_aware: bool,
    ir_out: &mut [f32],
    depth_out: &mut [f32],
    worker_scratch: &mut [FusedBandScratch],
) {
    struct FusedBandTask<
        'a,
        'b,
        const USE_FMA: bool,
        const BILATERAL: bool,
        const PRE_SCALE_W: bool,
    > {
        band: &'a mut FusedBand<'b>,
        packet: &'a [u8],
        lut_f32: &'a [f32; DEPTH_LUT_SIZE],
        x_table: &'a [f32],
        z_table: &'a [f32],
        trig_aosoa: &'a [f32],
        params: &'a DepthProcessorParams,
        edge_aware: bool,
    }

    impl<const USE_FMA: bool, const BILATERAL: bool, const PRE_SCALE_W: bool> pulp::WithSimd
        for FusedBandTask<'_, '_, USE_FMA, BILATERAL, PRE_SCALE_W>
    {
        type Output = ();

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn with_simd<Simd: pulp::Simd>(self, simd: Simd) {
            let conf_clamp = Stage2ConfClamp::from_params(self.params);
            if BILATERAL {
                run_fused_band_bilateral::<Simd, USE_FMA, PRE_SCALE_W>(
                    simd,
                    self.band,
                    self.packet,
                    self.lut_f32,
                    self.x_table,
                    self.z_table,
                    self.trig_aosoa,
                    self.params,
                    conf_clamp,
                    self.edge_aware,
                );
            } else {
                run_fused_band_no_bilateral::<Simd, USE_FMA>(
                    simd,
                    self.band,
                    self.packet,
                    self.lut_f32,
                    self.x_table,
                    self.z_table,
                    self.trig_aosoa,
                    self.params,
                    conf_clamp,
                    self.edge_aware,
                );
            }
        }
    }

    let n_workers = worker_count();
    let bands = build_row_bands(n_workers);
    let sym_g = is_sym_gauss(&params.gaussian_kernel);

    let mut rem_ir = ir_out;
    let mut rem_depth = depth_out;
    let mut work: [Option<FusedBand<'_>>; MAX_TOF_WORKERS] = [const { None }; MAX_TOF_WORKERS];

    for ((slot, scratch), &(y0, y1)) in work
        .iter_mut()
        .zip(worker_scratch.iter_mut())
        .zip(bands.iter().take(n_workers))
    {
        let count = (y1 - y0) * DEPTH_WIDTH;
        let split_ir = rem_ir.len() - count;
        let (head_ir, bir) = rem_ir.split_at_mut(split_ir);
        rem_ir = head_ir;
        let split_d = rem_depth.len() - count;
        let (head_d, bd) = rem_depth.split_at_mut(split_d);
        rem_depth = head_d;
        *slot = Some(FusedBand {
            y0,
            y1,
            ir_out_rev: bir,
            depth_out_rev: bd,
            scratch,
        });
    }

    let arch = pulp::Arch::new();
    let has_fma = arch_has_fma(arch);
    pool::run_parallel_mut(&mut work[..n_workers], |slot| {
        if let Some(band) = slot.as_mut() {
            match (has_fma, bilateral, sym_g) {
                (true, true, true) => arch.dispatch(FusedBandTask::<true, true, true> {
                    band,
                    packet,
                    lut_f32,
                    x_table,
                    z_table,
                    trig_aosoa,
                    params,
                    edge_aware,
                }),
                (true, true, false) => arch.dispatch(FusedBandTask::<true, true, false> {
                    band,
                    packet,
                    lut_f32,
                    x_table,
                    z_table,
                    trig_aosoa,
                    params,
                    edge_aware,
                }),
                (true, false, _) => arch.dispatch(FusedBandTask::<true, false, false> {
                    band,
                    packet,
                    lut_f32,
                    x_table,
                    z_table,
                    trig_aosoa,
                    params,
                    edge_aware,
                }),
                (false, true, true) => arch.dispatch(FusedBandTask::<false, true, true> {
                    band,
                    packet,
                    lut_f32,
                    x_table,
                    z_table,
                    trig_aosoa,
                    params,
                    edge_aware,
                }),
                (false, true, false) => arch.dispatch(FusedBandTask::<false, true, false> {
                    band,
                    packet,
                    lut_f32,
                    x_table,
                    z_table,
                    trig_aosoa,
                    params,
                    edge_aware,
                }),
                (false, false, _) => arch.dispatch(FusedBandTask::<false, false, false> {
                    band,
                    packet,
                    lut_f32,
                    x_table,
                    z_table,
                    trig_aosoa,
                    params,
                    edge_aware,
                }),
            }
        }
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::inline_always)]
fn stage1_row_into_slot<S: pulp::Simd, const WITH_NORM: bool>(
    simd: S,
    y: usize,
    slot: usize,
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    z_table: &[f32],
    trig_aosoa: &[f32],
    frq_mult: [f32; 3],
    ab_mult: f32,
    scale_ir: f32,
    scratch: &mut FusedBandScratch,
    ir_dst: Option<&mut [f32; DEPTH_WIDTH]>,
) {
    let src_row = if y < 212 { y + 212 } else { 423 - y };
    let r_off = src_row * DEPTH_SUBFRAME_ROW_BYTES;
    let px_off = y * DEPTH_WIDTH;
    let z_row: &[f32; DEPTH_WIDTH] = z_table[px_off..px_off + DEPTH_WIDTH]
        .try_into()
        .unwrap_or(&[0.0; DEPTH_WIDTH]);

    let (m0_slice, m_rest) = scratch.m_rows.split_at_mut(1);
    let (m1_slice, m2_slice) = m_rest.split_at_mut(1);
    let m0 = &mut m0_slice[0];
    let m1 = &mut m1_slice[0];
    let m2 = &mut m2_slice[0];

    let trig_row_base = y * TRIG_AOSOA_ROW_STRIDE;
    let freq_stride = TRIG_CHUNKS_PER_ROW * 6 * TRIG_CHUNK_LANES;

    let mut ir_acc = [0.0_f32; DEPTH_WIDTH];
    for (f, &fm) in frq_mult.iter().enumerate() {
        let sf = f * 3;
        let p0_start = sf * DEPTH_SUBFRAME_BYTES + r_off;
        let p1_start = (sf + 1) * DEPTH_SUBFRAME_BYTES + r_off;
        let p2_start = (sf + 2) * DEPTH_SUBFRAME_BYTES + r_off;
        let r0: &[u8; DEPTH_SUBFRAME_ROW_BYTES] = packet
            [p0_start..p0_start + DEPTH_SUBFRAME_ROW_BYTES]
            .try_into()
            .unwrap_or(&[0; DEPTH_SUBFRAME_ROW_BYTES]);
        let r1: &[u8; DEPTH_SUBFRAME_ROW_BYTES] = packet
            [p1_start..p1_start + DEPTH_SUBFRAME_ROW_BYTES]
            .try_into()
            .unwrap_or(&[0; DEPTH_SUBFRAME_ROW_BYTES]);
        let r2: &[u8; DEPTH_SUBFRAME_ROW_BYTES] = packet
            [p2_start..p2_start + DEPTH_SUBFRAME_ROW_BYTES]
            .try_into()
            .unwrap_or(&[0; DEPTH_SUBFRAME_ROW_BYTES]);

        unpack_subframe_row_lut_f32(r0, lut_f32, m0);
        unpack_subframe_row_lut_f32(r1, lut_f32, m1);
        unpack_subframe_row_lut_f32(r2, lut_f32, m2);

        let tf_start = trig_row_base + f * freq_stride;
        let trig_freq_row = &trig_aosoa[tf_start..tf_start + freq_stride];

        let ring_idx = f * 3 + slot;
        stage1_freq_row_aosoa::<S, WITH_NORM>(
            simd,
            trig_freq_row,
            z_row,
            m0,
            m1,
            m2,
            fm,
            ab_mult,
            &mut scratch.s1_a[ring_idx],
            &mut scratch.s1_b[ring_idx],
            &mut scratch.s1_n2[ring_idx],
            &mut scratch.s1_na[ring_idx],
            &mut scratch.s1_nb[ring_idx],
            &mut ir_acc,
        );
    }

    if let Some(dst) = ir_dst {
        let v_scale = simd.splat_f32s(scale_ir);
        let v_max = simd.splat_f32s(65_535.0_f32);
        let (src_v, _) = S::as_simd_f32s(&ir_acc);
        let (dst_v, _) = S::as_mut_simd_f32s(dst);
        for (d, &s) in dst_v.iter_mut().zip(src_v.iter()) {
            *d = simd_cpp_min(simd, simd.mul_f32s(s, v_scale), v_max);
        }
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn prime_down_edges_from_ring<S: pulp::Simd, const USE_FMA: bool, const PRE_SCALE_W: bool>(
    simd: S,
    prev_slot: usize,
    cur_slot: usize,
    down_slot: usize,
    base_threshold: f32,
    exp_scale: f32,
    g_down: [f32; 3],
    scratch: &mut FusedBandScratch,
) {
    let base_down = down_slot * 9;
    for f in 0..3 {
        let idx_prev = f * 3 + prev_slot;
        let idx_cur = f * 3 + cur_slot;
        let d_off = base_down + f * 3;
        let (dw0, rest_w) = scratch.down_w[d_off..d_off + 3].split_at_mut(1);
        let (dw1, dw2) = rest_w.split_at_mut(1);
        let (dd0, rest_d) = scratch.down_d[d_off..d_off + 3].split_at_mut(1);
        let (dd1, dd2) = rest_d.split_at_mut(1);
        compute_down_edges_padded::<S, USE_FMA, PRE_SCALE_W>(
            simd,
            &scratch.s1_n2[idx_prev],
            &scratch.s1_na[idx_prev],
            &scratch.s1_nb[idx_prev],
            &scratch.s1_n2[idx_cur],
            &scratch.s1_na[idx_cur],
            &scratch.s1_nb[idx_cur],
            base_threshold,
            exp_scale,
            g_down,
            &mut dw0[0],
            &mut dd0[0],
            &mut dw1[0],
            &mut dd1[0],
            &mut dw2[0],
            &mut dd2[0],
        );
    }
}

#[inline(always)]
#[allow(
    clippy::similar_names,
    clippy::inline_always,
    clippy::too_many_arguments
)]
fn run_filter1_row_from_ring<S: pulp::Simd, const USE_FMA: bool, const PRE_SCALE_W: bool>(
    simd: S,
    y: usize,
    params: &DepthProcessorParams,
    base_threshold: f32,
    exp_scale: f32,
    g_east: f32,
    g_down: [f32; 3],
    scratch: &mut FusedBandScratch,
) {
    let edge_row = &mut scratch.f1_edge[0];
    edge_row.fill(1);

    let slot_cur = y % 3;
    if y == 0 || y == DEPTH_HEIGHT - 1 {
        for f in 0..3 {
            let idx = f * 3 + slot_cur;
            scratch.f1_a[f].copy_from_slice(&scratch.s1_a[idx][1..=DEPTH_WIDTH]);
            scratch.f1_b[f].copy_from_slice(&scratch.s1_b[idx][1..=DEPTH_WIDTH]);
        }
        return;
    }

    let slot_prev = (y - 1) % 3;
    let slot_next = (y + 1) % 3;
    let cur_down_slot = y & 1;

    let (dw_a, dw_b) = scratch.down_w.split_at_mut(9);
    let (dd_a, dd_b) = scratch.down_d.split_at_mut(9);
    let (prev_dw, cur_dw) = if cur_down_slot == 1 {
        (&*dw_a, dw_b)
    } else {
        (&*dw_b, dw_a)
    };
    let (prev_dd, cur_dd) = if cur_down_slot == 1 {
        (&*dd_a, dd_b)
    } else {
        (&*dd_b, dd_a)
    };
    let east_w = &mut scratch.east_w[0];
    let east_d = &mut scratch.east_d[0];

    for f in 0..3 {
        let base_f = f * 3;
        let ip = base_f + slot_prev;
        let ic = base_f + slot_cur;
        let inx = base_f + slot_next;

        let (cw0, rest_w) = cur_dw[base_f..base_f + 3].split_at_mut(1);
        let (cw1, cw2) = rest_w.split_at_mut(1);
        let (cd0, rest_d) = cur_dd[base_f..base_f + 3].split_at_mut(1);
        let (cd1, cd2) = rest_d.split_at_mut(1);

        compute_forward_edges_padded::<S, USE_FMA, PRE_SCALE_W>(
            simd,
            &scratch.s1_n2[ic],
            &scratch.s1_na[ic],
            &scratch.s1_nb[ic],
            &scratch.s1_n2[inx],
            &scratch.s1_na[inx],
            &scratch.s1_nb[inx],
            base_threshold,
            exp_scale,
            g_east,
            g_down,
            east_w,
            east_d,
            &mut cw0[0],
            &mut cd0[0],
            &mut cw1[0],
            &mut cd1[0],
            &mut cw2[0],
            &mut cd2[0],
        );

        bilateral_freq_row_padded::<S, PRE_SCALE_W>(
            simd,
            [&scratch.s1_a[ip], &scratch.s1_a[ic], &scratch.s1_a[inx]],
            [&scratch.s1_b[ip], &scratch.s1_b[ic], &scratch.s1_b[inx]],
            [&scratch.s1_n2[ip], &scratch.s1_n2[ic], &scratch.s1_n2[inx]],
            &prev_dw[base_f],
            &prev_dd[base_f],
            &prev_dw[base_f + 1],
            &prev_dd[base_f + 1],
            &prev_dw[base_f + 2],
            &prev_dd[base_f + 2],
            east_w,
            east_d,
            &cw0[0],
            &cd0[0],
            &cw1[0],
            &cd1[0],
            &cw2[0],
            &cd2[0],
            base_threshold,
            params.joint_bilateral_max_edge,
            &params.gaussian_kernel,
            &mut scratch.f1_a[f],
            &mut scratch.f1_b[f],
            edge_row,
        );
    }

    edge_row[0] = 1;
    edge_row[DEPTH_WIDTH - 1] = 1;
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::inline_always
)]
#[inline(always)]
fn stream_stage1_filter1_band<Simd: pulp::Simd, const USE_FMA: bool, B, S: Stage1RowSink<B>>(
    simd: Simd,
    y0: usize,
    y1: usize,
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    z_table: &[f32],
    trig_aosoa: &[f32],
    params: &DepthProcessorParams,
    bilateral: bool,
    ir_out_rev: &mut [f32],
    scratch: &mut FusedBandScratch,
    state: &mut B,
    sink: &S,
) {
    let frq_mult = params.ab_multiplier_per_frq;
    let ab_mult = params.ab_multiplier;
    let scale_ir = 0.333_333_3_f32 * params.ab_output_multiplier;

    if !bilateral {
        for y in y0..y1 {
            let ir_dst = flipped_row_mut(ir_out_rev, y, y0, y1);
            stage1_row_into_slot::<Simd, false>(
                simd, y, 0, packet, lut_f32, z_table, trig_aosoa, frq_mult, ab_mult, scale_ir,
                scratch, ir_dst,
            );
            let planes: [&[f32; DEPTH_WIDTH]; 6] = [
                pad_active_row(&scratch.s1_a[0]),
                pad_active_row(&scratch.s1_b[0]),
                pad_active_row(&scratch.s1_a[3]),
                pad_active_row(&scratch.s1_b[3]),
                pad_active_row(&scratch.s1_a[6]),
                pad_active_row(&scratch.s1_b[6]),
            ];
            sink.on_row::<USE_FMA>(state, y - y0, y, planes);
        }
        return;
    }

    let base_threshold = (params.joint_bilateral_ab_threshold
        * params.joint_bilateral_ab_threshold)
        / (params.ab_multiplier * params.ab_multiplier);
    let exp_scale = -CPP_BILATERAL_LOG2_E * params.joint_bilateral_exp;
    let g = &params.gaussian_kernel;
    let g_east = g[3];
    let g_down = [g[2], g[1], g[0]];
    let sym_g = is_sym_gauss(g);

    let s1_start = y0.saturating_sub(1);
    let s1_end = (y1 + 1).min(DEPTH_HEIGHT);

    for y_s1 in s1_start..s1_end {
        let ir_dst = flipped_row_mut(ir_out_rev, y_s1, y0, y1);
        stage1_row_into_slot::<Simd, true>(
            simd,
            y_s1,
            y_s1 % 3,
            packet,
            lut_f32,
            z_table,
            trig_aosoa,
            frq_mult,
            ab_mult,
            scale_ir,
            scratch,
            ir_dst,
        );

        if y_s1 == s1_start + 1 {
            if sym_g {
                prime_down_edges_from_ring::<Simd, USE_FMA, true>(
                    simd,
                    s1_start % 3,
                    y_s1 % 3,
                    s1_start & 1,
                    base_threshold,
                    exp_scale,
                    g_down,
                    scratch,
                );
            } else {
                prime_down_edges_from_ring::<Simd, USE_FMA, false>(
                    simd,
                    s1_start % 3,
                    y_s1 % 3,
                    s1_start & 1,
                    base_threshold,
                    exp_scale,
                    [1.0; 3],
                    scratch,
                );
            }
        }

        let (pending, n_pending) = pending_ring_rows(y_s1, s1_start, y0, y1);
        for &y_f1 in &pending[..n_pending] {
            if sym_g {
                run_filter1_row_from_ring::<Simd, USE_FMA, true>(
                    simd,
                    y_f1,
                    params,
                    base_threshold,
                    exp_scale,
                    g_east,
                    g_down,
                    scratch,
                );
            } else {
                run_filter1_row_from_ring::<Simd, USE_FMA, false>(
                    simd,
                    y_f1,
                    params,
                    base_threshold,
                    exp_scale,
                    1.0,
                    [1.0; 3],
                    scratch,
                );
            }
            let planes = [
                &scratch.f1_a[0],
                &scratch.f1_b[0],
                &scratch.f1_a[1],
                &scratch.f1_b[1],
                &scratch.f1_a[2],
                &scratch.f1_b[2],
            ];
            sink.on_row::<USE_FMA>(state, y_f1 - y0, y_f1, planes);
        }
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::inline_always
)]
fn emit_stage2_and_maybe_filter2<
    S: pulp::Simd,
    const PRECOMPUTED_AMP: bool,
    const USE_FMA: bool,
>(
    simd: S,
    y_s2: usize,
    y0: usize,
    y1: usize,
    in_planes: [&[f32; DEPTH_WIDTH]; 6],
    in_amps: [&[f32; DEPTH_WIDTH]; 3],
    edge_in: &[u8; DEPTH_WIDTH],
    x_table: &[f32],
    z_table: &[f32],
    params: &DepthProcessorParams,
    conf_clamp: Stage2ConfClamp,
    edge_aware: bool,
    scratch_s2_raw: &mut [[f32; PAD_WIDTH]],
    scratch_s2_gated: &mut [[f32; PAD_WIDTH]],
    scratch_s2_ir: &mut [[f32; PAD_WIDTH]],
    scratch_s2_edge: &mut [[u8; DEPTH_WIDTH]],
    depth_out_rev: &mut [f32],
) {
    let px_off = y_s2 * DEPTH_WIDTH;
    let x_row: &[f32; DEPTH_WIDTH] = x_table[px_off..px_off + DEPTH_WIDTH]
        .try_into()
        .unwrap_or(&[0.0; DEPTH_WIDTH]);
    let z_row: &[f32; DEPTH_WIDTH] = z_table[px_off..px_off + DEPTH_WIDTH]
        .try_into()
        .unwrap_or(&[0.0; DEPTH_WIDTH]);

    if !edge_aware {
        let d_dst_off = (y1 - 1 - y_s2) * DEPTH_WIDTH;
        let mut dummy_g = [0.0_f32; 0];
        let mut dummy_ir = [0.0_f32; 0];
        stage2_row_padded::<S, false, PRECOMPUTED_AMP, USE_FMA>(
            simd,
            in_planes,
            in_amps,
            x_row,
            z_row,
            edge_in,
            params,
            conf_clamp,
            &mut depth_out_rev[d_dst_off..d_dst_off + DEPTH_WIDTH],
            &mut dummy_g,
            &mut dummy_ir,
        );
        return;
    }

    let s2_slot = y_s2 % 3;
    scratch_s2_edge[s2_slot].copy_from_slice(edge_in);
    stage2_row_padded::<S, true, PRECOMPUTED_AMP, USE_FMA>(
        simd,
        in_planes,
        in_amps,
        x_row,
        z_row,
        edge_in,
        params,
        conf_clamp,
        &mut scratch_s2_raw[s2_slot],
        &mut scratch_s2_gated[s2_slot],
        &mut scratch_s2_ir[s2_slot],
    );

    let mut pending_f2 = [(0_usize, 0_usize, 0_usize, 0_usize); 2];
    let mut n_pending = 0_usize;
    if y_s2 == 0 && y0 == 0 {
        pending_f2[n_pending] = (0, 0, 0, 0);
        n_pending += 1;
    }
    if y_s2 >= 2 {
        let y_f2 = y_s2 - 1;
        if y_f2 >= y0 && y_f2 < y1 {
            pending_f2[n_pending] = (y_f2, (y_f2 - 1) % 3, y_f2 % 3, (y_f2 + 1) % 3);
            n_pending += 1;
        }
    }
    if y_s2 == DEPTH_HEIGHT - 1 && y1 == DEPTH_HEIGHT {
        let y_last = DEPTH_HEIGHT - 1;
        let sl = y_last % 3;
        pending_f2[n_pending] = (y_last, sl, sl, sl);
        n_pending += 1;
    }
    for &(y_f2, sp, sc, sn) in &pending_f2[..n_pending] {
        let d_dst_off = (y1 - 1 - y_f2) * DEPTH_WIDTH;
        if let Ok(d_dst) = (&mut depth_out_rev[d_dst_off..d_dst_off + DEPTH_WIDTH]).try_into() {
            filter2_row_padded::<S>(
                simd,
                y_f2,
                &scratch_s2_raw[sc],
                [
                    &scratch_s2_gated[sp],
                    &scratch_s2_gated[sc],
                    &scratch_s2_gated[sn],
                ],
                [&scratch_s2_ir[sp], &scratch_s2_ir[sc], &scratch_s2_ir[sn]],
                &scratch_s2_edge[sc],
                params,
                d_dst,
            );
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::inline_always)]
fn run_filter1_and_stage2_row<S: pulp::Simd, const USE_FMA: bool, const PRE_SCALE_W: bool>(
    simd: S,
    y_s2: usize,
    y0: usize,
    y1: usize,
    params: &DepthProcessorParams,
    conf_clamp: Stage2ConfClamp,
    base_threshold: f32,
    exp_scale: f32,
    g_east: f32,
    g_down: [f32; 3],
    x_table: &[f32],
    z_table: &[f32],
    edge_aware: bool,
    dummy_amps: [&[f32; DEPTH_WIDTH]; 3],
    band: &mut FusedBand<'_>,
) {
    run_filter1_row_from_ring::<S, USE_FMA, PRE_SCALE_W>(
        simd,
        y_s2,
        params,
        base_threshold,
        exp_scale,
        g_east,
        g_down,
        band.scratch,
    );
    let s = &mut *band.scratch;
    let in_planes = [
        &s.f1_a[0], &s.f1_b[0], &s.f1_a[1], &s.f1_b[1], &s.f1_a[2], &s.f1_b[2],
    ];
    let edge_in = &s.f1_edge[0];
    emit_stage2_and_maybe_filter2::<S, false, USE_FMA>(
        simd,
        y_s2,
        y0,
        y1,
        in_planes,
        dummy_amps,
        edge_in,
        x_table,
        z_table,
        params,
        conf_clamp,
        edge_aware,
        &mut s.s2_raw,
        &mut s.s2_gated,
        &mut s.s2_ir,
        &mut s.s2_edge,
        band.depth_out_rev,
    );
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::inline_always
)]
#[inline(always)]
fn run_fused_band_bilateral<S: pulp::Simd, const USE_FMA: bool, const PRE_SCALE_W: bool>(
    simd: S,
    band: &mut FusedBand<'_>,
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    x_table: &[f32],
    z_table: &[f32],
    trig_aosoa: &[f32],
    params: &DepthProcessorParams,
    conf_clamp: Stage2ConfClamp,
    edge_aware: bool,
) {
    let frq_mult = params.ab_multiplier_per_frq;
    let ab_mult = params.ab_multiplier;
    let scale_ir = 0.333_333_3_f32 * params.ab_output_multiplier;
    let y0 = band.y0;
    let y1 = band.y1;

    let s2_start = if edge_aware { y0.saturating_sub(1) } else { y0 };
    let s2_end = if edge_aware {
        (y1 + 1).min(DEPTH_HEIGHT)
    } else {
        y1
    };

    let base_threshold = (params.joint_bilateral_ab_threshold
        * params.joint_bilateral_ab_threshold)
        / (params.ab_multiplier * params.ab_multiplier);
    let exp_scale = -CPP_BILATERAL_LOG2_E * params.joint_bilateral_exp;
    let g = &params.gaussian_kernel;
    let g_east = if PRE_SCALE_W { g[3] } else { 1.0_f32 };
    let g_down = if PRE_SCALE_W {
        [g[2], g[1], g[0]]
    } else {
        [1.0_f32; 3]
    };

    let s1_start = s2_start.saturating_sub(1);
    let s1_end = (s2_end + 1).min(DEPTH_HEIGHT);
    let dummy_amps = [&ZERO_DEPTH_ROW; 3];

    for y_s1 in s1_start..s1_end {
        let ir_dst = flipped_row_mut(band.ir_out_rev, y_s1, y0, y1);
        stage1_row_into_slot::<S, true>(
            simd,
            y_s1,
            y_s1 % 3,
            packet,
            lut_f32,
            z_table,
            trig_aosoa,
            frq_mult,
            ab_mult,
            scale_ir,
            band.scratch,
            ir_dst,
        );

        if y_s1 == s1_start + 1 {
            prime_down_edges_from_ring::<S, USE_FMA, PRE_SCALE_W>(
                simd,
                s1_start % 3,
                y_s1 % 3,
                s1_start & 1,
                base_threshold,
                exp_scale,
                g_down,
                band.scratch,
            );
        }

        let (pending, n_pending) = pending_ring_rows(y_s1, s1_start, s2_start, s2_end);
        for &y_s2 in &pending[..n_pending] {
            run_filter1_and_stage2_row::<S, USE_FMA, PRE_SCALE_W>(
                simd,
                y_s2,
                y0,
                y1,
                params,
                conf_clamp,
                base_threshold,
                exp_scale,
                g_east,
                g_down,
                x_table,
                z_table,
                edge_aware,
                dummy_amps,
                band,
            );
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::inline_always
)]
#[inline(always)]
fn run_fused_band_no_bilateral<S: pulp::Simd, const USE_FMA: bool>(
    simd: S,
    band: &mut FusedBand<'_>,
    packet: &[u8],
    lut_f32: &[f32; DEPTH_LUT_SIZE],
    x_table: &[f32],
    z_table: &[f32],
    trig_aosoa: &[f32],
    params: &DepthProcessorParams,
    conf_clamp: Stage2ConfClamp,
    edge_aware: bool,
) {
    let frq_mult = params.ab_multiplier_per_frq;
    let ab_mult = params.ab_multiplier;
    let scale_ir = 0.333_333_3_f32 * params.ab_output_multiplier;
    let y0 = band.y0;
    let y1 = band.y1;
    let s2_start = if edge_aware { y0.saturating_sub(1) } else { y0 };
    let s2_end = if edge_aware {
        (y1 + 1).min(DEPTH_HEIGHT)
    } else {
        y1
    };
    let all_ones = [1_u8; DEPTH_WIDTH];
    for y_s2 in s2_start..s2_end {
        let ir_dst = flipped_row_mut(band.ir_out_rev, y_s2, y0, y1);
        stage1_row_into_slot::<S, false>(
            simd,
            y_s2,
            0,
            packet,
            lut_f32,
            z_table,
            trig_aosoa,
            frq_mult,
            ab_mult,
            scale_ir,
            band.scratch,
            ir_dst,
        );
        let s = &mut *band.scratch;
        let in_planes: [&[f32; DEPTH_WIDTH]; 6] = [
            pad_active_row(&s.s1_a[0]),
            pad_active_row(&s.s1_b[0]),
            pad_active_row(&s.s1_a[3]),
            pad_active_row(&s.s1_b[3]),
            pad_active_row(&s.s1_a[6]),
            pad_active_row(&s.s1_b[6]),
        ];
        let in_amps: [&[f32; DEPTH_WIDTH]; 3] = [
            pad_active_row(&s.s1_n2[0]),
            pad_active_row(&s.s1_n2[3]),
            pad_active_row(&s.s1_n2[6]),
        ];
        emit_stage2_and_maybe_filter2::<S, true, USE_FMA>(
            simd,
            y_s2,
            y0,
            y1,
            in_planes,
            in_amps,
            &all_ones,
            x_table,
            z_table,
            params,
            conf_clamp,
            edge_aware,
            &mut s.s2_raw,
            &mut s.s2_gated,
            &mut s.s2_ir,
            &mut s.s2_edge,
            band.depth_out_rev,
        );
    }
}
