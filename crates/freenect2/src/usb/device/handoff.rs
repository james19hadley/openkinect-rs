use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::depth_packet_stream_parser::DepthPacketStreamParser;
use crate::rgb_packet_stream_parser::{RGB_STREAM_BUFFER_CAPACITY, RgbPacketStreamParser};
use crate::tof_cpu::DEPTH_PACKET_BYTES;

use super::PacketDropPolicy;
use super::processors::{DepthProcessorState, RgbProcessorState};

pub(super) trait HandoffBuffer: AsRef<[u8]> {
    fn alloc() -> Self;
    fn reset(&mut self);
    #[cfg(test)]
    fn write_from_slice(&mut self, src: &[u8]) -> bool;
}

impl HandoffBuffer for Box<[u8]> {
    fn alloc() -> Self {
        vec![0_u8; DEPTH_PACKET_BYTES].into_boxed_slice()
    }
    fn reset(&mut self) {}
    #[cfg(test)]
    fn write_from_slice(&mut self, src: &[u8]) -> bool {
        if src.len() != self.len() {
            return false;
        }
        self.copy_from_slice(src);
        true
    }
}

pub(super) struct RgbHandoffBuf {
    pub(super) buf: Box<[u8]>,
    range: Range<usize>,
}

impl RgbHandoffBuf {
    fn empty() -> Self {
        Self {
            buf: Box::new([]),
            range: 0..0,
        }
    }

    fn ensure_allocated(&mut self) {
        if self.buf.len() != RGB_STREAM_BUFFER_CAPACITY {
            self.buf = vec![0_u8; RGB_STREAM_BUFFER_CAPACITY].into_boxed_slice();
            self.range = 0..0;
        }
    }
}

impl AsRef<[u8]> for RgbHandoffBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.buf[self.range.clone()]
    }
}

impl HandoffBuffer for RgbHandoffBuf {
    fn alloc() -> Self {
        Self {
            buf: vec![0_u8; RGB_STREAM_BUFFER_CAPACITY].into_boxed_slice(),
            range: 0..0,
        }
    }
    fn reset(&mut self) {
        self.range = 0..0;
    }
    #[cfg(test)]
    fn write_from_slice(&mut self, src: &[u8]) -> bool {
        if src.len() > self.buf.len() {
            return false;
        }
        self.buf[..src.len()].copy_from_slice(src);
        self.range = 0..src.len();
        true
    }
}

struct PacketSlot<M, B> {
    stop: bool,
    has_packet: bool,
    meta: M,
    payload: B,
}

/// Zero-allocation 1-slot handoff from a USB callback thread to an async worker thread.
///
/// Defaults to [`PacketDropPolicy::OverwriteLatest`] (latest-frame mailbox in the dedicated
/// `slot.payload` buffer) and can optionally switch to legacy [`PacketDropPolicy::DropWhenBusy`].
pub(super) struct PacketHandoff<M, B> {
    has_callback: AtomicBool,
    worker_busy: AtomicBool,
    overwrite_latest: AtomicBool,
    slot: Mutex<PacketSlot<M, B>>,
    cv: Condvar,
}

impl<M: Copy + Default, B: HandoffBuffer> PacketHandoff<M, B> {
    pub(super) fn new() -> Self {
        Self::new_with_payload(B::alloc())
    }

    fn new_with_payload(payload: B) -> Self {
        Self {
            has_callback: AtomicBool::new(false),
            worker_busy: AtomicBool::new(false),
            overwrite_latest: AtomicBool::new(true),
            slot: Mutex::new(PacketSlot {
                stop: false,
                has_packet: false,
                meta: M::default(),
                payload,
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn has_callback(&self) -> bool {
        self.has_callback.load(Ordering::Acquire)
    }

    pub(super) fn is_ready(&self) -> bool {
        self.has_callback.load(Ordering::Acquire)
            && (self.overwrite_latest.load(Ordering::Acquire)
                || !self.worker_busy.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(super) fn is_busy(&self) -> bool {
        self.worker_busy.load(Ordering::Acquire)
    }

    pub(super) fn set_has_callback(&self, has: bool) {
        self.has_callback.store(has, Ordering::Release);
    }

    pub(super) fn drop_policy(&self) -> PacketDropPolicy {
        if self.overwrite_latest.load(Ordering::Acquire) {
            PacketDropPolicy::OverwriteLatest
        } else {
            PacketDropPolicy::DropWhenBusy
        }
    }

    pub(super) fn set_drop_policy(&self, policy: PacketDropPolicy) {
        self.overwrite_latest.store(
            policy == PacketDropPolicy::OverwriteLatest,
            Ordering::Release,
        );
    }

    pub(super) fn reset_for_start(&self) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        guard.stop = false;
        guard.has_packet = false;
        guard.payload.reset();
        self.worker_busy.store(false, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn submit(&self, meta: M, data: &[u8]) {
        let should_notify = {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.stop || !guard.payload.write_from_slice(data) {
                return;
            }
            let was_pending = guard.has_packet;
            guard.meta = meta;
            guard.has_packet = true;
            self.worker_busy.store(true, Ordering::Release);
            !was_pending
        };
        if should_notify {
            self.cv.notify_one();
        }
    }

    pub(super) fn request_stop(&self) {
        {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            guard.stop = true;
            guard.has_packet = false;
        }
        self.cv.notify_all();
    }

    pub(super) fn take_into(&self, work_buf: &mut B) -> Option<M> {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        while !guard.has_packet && !guard.stop {
            guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        if guard.stop {
            return None;
        }
        std::mem::swap(&mut guard.payload, work_buf);
        guard.has_packet = false;
        self.worker_busy.store(true, Ordering::Release);
        Some(guard.meta)
    }

    pub(super) fn mark_idle(&self) {
        self.worker_busy.store(false, Ordering::Release);
    }
}

pub(super) type DepthHandoff = PacketHandoff<(u32, u32), Box<[u8]>>;

impl DepthHandoff {
    /// Zero-copy `O(1)` buffer-swap handoff from `DepthPacketStreamParser` to the depth worker.
    ///
    /// Eliminates the `2.98 MiB` memcpy under `self.slot`'s mutex on every 30 FPS depth frame.
    pub(super) fn submit_swap(&self, meta: (u32, u32), parser_buf: &mut Box<[u8]>) {
        if parser_buf.len() != DEPTH_PACKET_BYTES {
            return;
        }
        let should_notify = {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.stop || guard.payload.len() != DEPTH_PACKET_BYTES {
                return;
            }
            let was_pending = guard.has_packet;
            std::mem::swap(&mut guard.payload, parser_buf);
            guard.meta = meta;
            guard.has_packet = true;
            self.worker_busy.store(true, Ordering::Release);
            !was_pending
        };
        if should_notify {
            self.cv.notify_one();
        }
    }
}

struct IdleGuard<'a, M: Copy + Default, B: HandoffBuffer>(&'a PacketHandoff<M, B>);

impl<M: Copy + Default, B: HandoffBuffer> Drop for IdleGuard<'_, M, B> {
    fn drop(&mut self) {
        self.0.mark_idle();
    }
}

pub(super) struct DepthStreamState {
    pub(super) parser: DepthPacketStreamParser,
    handoff: Arc<DepthHandoff>,
}

impl DepthStreamState {
    pub(super) fn new(handoff: Arc<DepthHandoff>) -> Self {
        Self {
            parser: DepthPacketStreamParser::new(),
            handoff,
        }
    }

    pub(super) fn on_data(&mut self, chunk: &[u8]) {
        let handoff = &self.handoff;
        self.parser.feed_with_ready_swap(
            chunk,
            || handoff.is_ready(),
            |sequence, timestamp, buf| {
                handoff.submit_swap((sequence, timestamp), buf);
            },
        );
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct RgbPacketMeta {
    pub(super) sequence: u32,
    pub(super) timestamp: u32,
    pub(super) exposure: f32,
    pub(super) gain: f32,
    pub(super) gamma: f32,
}

pub(super) type RgbHandoff = PacketHandoff<RgbPacketMeta, RgbHandoffBuf>;

impl RgbHandoff {
    pub(super) fn new_lazy() -> Self {
        Self::new_with_payload(RgbHandoffBuf::empty())
    }

    pub(super) fn ensure_allocated(&self) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        guard.payload.ensure_allocated();
    }

    /// Zero-copy `O(1)` buffer-swap handoff from `RgbPacketStreamParser` to the RGB worker.
    ///
    /// Swaps the `2 MiB` backing allocation in `O(1)` and transfers only `jpeg_range`, avoiding
    /// copying the JPEG payload under `self.slot`'s mutex.
    pub(super) fn submit_swap(
        &self,
        meta: RgbPacketMeta,
        parser_buf: &mut Box<[u8]>,
        jpeg_range: Range<usize>,
    ) {
        if parser_buf.len() != RGB_STREAM_BUFFER_CAPACITY
            || jpeg_range.start > jpeg_range.end
            || jpeg_range.end > parser_buf.len()
        {
            return;
        }
        let should_notify = {
            let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.stop || guard.payload.buf.len() != RGB_STREAM_BUFFER_CAPACITY {
                return;
            }
            let was_pending = guard.has_packet;
            std::mem::swap(&mut guard.payload.buf, parser_buf);
            guard.payload.range = jpeg_range;
            guard.meta = meta;
            guard.has_packet = true;
            self.worker_busy.store(true, Ordering::Release);
            !was_pending
        };
        if should_notify {
            self.cv.notify_one();
        }
    }
}

pub(super) struct RgbStreamState {
    pub(super) parser: RgbPacketStreamParser,
    handoff: Arc<RgbHandoff>,
}

impl RgbStreamState {
    pub(super) fn new(handoff: Arc<RgbHandoff>) -> Self {
        Self {
            parser: RgbPacketStreamParser::new(),
            handoff,
        }
    }

    pub(super) fn on_data(&mut self, chunk: &[u8]) {
        let handoff = &self.handoff;
        self.parser.feed_with_ready_swap(
            chunk,
            handoff.has_callback(),
            || handoff.is_ready(),
            |pkt| {
                handoff.submit_swap(
                    RgbPacketMeta {
                        sequence: pkt.sequence,
                        timestamp: pkt.timestamp,
                        exposure: pkt.exposure,
                        gain: pkt.gain,
                        gamma: pkt.gamma,
                    },
                    pkt.buf,
                    pkt.jpeg_range,
                );
            },
        );
    }
}

fn run_packet_worker<M: Copy + Default, B: HandoffBuffer, P>(
    handoff: &PacketHandoff<M, B>,
    proc_state: &Mutex<P>,
    errors: &AtomicU64,
    work_buf: &mut B,
    mut process: impl FnMut(&mut P, M, &[u8]) -> bool,
) {
    while let Some(meta) = handoff.take_into(work_buf) {
        let _idle = IdleGuard(handoff);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut guard = proc_state.lock().unwrap_or_else(PoisonError::into_inner);
            process(&mut guard, meta, work_buf.as_ref())
        }));
        if !matches!(res, Ok(true)) {
            errors.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(super) fn run_depth_worker(
    handoff: &DepthHandoff,
    proc_state: &Mutex<DepthProcessorState>,
    errors: &AtomicU64,
    work_buf: &mut Box<[u8]>,
) {
    run_packet_worker(
        handoff,
        proc_state,
        errors,
        work_buf,
        |s, (seq, ts), buf| s.process_packet(seq, ts, buf),
    );
}

pub(super) fn run_rgb_worker(
    handoff: &RgbHandoff,
    proc_state: &Mutex<RgbProcessorState>,
    errors: &AtomicU64,
    work_buf: &mut RgbHandoffBuf,
) {
    run_packet_worker(handoff, proc_state, errors, work_buf, |s, meta, buf| {
        s.process_packet(meta, buf)
    });
}
