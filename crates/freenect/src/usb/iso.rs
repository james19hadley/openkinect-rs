#![allow(unsafe_code)]

use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use rusb::{Context, Device, DeviceHandle, UsbContext, ffi};

use crate::error::{FreenectError, UsbError};

type PacketBatchCallback = Box<dyn FnMut(&[&[u8]]) + Send>;

const BATCH_STACK_CAP: usize = 32;

/// Heap-allocated byte buffer managed via raw pointer so moving its owner never retags
/// pointers previously handed to `libusb`, and leaking on drain failure never causes UAF.
struct PinnedBuffer {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `PinnedBuffer` uniquely owns its heap allocation of `len` bytes.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    fn new_zeroed(len: usize) -> Self {
        let boxed = vec![0_u8; len].into_boxed_slice();
        let raw = Box::into_raw(boxed);
        // SAFETY: `Box::into_raw` is always non-null (even for zero-length slices).
        let ptr = unsafe { NonNull::new_unchecked(raw.cast::<u8>()) };
        Self { ptr, len }
    }

    const fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len);
        // SAFETY: `self.ptr` and `self.len` came from `Box::into_raw` of a `Box<[u8]>`,
        // and `PinnedBuffer` is only dropped after all transfers referencing it have retired.
        unsafe {
            drop(Box::from_raw(slice_ptr));
        }
    }
}

struct IsoShared {
    dead: AtomicBool,
    device_dead: AtomicBool,
    ctx_dead: Weak<AtomicBool>,
    callback_panicked: AtomicBool,
    dead_xfers: AtomicUsize,
    pkts_per_xfer: usize,
    pkt_len: usize,
    /// Serializes `IsoStream::stop()` (`*dead = true` + `libusb_cancel_transfer`) against
    /// `iso_callback`'s `libusb_submit_transfer` resubmission so a transfer can never be
    /// submitted after cancellation has already run.
    submit_lock: Mutex<bool>,
    on_packets: Mutex<PacketBatchCallback>,
}

impl IsoShared {
    fn mark_device_dead(&self) {
        self.device_dead.store(true, Ordering::Release);
        if let Some(flag) = self.ctx_dead.upgrade() {
            flag.store(true, Ordering::Release);
        }
    }
}

/// Active asynchronous isochronous USB stream wrapping `libusb` transfers via `rusb::ffi`.
pub(crate) struct IsoStream {
    ctx: Context,
    handle: Option<Arc<DeviceHandle<Context>>>,
    shared: Option<Arc<IsoShared>>,
    ctx_dead: Option<Arc<AtomicBool>>,
    xfers: Vec<NonNull<ffi::libusb_transfer>>,
    buffer: Option<PinnedBuffer>,
}

// SAFETY: `IsoStream` transfers and buffers are only mutated/freed under `&mut self` (or `Drop`),
// and `IsoShared` uses atomics + `Mutex` for callback synchronization during `handle_events`.
unsafe impl Send for IsoStream {}

/// Query max isochronous packet size for `endpoint`, falling back to `default_size` on error.
pub(crate) fn max_iso_packet_size(
    device: &Device<Context>,
    endpoint: u8,
    default_size: usize,
) -> usize {
    // SAFETY: `device.as_raw()` returns a valid `libusb_device*` borrowed from `device`.
    let raw_size = unsafe { ffi::libusb_get_max_iso_packet_size(device.as_raw(), endpoint) };
    if raw_size <= 0 {
        default_size
    } else {
        #[allow(clippy::cast_sign_loss)]
        {
            raw_size as usize
        }
    }
}

fn libusb_code_to_freenect_error(code: c_int) -> FreenectError {
    match code {
        ffi::constants::LIBUSB_ERROR_NO_DEVICE => FreenectError::DeviceDisconnected,
        ffi::constants::LIBUSB_ERROR_IO => FreenectError::Usb(UsbError::Io),
        ffi::constants::LIBUSB_ERROR_INVALID_PARAM => FreenectError::Usb(UsbError::InvalidParam),
        ffi::constants::LIBUSB_ERROR_ACCESS => FreenectError::Usb(UsbError::Access),
        ffi::constants::LIBUSB_ERROR_NOT_FOUND => FreenectError::Usb(UsbError::NotFound),
        ffi::constants::LIBUSB_ERROR_BUSY => FreenectError::Usb(UsbError::Busy),
        ffi::constants::LIBUSB_ERROR_TIMEOUT => FreenectError::Usb(UsbError::Timeout),
        ffi::constants::LIBUSB_ERROR_OVERFLOW => FreenectError::Usb(UsbError::Overflow),
        ffi::constants::LIBUSB_ERROR_PIPE => FreenectError::Usb(UsbError::Pipe),
        ffi::constants::LIBUSB_ERROR_INTERRUPTED => FreenectError::Usb(UsbError::Interrupted),
        ffi::constants::LIBUSB_ERROR_NO_MEM => FreenectError::Usb(UsbError::NoMem),
        ffi::constants::LIBUSB_ERROR_NOT_SUPPORTED => FreenectError::Usb(UsbError::NotSupported),
        other => FreenectError::Usb(UsbError::Other(format!("libusb error {other}"))),
    }
}

impl IsoStream {
    pub(crate) fn start(
        ctx: Context,
        handle: Arc<DeviceHandle<Context>>,
        endpoint: u8,
        num_xfers: usize,
        pkts_per_xfer: usize,
        pkt_len: usize,
        on_packets: impl FnMut(&[&[u8]]) + Send + 'static,
    ) -> Result<Self, FreenectError> {
        if num_xfers == 0 || pkts_per_xfer == 0 || pkt_len == 0 {
            return Err(FreenectError::Usb(UsbError::InvalidParam));
        }

        let xfer_bytes = pkts_per_xfer
            .checked_mul(pkt_len)
            .ok_or(FreenectError::Usb(UsbError::InvalidParam))?;
        let total_buf_len = num_xfers
            .checked_mul(xfer_bytes)
            .ok_or(FreenectError::Usb(UsbError::InvalidParam))?;
        let pkts_i32 = i32::try_from(pkts_per_xfer)
            .map_err(|_| FreenectError::UnsupportedOperation("pkts_per_xfer overflow".into()))?;
        let xfer_len_i32 = i32::try_from(xfer_bytes)
            .map_err(|_| FreenectError::UnsupportedOperation("xfer_bytes overflow".into()))?;
        let pkt_len_u32 = u32::try_from(pkt_len)
            .map_err(|_| FreenectError::UnsupportedOperation("pkt_len overflow".into()))?;

        let buffer = PinnedBuffer::new_zeroed(total_buf_len);
        let buf_base = buffer.as_mut_ptr();
        let ctx_dead = Arc::new(AtomicBool::new(false));

        let shared = Arc::new(IsoShared {
            dead: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            ctx_dead: Arc::downgrade(&ctx_dead),
            callback_panicked: AtomicBool::new(false),
            dead_xfers: AtomicUsize::new(0),
            pkts_per_xfer,
            pkt_len,
            submit_lock: Mutex::new(false),
            on_packets: Mutex::new(Box::new(on_packets)),
        });

        let mut xfers = Vec::with_capacity(num_xfers);
        let user_data = Arc::as_ptr(&shared).cast::<c_void>().cast_mut();
        let mut last_err: Option<c_int> = None;
        let mut fatal_err: Option<c_int> = None;

        for i in 0..num_xfers {
            // SAFETY: `pkts_i32 > 0`; returns null on OOM.
            let raw_xfer = unsafe { ffi::libusb_alloc_transfer(pkts_i32) };
            let Some(xfer_nn) = NonNull::new(raw_xfer) else {
                last_err = Some(ffi::constants::LIBUSB_ERROR_NO_MEM);
                break;
            };

            // SAFETY: `buffer` spans `num_xfers * xfer_bytes`, and `i * xfer_bytes + xfer_bytes <= total_buf_len`.
            let buf_ptr = unsafe { buf_base.add(i * xfer_bytes) };

            // SAFETY: `xfer_nn` is freshly allocated with `pkts_i32` iso descriptors, `handle.as_raw()`
            // is kept alive by `Arc<DeviceHandle>` inside `IsoStream`, `buf_ptr` points into `PinnedBuffer`
            // kept alive until after `stop()` retires transfers (or leaked on drain failure), and
            // `user_data` points to `shared`.
            unsafe {
                ffi::libusb_fill_iso_transfer(
                    xfer_nn.as_ptr(),
                    handle.as_raw(),
                    endpoint,
                    buf_ptr,
                    xfer_len_i32,
                    pkts_i32,
                    iso_callback,
                    user_data,
                    0,
                );
                ffi::libusb_set_iso_packet_lengths(xfer_nn.as_ptr(), pkt_len_u32);
            }

            // SAFETY: `xfer_nn` is fully initialized above.
            let rc = unsafe { ffi::libusb_submit_transfer(xfer_nn.as_ptr()) };
            if rc == 0 {
                xfers.push(xfer_nn);
            } else {
                // SAFETY: Transfer was not queued into libusb, so freeing it immediately is sound.
                unsafe { ffi::libusb_free_transfer(xfer_nn.as_ptr()) };
                last_err = Some(rc);
                if rc != ffi::constants::LIBUSB_ERROR_NO_MEM {
                    fatal_err = Some(rc);
                    break;
                }
            }
        }

        let mut stream = Self {
            ctx,
            handle: Some(handle),
            shared: Some(shared),
            ctx_dead: Some(ctx_dead),
            xfers,
            buffer: Some(buffer),
        };

        if let Some(rc) = fatal_err {
            stream.stop();
            return Err(libusb_code_to_freenect_error(rc));
        }

        if stream.xfers.is_empty() {
            stream.ctx_dead = None;
            return Err(libusb_code_to_freenect_error(
                last_err.unwrap_or(ffi::constants::LIBUSB_ERROR_IO),
            ));
        }

        Ok(stream)
    }

    pub(crate) fn is_device_dead(&self) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|s| s.device_dead.load(Ordering::Acquire))
    }

    pub(crate) fn device_dead_weak(&self) -> Option<Weak<AtomicBool>> {
        self.ctx_dead.as_ref().map(Arc::downgrade)
    }

    pub(crate) fn stop(&mut self) {
        // Detach from any `FreenectContext` dead-flag registry first.
        let _ = self.ctx_dead.take();

        if self.xfers.is_empty() {
            return;
        }

        if let Some(shared) = self.shared.as_ref() {
            // Hold `submit_lock` across setting `dead = true` AND cancelling every transfer so
            // `iso_callback` cannot race a fresh `libusb_submit_transfer` after cancellation.
            let mut dead_guard = shared
                .submit_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *dead_guard = true;
            shared.dead.store(true, Ordering::Release);

            for xfer in &self.xfers {
                // SAFETY: All transfers in `self.xfers` were successfully submitted and not yet freed.
                let _ = unsafe { ffi::libusb_cancel_transfer(xfer.as_ptr()) };
            }
            drop(dead_guard);
        }

        let expected = self.xfers.len();
        let drained = self.drain_transfers(expected);

        if drained {
            for xfer in self.xfers.drain(..) {
                // SAFETY: Every submitted transfer has retired (`dead_xfers >= expected`), so
                // libusb will never access these transfer structs or their backing buffers again.
                unsafe { ffi::libusb_free_transfer(xfer.as_ptr()) };
            }
            self.buffer = None;
            self.shared = None;
            self.handle = None;
        } else {
            // Unrecoverable event-loop failure or stalled host controller while transfers remain
            // active inside `libusb`. Never call `libusb_free_transfer` or drop `buffer`/`shared`/
            // `handle` while in flight: intentionally leak backing memory rather than causing UAF.
            self.xfers.clear();
            if let Some(buf) = self.buffer.take() {
                std::mem::forget(buf);
            }
            if let Some(shared) = self.shared.take() {
                std::mem::forget(shared);
            }
            if let Some(handle) = self.handle.take() {
                std::mem::forget(handle);
            }
        }
    }

    fn drain_transfers(&self, expected: usize) -> bool {
        const MAX_STALL_DURATION: Duration = Duration::from_secs(2);
        const MAX_CONSECUTIVE_ERRORS: usize = 10;

        let Some(shared) = self.shared.as_ref() else {
            return true;
        };

        let mut last_dead = shared.dead_xfers.load(Ordering::Acquire);
        let mut last_progress = Instant::now();
        let mut consecutive_errors = 0_usize;

        while last_dead < expected {
            match self.ctx.handle_events(Some(Duration::from_millis(50))) {
                Ok(()) => {
                    consecutive_errors = 0;
                }
                Err(rusb::Error::Interrupted | rusb::Error::Timeout | rusb::Error::Busy) => {
                    // Routine `EINTR` or transient error: keep draining.
                }
                Err(_) => {
                    consecutive_errors += 1;
                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                        return false;
                    }
                }
            }

            let now_dead = shared.dead_xfers.load(Ordering::Acquire);
            if now_dead > last_dead {
                last_dead = now_dead;
                last_progress = Instant::now();
                consecutive_errors = 0;
            } else if last_progress.elapsed() >= MAX_STALL_DURATION {
                return false;
            }
        }

        true
    }
}

impl Drop for IsoStream {
    fn drop(&mut self) {
        self.stop();
    }
}

/// RAII guard keeping an owned `Arc<IsoShared>` alive across callback execution and
/// incrementing `dead_xfers` only after `submit_lock`, `mark_device_dead`, `callback_panicked`,
/// and any `&libusb_transfer` borrow have all ended (unless disarmed on successful resubmission).
struct RetireGuard {
    shared: Arc<IsoShared>,
    armed: bool,
}

impl Drop for RetireGuard {
    fn drop(&mut self) {
        if self.armed {
            self.shared.dead_xfers.fetch_add(1, Ordering::AcqRel);
        }
    }
}

fn resubmit_or_retire(
    shared: &IsoShared,
    xfer_ptr: *mut ffi::libusb_transfer,
    retire_guard: &mut RetireGuard,
) {
    let dead_guard = shared
        .submit_lock
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if *dead_guard || shared.callback_panicked.load(Ordering::Acquire) {
        // Leave `retire_guard.armed = true`: `dead_guard` releases `submit_lock` on return
        // before `RetireGuard::drop` increments `dead_xfers`.
        return;
    }

    // SAFETY: `xfer_ptr` belongs to this completed transfer and `*dead_guard` is false while
    // `submit_lock` is held, preventing `stop()` from racing `libusb_cancel_transfer` ahead of it.
    let rc = unsafe { ffi::libusb_submit_transfer(xfer_ptr) };
    if rc == 0 {
        retire_guard.armed = false;
    }
    drop(dead_guard);

    if rc == ffi::constants::LIBUSB_ERROR_NO_DEVICE {
        shared.mark_device_dead();
    }
}

fn deliver_completed_packets(shared: &IsoShared, xfer_ptr: *mut ffi::libusb_transfer) -> bool {
    let Ok(mut cb) = shared.on_packets.lock() else {
        shared.callback_panicked.store(true, Ordering::Release);
        return false;
    };

    // SAFETY: `xfer_ptr` points to a live completed transfer that has not been resubmitted or
    // retired. Read fields and derive the flexible `iso_packet_desc` pointer directly from the
    // raw `xfer_ptr` without forming `&*xfer_ptr`, preserving full allocation provenance over
    // trailing descriptor elements under Stacked/Tree Borrows.
    let (buffer, raw_num_pkts, descs_base) = unsafe {
        (
            (*xfer_ptr).buffer,
            (*xfer_ptr).num_iso_packets,
            std::ptr::addr_of!((*xfer_ptr).iso_packet_desc)
                .cast::<ffi::libusb_iso_packet_descriptor>(),
        )
    };
    if !buffer.is_null() {
        #[allow(clippy::cast_sign_loss)]
        let num_pkts = (raw_num_pkts.max(0) as usize).min(shared.pkts_per_xfer);
        let mut batch: [&[u8]; BATCH_STACK_CAP] = [&[]; BATCH_STACK_CAP];
        let mut count = 0_usize;

        for i in 0..num_pkts {
            // SAFETY: `descs_base` has at least `shared.pkts_per_xfer` contiguous descriptors.
            let (desc_status, desc_actual) = unsafe {
                let desc_ptr = descs_base.add(i);
                ((*desc_ptr).status, (*desc_ptr).actual_length)
            };
            if desc_status != ffi::constants::LIBUSB_TRANSFER_COMPLETED {
                continue;
            }
            let actual = (desc_actual as usize).min(shared.pkt_len);
            if actual > 0 {
                // SAFETY: Transfer buffer holds `shared.pkts_per_xfer * shared.pkt_len` bytes.
                let pkt =
                    unsafe { std::slice::from_raw_parts(buffer.add(i * shared.pkt_len), actual) };
                batch[count] = pkt;
                count += 1;
                if count == BATCH_STACK_CAP {
                    cb(&batch[..count]);
                    count = 0;
                }
            }
        }
        if count > 0 {
            cb(&batch[..count]);
        }
    }
    true
}

fn handle_iso_transfer(
    shared: &IsoShared,
    xfer_ptr: *mut ffi::libusb_transfer,
    retire_guard: &mut RetireGuard,
) {
    if shared.dead.load(Ordering::Acquire) || shared.callback_panicked.load(Ordering::Acquire) {
        return;
    }

    // SAFETY: `xfer_ptr` is a live completed transfer passed to `iso_callback` that has not yet
    // been resubmitted or retired.
    let status = unsafe { (*xfer_ptr).status };
    match status {
        ffi::constants::LIBUSB_TRANSFER_COMPLETED => {
            if !deliver_completed_packets(shared, xfer_ptr) {
                return;
            }
            resubmit_or_retire(shared, xfer_ptr, retire_guard);
        }
        ffi::constants::LIBUSB_TRANSFER_NO_DEVICE => {
            shared.mark_device_dead();
        }
        ffi::constants::LIBUSB_TRANSFER_CANCELLED => {
            if !shared.dead.load(Ordering::Acquire) {
                shared.mark_device_dead();
            }
        }
        _ => {
            // Resubmit on transient transfer errors (matching `usb_libusb10.c:795`),
            // while re-checking `dead` under `submit_lock`.
            resubmit_or_retire(shared, xfer_ptr, retire_guard);
        }
    }
}

extern "system" fn iso_callback(xfer_ptr: *mut ffi::libusb_transfer) {
    if xfer_ptr.is_null() {
        return;
    }

    // Read `user_data` via raw field projection so no `&ffi::libusb_transfer` borrow spans
    // `libusb_submit_transfer` or transfer retirement.
    // SAFETY: `xfer_ptr` is provided by `libusb` for a live transfer whose `user_data`
    // points to `IsoShared` kept alive until after all transfers retire (or leaked on drain failure).
    let user_data = unsafe { (*xfer_ptr).user_data };
    if user_data.is_null() {
        return;
    }

    // Clone `Arc<IsoShared>` BEFORE touching `dead_xfers` or letting `stop()` / `drain_transfers()`
    // free `self.shared` / `buffer` / transfers.
    let shared = {
        let ptr = user_data.cast::<IsoShared>();
        // SAFETY: `IsoStream::start` initializes `user_data` with `Arc::as_ptr(&shared)` and
        // retains (or intentionally leaks) at least one strong `Arc<IsoShared>` until this
        // transfer increments `dead_xfers`.
        unsafe {
            Arc::increment_strong_count(ptr);
            Arc::from_raw(ptr)
        }
    };

    let mut retire_guard = RetireGuard {
        shared: Arc::clone(&shared),
        armed: true,
    };

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle_iso_transfer(&shared, xfer_ptr, &mut retire_guard);
    }));

    if res.is_err() {
        // User callback panicked before `resubmit_or_retire`: mark callback panicked before
        // `retire_guard` drops and increments `dead_xfers` so `IsoStream::stop()` / `Drop`
        // never deadlocks waiting for `dead_xfers`.
        shared.callback_panicked.store(true, Ordering::Release);
    }
    // Drop order: `res`, then `retire_guard` (increments `dead_xfers` iff `armed`, after
    // `submit_lock` is released, `mark_device_dead()`/`callback_panicked` are stored, and any
    // `&ffi::libusb_transfer` borrow has ended), then `shared` (`Arc<IsoShared>`).
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct DummyTransferWithOneDesc {
        xfer: ffi::libusb_transfer,
        _extra_desc: ffi::libusb_iso_packet_descriptor,
    }

    /// Build a zeroed `DummyTransferWithOneDesc` with a valid non-null `callback` fn pointer
    /// so `MaybeUninit::assume_init` satisfies Rust's validity invariant for `ffi::libusb_transfer`.
    fn init_dummy_transfer(
        status: c_int,
        shared: &Arc<IsoShared>,
        buffer: *mut u8,
        num_iso_packets: c_int,
    ) -> DummyTransferWithOneDesc {
        let mut uninit = std::mem::MaybeUninit::<DummyTransferWithOneDesc>::zeroed();
        let base = uninit.as_mut_ptr();
        // SAFETY: `base` points to valid zero-initialized storage for `DummyTransferWithOneDesc`,
        // and every non-nullable field (`callback`) is written before `assume_init()`.
        unsafe {
            let xfer_ptr = &raw mut (*base).xfer;
            (*xfer_ptr).callback = iso_callback;
            (*xfer_ptr).status = status;
            (*xfer_ptr).buffer = buffer;
            (*xfer_ptr).num_iso_packets = num_iso_packets;
            (*xfer_ptr).user_data = Arc::as_ptr(shared).cast::<c_void>().cast_mut();
            uninit.assume_init()
        }
    }

    #[test]
    fn callback_panic_is_caught_and_retires_transfer() {
        let ctx_dead = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(IsoShared {
            dead: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            ctx_dead: Arc::downgrade(&ctx_dead),
            callback_panicked: AtomicBool::new(false),
            dead_xfers: AtomicUsize::new(0),
            pkts_per_xfer: 1,
            pkt_len: 16,
            submit_lock: Mutex::new(false),
            on_packets: Mutex::new(Box::new(|_pkts: &[&[u8]]| {
                std::panic::resume_unwind(Box::new("simulated user callback panic"));
            })),
        });

        let mut payload = [0xAB_u8; 16];
        let mut dummy = init_dummy_transfer(
            ffi::constants::LIBUSB_TRANSFER_COMPLETED,
            &shared,
            payload.as_mut_ptr(),
            1,
        );
        // SAFETY: `iso_packet_desc` is a 0-length trailing array immediately followed by `_extra_desc`.
        unsafe {
            let desc = &mut *dummy.xfer.iso_packet_desc.as_mut_ptr();
            desc.length = 16;
            desc.actual_length = 8;
            desc.status = ffi::constants::LIBUSB_TRANSFER_COMPLETED;
        }

        iso_callback(&raw mut dummy.xfer);

        assert!(shared.callback_panicked.load(Ordering::Acquire));
        assert_eq!(shared.dead_xfers.load(Ordering::Acquire), 1);
        assert!(!shared.device_dead.load(Ordering::Acquire));

        // Subsequent transfer completions must also retire cleanly without resubmitting.
        iso_callback(&raw mut dummy.xfer);
        assert_eq!(shared.dead_xfers.load(Ordering::Acquire), 2);
    }

    #[test]
    fn transient_status_retires_when_submit_lock_marks_dead() {
        let ctx_dead = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(IsoShared {
            dead: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            ctx_dead: Arc::downgrade(&ctx_dead),
            callback_panicked: AtomicBool::new(false),
            dead_xfers: AtomicUsize::new(0),
            pkts_per_xfer: 0,
            pkt_len: 16,
            submit_lock: Mutex::new(true),
            on_packets: Mutex::new(Box::new(|_pkts: &[&[u8]]| {})),
        });

        let mut dummy = init_dummy_transfer(
            ffi::constants::LIBUSB_TRANSFER_TIMED_OUT,
            &shared,
            std::ptr::null_mut(),
            0,
        );

        iso_callback(&raw mut dummy.xfer);

        assert_eq!(shared.dead_xfers.load(Ordering::Acquire), 1);
        assert!(!shared.device_dead.load(Ordering::Acquire));
    }

    #[test]
    fn no_device_transfer_propagates_to_context_dead_flag() {
        let ctx_dead = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(IsoShared {
            dead: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            ctx_dead: Arc::downgrade(&ctx_dead),
            callback_panicked: AtomicBool::new(false),
            dead_xfers: AtomicUsize::new(0),
            pkts_per_xfer: 0,
            pkt_len: 16,
            submit_lock: Mutex::new(false),
            on_packets: Mutex::new(Box::new(|_pkts: &[&[u8]]| {})),
        });

        let mut dummy = init_dummy_transfer(
            ffi::constants::LIBUSB_TRANSFER_NO_DEVICE,
            &shared,
            std::ptr::null_mut(),
            0,
        );

        iso_callback(&raw mut dummy.xfer);

        assert!(shared.device_dead.load(Ordering::Acquire));
        assert!(ctx_dead.load(Ordering::Acquire));
        assert_eq!(shared.dead_xfers.load(Ordering::Acquire), 1);
    }

    #[test]
    fn cancelled_transfer_marks_device_dead_only_when_not_stopping() {
        let ctx_dead = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(IsoShared {
            dead: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            ctx_dead: Arc::downgrade(&ctx_dead),
            callback_panicked: AtomicBool::new(false),
            dead_xfers: AtomicUsize::new(0),
            pkts_per_xfer: 0,
            pkt_len: 16,
            submit_lock: Mutex::new(false),
            on_packets: Mutex::new(Box::new(|_pkts: &[&[u8]]| {})),
        });

        let mut dummy = init_dummy_transfer(
            ffi::constants::LIBUSB_TRANSFER_CANCELLED,
            &shared,
            std::ptr::null_mut(),
            0,
        );
        iso_callback(&raw mut dummy.xfer);
        assert!(shared.device_dead.load(Ordering::Acquire));
        assert!(ctx_dead.load(Ordering::Acquire));
        assert_eq!(shared.dead_xfers.load(Ordering::Acquire), 1);

        shared.dead.store(true, Ordering::Release);
        shared.device_dead.store(false, Ordering::Release);
        ctx_dead.store(false, Ordering::Release);
        iso_callback(&raw mut dummy.xfer);
        assert!(!shared.device_dead.load(Ordering::Acquire));
        assert!(!ctx_dead.load(Ordering::Acquire));
        assert_eq!(shared.dead_xfers.load(Ordering::Acquire), 2);
    }

    #[test]
    fn retirement_releases_submit_lock_and_keeps_shared_alive_until_callback_returns()
    -> Result<(), Box<dyn std::error::Error>> {
        struct SendXfer(*mut ffi::libusb_transfer);
        // SAFETY: Test synchronizes transfer ownership via `submit_lock` and `dead_xfers`.
        unsafe impl Send for SendXfer {}

        let ctx_dead = Arc::new(AtomicBool::new(false));
        let entered_cb = Arc::new(AtomicBool::new(false));
        let entered_cb_clone = Arc::clone(&entered_cb);

        let shared = Arc::new(IsoShared {
            dead: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            ctx_dead: Arc::downgrade(&ctx_dead),
            callback_panicked: AtomicBool::new(false),
            dead_xfers: AtomicUsize::new(0),
            pkts_per_xfer: 1,
            pkt_len: 16,
            submit_lock: Mutex::new(false),
            on_packets: Mutex::new(Box::new(move |_pkts: &[&[u8]]| {
                entered_cb_clone.store(true, Ordering::Release);
            })),
        });

        let mut payload = vec![0xCD_u8; 16];
        let mut dummy = Box::new(init_dummy_transfer(
            ffi::constants::LIBUSB_TRANSFER_COMPLETED,
            &shared,
            payload.as_mut_ptr(),
            1,
        ));
        // SAFETY: `iso_packet_desc` is a 0-length trailing array immediately followed by `_extra_desc`.
        unsafe {
            let desc = &mut *dummy.xfer.iso_packet_desc.as_mut_ptr();
            desc.length = 16;
            desc.actual_length = 8;
            desc.status = ffi::constants::LIBUSB_TRANSFER_COMPLETED;
        }

        let send_xfer = SendXfer(&raw mut dummy.xfer);
        let mut dead_guard = shared
            .submit_lock
            .lock()
            .map_err(|_| "submit_lock poisoned")?;

        let handle = std::thread::spawn(move || {
            let send_xfer = send_xfer;
            iso_callback(send_xfer.0);
        });

        while !entered_cb.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }

        assert_eq!(shared.dead_xfers.load(Ordering::Acquire), 0);

        *dead_guard = true;
        drop(dead_guard);

        while shared.dead_xfers.load(Ordering::Acquire) < 1 {
            std::hint::spin_loop();
        }

        // Once `dead_xfers` increments, `submit_lock` must already be unlocked and freeing the
        // stream's transfer, buffer, and `Arc<IsoShared>` must remain sound.
        assert!(shared.submit_lock.try_lock().is_ok());
        drop(dummy);
        drop(payload);
        drop(shared);

        assert!(handle.join().is_ok());
        Ok(())
    }

    #[test]
    fn libusb_error_codes_map_to_expected_errors() {
        assert!(matches!(
            libusb_code_to_freenect_error(ffi::constants::LIBUSB_ERROR_NO_DEVICE),
            FreenectError::DeviceDisconnected
        ));
        assert!(matches!(
            libusb_code_to_freenect_error(ffi::constants::LIBUSB_ERROR_NO_MEM),
            FreenectError::Usb(UsbError::NoMem)
        ));
        assert!(matches!(
            libusb_code_to_freenect_error(ffi::constants::LIBUSB_ERROR_IO),
            FreenectError::Usb(UsbError::Io)
        ));
    }

    #[test]
    fn deliver_completed_packets_skips_error_desc_and_clamps_num_pkts() {
        let ctx_dead = Arc::new(AtomicBool::new(false));
        let delivered = Arc::new(AtomicUsize::new(0));
        let delivered_clone = Arc::clone(&delivered);
        let shared = Arc::new(IsoShared {
            dead: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            ctx_dead: Arc::downgrade(&ctx_dead),
            callback_panicked: AtomicBool::new(false),
            dead_xfers: AtomicUsize::new(0),
            pkts_per_xfer: 1,
            pkt_len: 16,
            submit_lock: Mutex::new(true),
            on_packets: Mutex::new(Box::new(move |pkts: &[&[u8]]| {
                delivered_clone.fetch_add(pkts.len(), Ordering::Relaxed);
            })),
        });

        let mut payload = [0xEE_u8; 16];
        let mut dummy = init_dummy_transfer(
            ffi::constants::LIBUSB_TRANSFER_COMPLETED,
            &shared,
            payload.as_mut_ptr(),
            99, // Deliberately larger than `shared.pkts_per_xfer == 1` to verify clamping.
        );
        // SAFETY: `iso_packet_desc` is followed by `_extra_desc` (1 descriptor slot).
        unsafe {
            let desc = &mut *dummy.xfer.iso_packet_desc.as_mut_ptr();
            desc.length = 16;
            desc.actual_length = 8;
            desc.status = ffi::constants::LIBUSB_TRANSFER_ERROR;
        }
        iso_callback(&raw mut dummy.xfer);
        assert_eq!(delivered.load(Ordering::Relaxed), 0);

        // Now mark status completed: exactly 1 packet delivered despite `num_iso_packets = 99`.
        // SAFETY: Same single trailing descriptor slot.
        unsafe {
            let desc = &mut *dummy.xfer.iso_packet_desc.as_mut_ptr();
            desc.status = ffi::constants::LIBUSB_TRANSFER_COMPLETED;
        }
        iso_callback(&raw mut dummy.xfer);
        assert_eq!(delivered.load(Ordering::Relaxed), 1);
    }
}
