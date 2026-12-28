#![cfg_attr(not(feature = "rusb"), forbid(unsafe_code))]
#![cfg_attr(feature = "rusb", allow(unsafe_code))]

#[cfg(feature = "rusb")]
type DataCallback = Box<dyn FnMut(&[&[u8]]) + Send>;

/// Transfer geometry configuration for Kinect v2 USB 3.0 bulk (RGB) and isochronous (IR) pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferPoolConfig {
    /// Number of concurrent RGB bulk transfers (`LIBFREENECT2_RGB_TRANSFERS`).
    pub rgb_num_xfers: usize,
    /// Byte size per RGB bulk transfer (`LIBFREENECT2_RGB_TRANSFER_SIZE`).
    pub rgb_xfer_size: usize,
    /// Number of concurrent IR isochronous transfers (`LIBFREENECT2_IR_TRANSFERS`).
    pub ir_num_xfers: usize,
    /// Number of isochronous packets per IR transfer (`LIBFREENECT2_IR_PACKETS`).
    pub ir_pkts_per_xfer: usize,
    /// Isochronous packet byte size (`wBytesPerInterval` from `0x84` companion descriptor).
    pub ir_pkt_size: usize,
}

impl TransferPoolConfig {
    /// Default transfer pool geometry for the target OS (`libfreenect2.cpp:847-861`).
    #[must_use]
    pub const fn default_for_platform(ir_pkt_size: usize) -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                rgb_num_xfers: 20,
                rgb_xfer_size: 0x4000,
                ir_num_xfers: 4,
                ir_pkts_per_xfer: 128,
                ir_pkt_size,
            }
        }
        #[cfg(target_os = "windows")]
        {
            Self {
                rgb_num_xfers: 3,
                rgb_xfer_size: 1_048_576,
                ir_num_xfers: 8,
                ir_pkts_per_xfer: 64,
                ir_pkt_size,
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            Self {
                // `4 x 512 KiB = 2 MiB` ring: a typical `1920x1080` JPEG (`~220-350 KiB`) completes
                // in a single short-terminated bulk transfer instead of 2-3 `128 KiB` transfers.
                rgb_num_xfers: 4,
                rgb_xfer_size: 0x8_0000,
                ir_num_xfers: 16,
                ir_pkts_per_xfer: 24,
                ir_pkt_size,
            }
        }
    }

    /// Resolve transfer pool configuration from platform defaults overridden by
    /// `LIBFREENECT2_RGB_TRANSFER_SIZE`, `LIBFREENECT2_RGB_TRANSFERS`, `LIBFREENECT2_IR_PACKETS`,
    /// and `LIBFREENECT2_IR_TRANSFERS` environment variables.
    #[must_use]
    pub fn from_env(ir_pkt_size: usize) -> Self {
        Self::from_env_lookup(ir_pkt_size, |key| std::env::var(key).ok())
    }

    /// Resolve transfer pool configuration using a custom environment-variable lookup function
    /// (for offline unit testing).
    pub fn from_env_lookup(
        ir_pkt_size: usize,
        mut lookup: impl FnMut(&str) -> Option<String>,
    ) -> Self {
        let mut cfg = Self::default_for_platform(ir_pkt_size);
        let mut apply_override = |key: &str, dst: &mut usize| {
            if let Some(parsed) = lookup(key)
                .and_then(|raw| raw.trim().parse::<usize>().ok())
                .filter(|&val| val > 0)
            {
                *dst = parsed;
            }
        };
        apply_override("LIBFREENECT2_RGB_TRANSFER_SIZE", &mut cfg.rgb_xfer_size);
        apply_override("LIBFREENECT2_RGB_TRANSFERS", &mut cfg.rgb_num_xfers);
        apply_override("LIBFREENECT2_IR_PACKETS", &mut cfg.ir_pkts_per_xfer);
        apply_override("LIBFREENECT2_IR_TRANSFERS", &mut cfg.ir_num_xfers);
        cfg
    }
}

/// Transfer mode of an async [`TransferPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferKind {
    /// USB bulk IN transfer pool (RGB stream on `0x83`).
    Bulk {
        /// Byte size of each bulk transfer buffer.
        transfer_size: usize,
    },
    /// USB isochronous IN transfer pool (IR/depth stream on `0x84`).
    Isochronous {
        /// Number of iso packets per `libusb_transfer`.
        num_packets: usize,
        /// Byte size of each iso packet (`wBytesPerInterval`).
        packet_size: usize,
    },
}

impl TransferKind {
    #[cfg(feature = "rusb")]
    const fn bytes_per_transfer(self) -> Option<usize> {
        match self {
            Self::Bulk { transfer_size } => Some(transfer_size),
            Self::Isochronous {
                num_packets,
                packet_size,
            } => num_packets.checked_mul(packet_size),
        }
    }
}

#[cfg(feature = "rusb")]
mod rusb_impl {
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::time::{Duration, Instant};

    use rusb::{Context, DeviceHandle, UsbContext, ffi};

    use crate::error::{Freenect2Error, UsbError};
    use crate::usb::control::DEFAULT_USB_CONTROL_TIMEOUT;

    use super::{DataCallback, TransferKind};

    /// Heap-allocated slice owned purely via a raw `*mut [T]` pointer (`Box::into_raw`).
    ///
    /// Moving this wrapper by value never retags the pointee as `Unique`/`noalias` under
    /// Stacked Borrows, preserving raw `buffer` and `user_data` pointers registered with `libusb`.
    struct RawHeapSlice<T> {
        ptr: NonNull<[T]>,
    }

    // SAFETY: `RawHeapSlice<T>` has exclusive ownership of its heap allocation like `Box<[T]>`.
    unsafe impl<T: Send> Send for RawHeapSlice<T> {}

    impl<T> RawHeapSlice<T> {
        fn from_boxed_slice(boxed: Box<[T]>) -> Self {
            let raw = Box::into_raw(boxed);
            // SAFETY: `Box::into_raw` is always non-null.
            let ptr = unsafe { NonNull::new_unchecked(raw) };
            Self { ptr }
        }

        /// Return the base raw pointer with provenance covering the entire slice,
        /// without creating a `&mut [T]` borrow.
        const fn as_mut_ptr(&self) -> *mut T {
            self.ptr.as_ptr().cast::<T>()
        }

        /// Permanently leak the backing heap allocation (used when transfers remain in-flight
        /// on unrecoverable teardown failure, preventing `libusb` use-after-free).
        fn leak(self) {
            std::mem::forget(self);
        }
    }

    impl<T> Drop for RawHeapSlice<T> {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was created by `Box::into_raw` and is only dropped once all
            // raw pointers handed to `libusb` have retired.
            unsafe {
                drop(Box::from_raw(self.ptr.as_ptr()));
            }
        }
    }

    struct TransferCookie {
        shared: Arc<TransferPoolShared>,
        index: usize,
    }

    struct TransferPoolShared {
        kind: TransferKind,
        enable_submit: AtomicBool,
        device_dead: AtomicBool,
        in_flight: Box<[AtomicBool]>,
        submit_cancel_guard: Mutex<()>,
        retired_cv: Condvar,
        on_data: Mutex<DataCallback>,
    }

    impl TransferPoolShared {
        fn any_in_flight(&self) -> bool {
            self.in_flight
                .iter()
                .any(|flag| flag.load(Ordering::Acquire))
        }

        fn in_flight_count(&self) -> usize {
            self.in_flight
                .iter()
                .filter(|flag| flag.load(Ordering::Acquire))
                .count()
        }

        /// Wait for all in-flight transfers to retire, pumping USB events until either all
        /// transfers complete, `max_unrecoverable_errors` consecutive fatal errors occur, or
        /// `max_stall` elapses without any reduction in in-flight transfers.
        fn drain_in_flight(
            &self,
            max_stall: Duration,
            max_unrecoverable_errors: usize,
            mut pump_events: impl FnMut() -> rusb::Result<()>,
        ) -> bool {
            let mut unrecoverable_errors = 0_usize;
            let mut last_in_flight = self.in_flight_count();
            let mut last_progress = Instant::now();

            while last_in_flight > 0 {
                {
                    let guard = self
                        .submit_cancel_guard
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if !self.any_in_flight() {
                        return true;
                    }
                    let (guard, _) = self
                        .retired_cv
                        .wait_timeout_while(guard, Duration::from_millis(5), |()| {
                            self.any_in_flight()
                        })
                        .unwrap_or_else(PoisonError::into_inner);
                    drop(guard);
                }

                if !self.any_in_flight() {
                    return true;
                }

                match pump_events() {
                    Ok(()) => {
                        unrecoverable_errors = 0;
                    }
                    Err(rusb::Error::Interrupted | rusb::Error::Timeout | rusb::Error::Busy) => {
                        // Routine `EINTR` or transient timeout/busy: keep draining until stall
                        // deadline elapses without progress.
                    }
                    Err(_) => {
                        unrecoverable_errors += 1;
                        if unrecoverable_errors >= max_unrecoverable_errors {
                            return false;
                        }
                    }
                }

                let now_in_flight = self.in_flight_count();
                if now_in_flight == 0 {
                    return true;
                }
                if now_in_flight < last_in_flight {
                    last_in_flight = now_in_flight;
                    last_progress = Instant::now();
                    unrecoverable_errors = 0;
                } else if last_progress.elapsed() >= max_stall {
                    return false;
                }
            }

            true
        }
    }

    /// Asynchronous `libusb_transfer` pool supporting Kinect v2 bulk (`0x83`) and isochronous (`0x84`)
    /// streaming (`BulkTransferPool` / `IsoTransferPool` in `transfer_pool.cpp`).
    pub struct TransferPool {
        ctx: Context,
        handle: Arc<DeviceHandle<Context>>,
        endpoint: u8,
        shared: Arc<TransferPoolShared>,
        xfers: Vec<NonNull<ffi::libusb_transfer>>,
        cookies: Option<RawHeapSlice<TransferCookie>>,
        buffer: Option<RawHeapSlice<u8>>,
    }

    // SAFETY: Transfers and buffers are only mutated/freed under `&mut self` (or `Drop`), while the
    // callback side coordinates strictly through `TransferPoolShared` atomics and mutexes.
    unsafe impl Send for TransferPool {}

    impl TransferPool {
        /// Pre-allocate transfer buffers and `libusb_transfer` structs without submitting them yet.
        ///
        /// Wraps [`Self::allocate_batched`] for single-packet callbacks. Call
        /// [`Self::enable_and_submit`] to begin streaming.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::Usb`] if parameters overflow `libusb` integer bounds or
        /// allocation fails.
        pub fn allocate(
            ctx: Context,
            handle: Arc<DeviceHandle<Context>>,
            endpoint: u8,
            num_transfers: usize,
            kind: TransferKind,
            mut on_data: impl FnMut(&[u8]) + Send + 'static,
        ) -> Result<Self, Freenect2Error> {
            Self::allocate_batched(ctx, handle, endpoint, num_transfers, kind, move |batch| {
                for &pkt in batch {
                    on_data(pkt);
                }
            })
        }

        /// Pre-allocate transfer buffers and `libusb_transfer` structs delivering one transfer's
        /// valid packets as a `&[&[u8]]` batch per lock acquisition.
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::Usb`] if parameters overflow `libusb` integer bounds or
        /// allocation fails.
        pub fn allocate_batched(
            ctx: Context,
            handle: Arc<DeviceHandle<Context>>,
            endpoint: u8,
            num_transfers: usize,
            kind: TransferKind,
            on_data: impl FnMut(&[&[u8]]) + Send + 'static,
        ) -> Result<Self, Freenect2Error> {
            if num_transfers == 0 {
                return Err(Freenect2Error::Usb(UsbError::InvalidParam));
            }
            let xfer_bytes = kind
                .bytes_per_transfer()
                .filter(|&n| n > 0)
                .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;
            let total_buf_len = num_transfers
                .checked_mul(xfer_bytes)
                .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;
            let xfer_len_i32 = i32::try_from(xfer_bytes)
                .map_err(|_| Freenect2Error::Usb(UsbError::InvalidParam))?;
            let timeout_ms = u32::try_from(DEFAULT_USB_CONTROL_TIMEOUT.as_millis())
                .map_err(|_| Freenect2Error::Usb(UsbError::InvalidParam))?;

            let iso_params = match kind {
                TransferKind::Bulk { .. } => None,
                TransferKind::Isochronous {
                    num_packets,
                    packet_size,
                } => {
                    if num_packets == 0 || packet_size == 0 {
                        return Err(Freenect2Error::Usb(UsbError::InvalidParam));
                    }
                    let pkts_i32 = i32::try_from(num_packets)
                        .map_err(|_| Freenect2Error::Usb(UsbError::InvalidParam))?;
                    let pkt_u32 = u32::try_from(packet_size)
                        .map_err(|_| Freenect2Error::Usb(UsbError::InvalidParam))?;
                    Some((pkts_i32, pkt_u32))
                }
            };

            let in_flight: Box<[AtomicBool]> = (0..num_transfers)
                .map(|_| AtomicBool::new(false))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let shared = Arc::new(TransferPoolShared {
                kind,
                enable_submit: AtomicBool::new(false),
                device_dead: AtomicBool::new(false),
                in_flight,
                submit_cancel_guard: Mutex::new(()),
                retired_cv: Condvar::new(),
                on_data: Mutex::new(Box::new(on_data)),
            });

            let (xfers, cookies, buffer) = allocate_transfer_slots(
                &handle,
                endpoint,
                num_transfers,
                total_buf_len,
                xfer_bytes,
                xfer_len_i32,
                timeout_ms,
                iso_params,
                &shared,
            )?;

            Ok(Self {
                ctx,
                handle,
                endpoint,
                shared,
                xfers,
                cookies: Some(cookies),
                buffer: Some(buffer),
            })
        }

        /// Enable resubmission and submit all pre-allocated transfers (`TransferPool::submit`).
        ///
        /// # Errors
        ///
        /// Returns [`Freenect2Error::TransferPoolSubmitFailed`] if every transfer in the pool fails
        /// submission (matching `transfer_pool.cpp:109-113`).
        pub fn enable_and_submit(&mut self) -> Result<(), Freenect2Error> {
            let mut fail_count = 0_usize;
            {
                let _guard = self
                    .shared
                    .submit_cancel_guard
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                self.shared.device_dead.store(false, Ordering::Release);
                self.shared.enable_submit.store(true, Ordering::Release);
                for (idx, xfer) in self.xfers.iter().enumerate() {
                    if self.shared.in_flight[idx].load(Ordering::Acquire) {
                        continue;
                    }
                    self.shared.in_flight[idx].store(true, Ordering::Release);
                    // SAFETY: `xfer` is initialized and not currently in-flight.
                    let rc = unsafe { ffi::libusb_submit_transfer(xfer.as_ptr()) };
                    if rc != 0 {
                        self.shared.in_flight[idx].store(false, Ordering::Release);
                        if rc == ffi::constants::LIBUSB_ERROR_NO_DEVICE {
                            self.shared.device_dead.store(true, Ordering::Release);
                        }
                        fail_count += 1;
                    }
                }
            }

            if fail_count == self.xfers.len() {
                self.shared.enable_submit.store(false, Ordering::Release);
                return Err(Freenect2Error::TransferPoolSubmitFailed {
                    endpoint: self.endpoint,
                    count: self.xfers.len(),
                });
            }
            Ok(())
        }

        /// Returns `true` if `enable_submit` is currently active.
        #[must_use]
        pub fn is_enabled(&self) -> bool {
            self.shared.enable_submit.load(Ordering::Acquire)
        }

        /// Returns `true` if a transfer callback observed device disconnection.
        #[must_use]
        pub fn is_device_dead(&self) -> bool {
            self.shared.device_dead.load(Ordering::Acquire)
        }

        fn any_in_flight(&self) -> bool {
            self.shared.any_in_flight()
        }

        /// Disable resubmission, cancel all active transfers, and wait until every transfer retires.
        ///
        /// Coordinates with the internal retirement condition variable for immediate wakeup when a
        /// background `EventLoop` is running, and pumps `ctx.handle_events` cleanly when events
        /// are driven on the caller thread. Returns after a bounded stall duration if transfers
        /// remain stuck in-flight so [`Drop`] can leak them instead of blocking indefinitely or
        /// freeing active transfers.
        pub fn disable_and_cancel(&mut self) {
            const MAX_STALL_DURATION: Duration = Duration::from_secs(2);
            const MAX_UNRECOVERABLE_ERRORS: usize = 20;

            {
                let _guard = self
                    .shared
                    .submit_cancel_guard
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                self.shared.enable_submit.store(false, Ordering::Release);
                for (idx, xfer) in self.xfers.iter().enumerate() {
                    if self.shared.in_flight[idx].load(Ordering::Acquire) {
                        // SAFETY: `xfer` belongs to this pool and is currently submitted.
                        let _ = unsafe { ffi::libusb_cancel_transfer(xfer.as_ptr()) };
                    }
                }
            }

            let _ =
                self.shared
                    .drain_in_flight(MAX_STALL_DURATION, MAX_UNRECOVERABLE_ERRORS, || {
                        self.ctx.handle_events(Some(Duration::from_millis(20)))
                    });
        }
    }

    impl Drop for TransferPool {
        fn drop(&mut self) {
            self.disable_and_cancel();
            if self.any_in_flight() {
                // An unrecoverable `libusb` event error left transfers active. Never free active
                // `libusb_transfer`s or drop backing cookies/buffers/handle/context while `libusb`
                // may still write DMA memory or fire `transfer_callback`; leak them safely.
                for (idx, xfer) in self.xfers.drain(..).enumerate() {
                    if !self.shared.in_flight[idx].load(Ordering::Acquire) {
                        // SAFETY: This transfer slot is retired and will not be accessed by `libusb`.
                        unsafe { ffi::libusb_free_transfer(xfer.as_ptr()) };
                    }
                }
                if let Some(cookies) = self.cookies.take() {
                    cookies.leak();
                }
                if let Some(buffer) = self.buffer.take() {
                    buffer.leak();
                }
                std::mem::forget(Arc::clone(&self.handle));
                std::mem::forget(self.ctx.clone());
                return;
            }

            for xfer in self.xfers.drain(..) {
                // SAFETY: All in-flight transfers have retired in `disable_and_cancel()`, and the
                // backing buffers/cookies outlive every `libusb_free_transfer` call.
                unsafe { ffi::libusb_free_transfer(xfer.as_ptr()) };
            }
            drop(self.cookies.take());
            drop(self.buffer.take());
        }
    }

    type AllocatedTransferSlots = (
        Vec<NonNull<ffi::libusb_transfer>>,
        RawHeapSlice<TransferCookie>,
        RawHeapSlice<u8>,
    );

    #[allow(clippy::too_many_arguments)]
    fn allocate_transfer_slots(
        handle: &Arc<DeviceHandle<Context>>,
        endpoint: u8,
        num_transfers: usize,
        total_buf_len: usize,
        xfer_bytes: usize,
        xfer_len_i32: i32,
        timeout_ms: u32,
        iso_params: Option<(i32, u32)>,
        shared: &Arc<TransferPoolShared>,
    ) -> Result<AllocatedTransferSlots, Freenect2Error> {
        let buffer = RawHeapSlice::from_boxed_slice(vec![0_u8; total_buf_len].into_boxed_slice());
        // Derive the raw buffer base pointer once before the loop so sibling transfer pointers
        // share one uninterrupted provenance without retagging `&mut [u8]`.
        let buf_base = buffer.as_mut_ptr();

        // Store cookies in a raw heap slice so moving `RawHeapSlice` by value never retags the
        // allocation as `noalias`, keeping `user_data` pointers sound under Stacked Borrows.
        let cookies = RawHeapSlice::from_boxed_slice(
            (0..num_transfers)
                .map(|index| TransferCookie {
                    shared: Arc::clone(shared),
                    index,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let cookies_base = cookies.as_mut_ptr();

        let mut xfers: Vec<NonNull<ffi::libusb_transfer>> = Vec::with_capacity(num_transfers);
        for i in 0..num_transfers {
            let iso_count = iso_params.map_or(0, |(n, _)| n);
            // SAFETY: `iso_count >= 0`; libusb returns NULL on allocation failure.
            let raw_xfer = unsafe { ffi::libusb_alloc_transfer(iso_count) };
            let Some(xfer_nn) = NonNull::new(raw_xfer) else {
                for allocated in xfers.drain(..) {
                    // SAFETY: Transfer was not submitted yet.
                    unsafe { ffi::libusb_free_transfer(allocated.as_ptr()) };
                }
                return Err(Freenect2Error::Usb(UsbError::NoMem));
            };

            // SAFETY: `buffer` has length `num_transfers * xfer_bytes` and `cookies` has length
            // `num_transfers`, with `i < num_transfers`.
            let buf_ptr = unsafe { buf_base.add(i * xfer_bytes) };
            let user_data = unsafe { cookies_base.add(i).cast::<c_void>() };

            match iso_params {
                None => {
                    // SAFETY: `xfer_nn` was freshly allocated, `handle` stays alive inside
                    // `TransferPool`, `buf_ptr` stays pinned until after transfer cancellation
                    // and free, and `user_data` points into raw-owned `cookies`.
                    unsafe {
                        ffi::libusb_fill_bulk_transfer(
                            xfer_nn.as_ptr(),
                            handle.as_raw(),
                            endpoint,
                            buf_ptr,
                            xfer_len_i32,
                            transfer_callback,
                            user_data,
                            timeout_ms,
                        );
                    }
                }
                Some((pkts_i32, pkt_u32)) => {
                    // SAFETY: `xfer_nn` was allocated with `pkts_i32` iso descriptors, and
                    // `handle`, `buf_ptr`, and `user_data` outlive all transfers.
                    unsafe {
                        ffi::libusb_fill_iso_transfer(
                            xfer_nn.as_ptr(),
                            handle.as_raw(),
                            endpoint,
                            buf_ptr,
                            xfer_len_i32,
                            pkts_i32,
                            transfer_callback,
                            user_data,
                            timeout_ms,
                        );
                        ffi::libusb_set_iso_packet_lengths(xfer_nn.as_ptr(), pkt_u32);
                    }
                }
            }

            xfers.push(xfer_nn);
        }

        Ok((xfers, cookies, buffer))
    }

    /// Process a completed `libusb_transfer` through raw pointer `xfer_ptr` without materializing
    /// `&ffi::libusb_transfer`, preserving full allocation provenance into the C flexible array
    /// member `iso_packet_desc[0..num_iso_packets]`.
    ///
    /// # Safety
    ///
    /// `xfer_ptr` must be a non-null, properly aligned pointer to a live `libusb_transfer`
    /// allocated with `libusb_alloc_transfer` whose backing buffer and `iso_packet_desc` remain
    /// valid for the duration of this call.
    unsafe fn process_completed_transfer(
        xfer_ptr: *const ffi::libusb_transfer,
        shared: &TransferPoolShared,
    ) {
        let mut cb = shared
            .on_data
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match shared.kind {
            TransferKind::Bulk { transfer_size } => {
                // SAFETY: `xfer_ptr` is a live `libusb_transfer` guaranteed by the caller.
                let (status, actual_length, buffer) = unsafe {
                    (
                        (*xfer_ptr).status,
                        (*xfer_ptr).actual_length,
                        (*xfer_ptr).buffer,
                    )
                };
                if status != ffi::constants::LIBUSB_TRANSFER_COMPLETED || buffer.is_null() {
                    return;
                }
                let actual = usize::try_from(actual_length)
                    .unwrap_or(0)
                    .min(transfer_size);
                // SAFETY: `buffer` is non-null and holds `transfer_size >= actual` contiguous bytes.
                let slice = unsafe { std::slice::from_raw_parts(buffer, actual) };
                let single = [slice];
                cb(&single);
            }
            TransferKind::Isochronous {
                num_packets,
                packet_size,
            } => {
                // SAFETY: `xfer_ptr` is a live isochronous `libusb_transfer` allocated with
                // `num_packets` trailing `libusb_iso_packet_descriptor` entries.
                let (num_iso_packets, buffer, iso_desc_base) = unsafe {
                    (
                        (*xfer_ptr).num_iso_packets,
                        (*xfer_ptr).buffer,
                        std::ptr::addr_of!((*xfer_ptr).iso_packet_desc)
                            .cast::<ffi::libusb_iso_packet_descriptor>(),
                    )
                };
                if buffer.is_null() {
                    return;
                }
                let desc_count = usize::try_from(num_iso_packets)
                    .unwrap_or(0)
                    .min(num_packets);
                let mut batch: [&[u8]; 64] = [&[]; 64];
                let mut count = 0_usize;
                for i in 0..desc_count {
                    // SAFETY: `iso_desc_base` derives directly from `xfer_ptr` (preserving full
                    // allocation provenance past the flexible array member) and `i < desc_count <= num_packets`.
                    let (desc_status, desc_actual_length) = unsafe {
                        let desc_ptr = iso_desc_base.add(i);
                        ((*desc_ptr).status, (*desc_ptr).actual_length)
                    };
                    if desc_status != ffi::constants::LIBUSB_TRANSFER_COMPLETED {
                        continue;
                    }
                    let actual = usize::try_from(desc_actual_length)
                        .unwrap_or(0)
                        .min(packet_size);
                    // SAFETY: `buffer` spans `num_packets * packet_size` bytes; forwarding
                    // `actual == 0` is mandatory for `DepthPacketStreamParser` boundary sync!
                    let slice =
                        unsafe { std::slice::from_raw_parts(buffer.add(i * packet_size), actual) };
                    batch[count] = slice;
                    count += 1;
                    if count == batch.len() {
                        cb(&batch);
                        count = 0;
                    }
                }
                if count > 0 {
                    cb(&batch[..count]);
                }
            }
        }));
    }

    /// RAII guard ensuring a transfer slot is always marked retired and `retired_cv` notified
    /// (while holding an owned `Arc<TransferPoolShared>`) unless explicitly disarmed after a
    /// successful resubmission or inline retirement.
    struct RetireGuard {
        shared: Arc<TransferPoolShared>,
        idx: usize,
        armed: bool,
    }

    impl Drop for RetireGuard {
        fn drop(&mut self) {
            if self.armed {
                let _guard = self
                    .shared
                    .submit_cancel_guard
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                self.shared.in_flight[self.idx].store(false, Ordering::Release);
                self.shared.retired_cv.notify_all();
            }
        }
    }

    extern "system" fn transfer_callback(xfer_ptr: *mut ffi::libusb_transfer) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if xfer_ptr.is_null() {
                return;
            }
            // SAFETY: `xfer_ptr` is a live transfer from `TransferPool`; read header fields
            // through raw pointers so we never narrow provenance over `iso_packet_desc`.
            let (user_data, status) = unsafe { ((*xfer_ptr).user_data, (*xfer_ptr).status) };
            if user_data.is_null() {
                return;
            }
            // Clone the `Arc<TransferPoolShared>` once into `retire_guard` BEFORE touching
            // `in_flight[idx]` so `Drop` can never free `shared` / `cookies` / `submit_cancel_guard`
            // / `retired_cv` while this callback is still notifying or unlocking `_guard`.
            let mut retire_guard = {
                // SAFETY: `user_data` points to a valid `TransferCookie` in `TransferPool::cookies`.
                let cookie = unsafe { &*(user_data.cast::<TransferCookie>()) };
                RetireGuard {
                    shared: Arc::clone(&cookie.shared),
                    idx: cookie.index,
                    armed: true,
                }
            };
            let idx = retire_guard.idx;

            if status == ffi::constants::LIBUSB_TRANSFER_CANCELLED {
                if retire_guard.shared.enable_submit.load(Ordering::Acquire) {
                    retire_guard
                        .shared
                        .device_dead
                        .store(true, Ordering::Release);
                }
                return;
            }

            if status == ffi::constants::LIBUSB_TRANSFER_NO_DEVICE {
                retire_guard
                    .shared
                    .device_dead
                    .store(true, Ordering::Release);
                return;
            }

            if retire_guard.shared.enable_submit.load(Ordering::Acquire) {
                // SAFETY: `xfer_ptr` is retired from `libusb`, non-null, and belongs to `shared`.
                unsafe { process_completed_transfer(xfer_ptr.cast_const(), &retire_guard.shared) };
            }

            let _guard = retire_guard
                .shared
                .submit_cancel_guard
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if !retire_guard.shared.enable_submit.load(Ordering::Acquire) {
                retire_guard.shared.in_flight[idx].store(false, Ordering::Release);
                retire_guard.shared.retired_cv.notify_all();
                retire_guard.armed = false;
                return;
            }

            // SAFETY: `xfer_ptr` belongs to this retired transfer and `enable_submit` is still true.
            let rc = unsafe { ffi::libusb_submit_transfer(xfer_ptr) };
            if rc == 0 {
                retire_guard.armed = false;
            } else {
                if rc == ffi::constants::LIBUSB_ERROR_NO_DEVICE {
                    retire_guard
                        .shared
                        .device_dead
                        .store(true, Ordering::Release);
                }
                retire_guard.shared.in_flight[idx].store(false, Ordering::Release);
                retire_guard.shared.retired_cv.notify_all();
                retire_guard.armed = false;
            }
        }));
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn make_shared(in_flight_flags: &[bool]) -> TransferPoolShared {
            TransferPoolShared {
                kind: TransferKind::Bulk {
                    transfer_size: 1024,
                },
                enable_submit: AtomicBool::new(false),
                device_dead: AtomicBool::new(false),
                in_flight: in_flight_flags
                    .iter()
                    .map(|&v| AtomicBool::new(v))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                submit_cancel_guard: Mutex::new(()),
                retired_cv: Condvar::new(),
                on_data: Mutex::new(Box::new(|_| {})),
            }
        }

        #[test]
        fn drain_in_flight_aborts_on_timeout_only_stall() {
            let shared = make_shared(&[true, false]);
            let mut calls = 0_usize;
            let drained = shared.drain_in_flight(Duration::from_millis(25), 20, || {
                calls += 1;
                if calls.is_multiple_of(2) {
                    Ok(())
                } else {
                    Err(rusb::Error::Timeout)
                }
            });
            assert!(!drained);
            assert!(shared.any_in_flight());
            assert!(calls >= 1);
        }

        #[test]
        fn drain_in_flight_resets_stall_timer_on_progress_and_succeeds() {
            let shared = make_shared(&[true, true]);
            let mut step = 0_usize;
            let drained = shared.drain_in_flight(Duration::from_millis(50), 5, || {
                step += 1;
                if step == 2 {
                    shared.in_flight[0].store(false, Ordering::Release);
                } else if step == 4 {
                    shared.in_flight[1].store(false, Ordering::Release);
                }
                Ok(())
            });
            assert!(drained);
            assert!(!shared.any_in_flight());
        }

        #[test]
        fn drain_in_flight_aborts_when_fatal_errors_interleave_with_timeouts() {
            let shared = make_shared(&[true]);
            let mut step = 0_usize;
            let drained = shared.drain_in_flight(Duration::from_secs(5), 3, || {
                step += 1;
                if step.is_multiple_of(2) {
                    Err(rusb::Error::Timeout)
                } else {
                    Err(rusb::Error::Io)
                }
            });
            assert!(!drained);
            assert_eq!(step, 5);
            assert!(shared.any_in_flight());
        }
    }
}

#[cfg(feature = "rusb")]
pub use rusb_impl::TransferPool;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn transfer_pool_config_defaults_and_env_overrides() {
        let defaults = TransferPoolConfig::default_for_platform(0x8400);
        assert_eq!(defaults.ir_pkt_size, 0x8400);
        assert!(defaults.rgb_num_xfers > 0 && defaults.rgb_xfer_size > 0);
        assert!(defaults.ir_num_xfers > 0 && defaults.ir_pkts_per_xfer > 0);
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            assert_eq!(defaults.rgb_num_xfers, 4);
            assert_eq!(defaults.rgb_xfer_size, 0x8_0000);
            assert_eq!(
                defaults.rgb_num_xfers * defaults.rgb_xfer_size,
                2 * 1024 * 1024
            );
        }

        let mut env = HashMap::new();
        env.insert("LIBFREENECT2_RGB_TRANSFER_SIZE", "32768");
        env.insert("LIBFREENECT2_RGB_TRANSFERS", "12");
        env.insert("LIBFREENECT2_IR_PACKETS", "16");
        env.insert("LIBFREENECT2_IR_TRANSFERS", "0"); // ignored invalid zero

        let custom =
            TransferPoolConfig::from_env_lookup(0xC000, |k| env.get(k).map(|s| (*s).to_owned()));
        assert_eq!(custom.rgb_xfer_size, 32_768);
        assert_eq!(custom.rgb_num_xfers, 12);
        assert_eq!(custom.ir_pkts_per_xfer, 16);
        assert_eq!(custom.ir_num_xfers, defaults.ir_num_xfers);
        assert_eq!(custom.ir_pkt_size, 0xC000);
    }
}
