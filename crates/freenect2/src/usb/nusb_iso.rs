#![allow(unsafe_code)]

//! Pure-Rust Linux `usbdevfs` isochronous IN transport for Kinect v2 under `--features nusb`.
//!
//! `nusb 0.2.9` exposes bulk and interrupt endpoints publicly without an isochronous endpoint API.
//! This module opens `/dev/bus/usb/<bus>/<addr>` for USB Interface `1` (`EP 0x84`) independently
//! of `nusb::Device`'s Interface `0` fd so `nusb`'s background epoll reaper never collides with
//! Interface `1` URBs.

use std::ffi::{c_int, c_uchar, c_uint, c_void};
use std::mem::size_of;
#[cfg(test)]
use std::mem::{align_of, offset_of};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use linux_raw_sys::ioctl::{
    USBDEVFS_CLAIMINTERFACE, USBDEVFS_DISCARDURB, USBDEVFS_DISCONNECT_CLAIM,
    USBDEVFS_REAPURBNDELAY, USBDEVFS_RELEASEINTERFACE, USBDEVFS_SETINTERFACE, USBDEVFS_SUBMITURB,
};
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fd::{AsFd, OwnedFd};
use rustix::fs::{Mode, OFlags, open};
use rustix::io::Errno;
use rustix::ioctl::{self, Getter, Ioctl, IoctlOutput, Opcode, Setter};
use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};

use crate::error::{Freenect2Error, UsbError};

const USBDEVFS_URB_TYPE_ISO: c_uchar = 0;
const USBDEVFS_URB_ISO_ASAP: c_uint = 0x02;
const USBDEVFS_DISCONNECT_CLAIM_EXCEPT_DRIVER: c_uint = 0x02;

const REAP_POLL_TIMEOUT: Timespec = Timespec {
    tv_sec: 0,
    tv_nsec: 20_000_000,
};

type DataCallback = Box<dyn FnMut(&[&[u8]]) + Send>;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UsbfsIsoPacketDesc {
    length: c_uint,
    actual_length: c_uint,
    status: c_uint,
}

#[repr(C)]
#[derive(Debug)]
struct UsbfsUrbHeader {
    ep_type: c_uchar,
    endpoint: c_uchar,
    status: c_int,
    flags: c_uint,
    buffer: *mut u8,
    buffer_length: c_int,
    actual_length: c_int,
    start_frame: c_int,
    number_of_packets: c_int,
    error_count: c_int,
    signr: c_uint,
    usercontext: *mut c_void,
}

#[repr(C)]
struct DetachAndClaim {
    interface: c_uint,
    flags: c_uint,
    driver: [c_uchar; 256],
}

#[repr(C)]
struct SetAltSetting {
    interface: c_int,
    alt_setting: c_int,
}

struct MutPassPtr<const OPCODE: Opcode, Input> {
    input: *mut Input,
}

impl<const OPCODE: Opcode, Input> MutPassPtr<OPCODE, Input> {
    const fn new(input: *mut Input) -> Self {
        Self { input }
    }
}

// SAFETY: `MutPassPtr` forwards `self.input` directly to the Linux kernel for a mutating
// `USBDEVFS_*` ioctl opcode (`USBDEVFS_SUBMITURB`, `USBDEVFS_DISCARDURB`); callers guarantee
// `self.input` points to valid pinned kernel ABI data.
unsafe impl<const OPCODE: Opcode, Input> Ioctl for MutPassPtr<OPCODE, Input> {
    type Output = ();
    const IS_MUTATING: bool = true;

    fn opcode(&self) -> Opcode {
        OPCODE
    }

    fn as_ptr(&mut self) -> *mut c_void {
        self.input.cast::<c_void>()
    }

    unsafe fn output_from_ptr(_: IoctlOutput, _: *mut c_void) -> rustix::io::Result<Self::Output> {
        Ok(())
    }
}

fn errno_to_freenect2(err: Errno) -> Freenect2Error {
    Freenect2Error::Usb(UsbError::from_io_error(&std::io::Error::from(err)))
}

/// Open `/dev/bus/usb/<bus:03>/<addr:03>` for exclusive Interface `1` (`0x84`) control & URBs.
pub(crate) fn open_usbfs_device(
    bus_number: u8,
    device_address: u8,
) -> Result<OwnedFd, Freenect2Error> {
    let path = format!("/dev/bus/usb/{bus_number:03}/{device_address:03}");
    open(path, OFlags::RDWR | OFlags::CLOEXEC, Mode::empty()).map_err(errno_to_freenect2)
}

/// Detach any non-`usbfs` kernel driver and claim `iface` on the `usbfs` file descriptor.
pub(crate) fn claim_interface<Fd: AsFd>(fd: Fd, iface: u8) -> Result<(), Freenect2Error> {
    let fd = fd.as_fd();
    let mut dc = DetachAndClaim {
        interface: c_uint::from(iface),
        flags: USBDEVFS_DISCONNECT_CLAIM_EXCEPT_DRIVER,
        driver: [0; 256],
    };
    dc.driver[..6].copy_from_slice(b"usbfs\0");

    // SAFETY: `fd` is an open `usbfs` fd and `DetachAndClaim` matches `struct usbdevfs_disconnect_claim`.
    let res = unsafe {
        let ctl = Setter::<{ USBDEVFS_DISCONNECT_CLAIM as Opcode }, DetachAndClaim>::new(dc);
        ioctl::ioctl(fd, ctl)
    };
    match res {
        Ok(()) => Ok(()),
        Err(Errno::NOTTY | Errno::NOSYS | Errno::INVAL) => {
            // SAFETY: Fallback to `USBDEVFS_CLAIMINTERFACE` with `c_uint` interface argument.
            unsafe {
                let ctl = Setter::<{ USBDEVFS_CLAIMINTERFACE as Opcode }, c_uint>::new(
                    c_uint::from(iface),
                );
                ioctl::ioctl(fd, ctl)
            }
            .map_err(errno_to_freenect2)
        }
        Err(err) => Err(errno_to_freenect2(err)),
    }
}

/// Release `iface` on the `usbfs` file descriptor.
pub(crate) fn release_interface<Fd: AsFd>(fd: Fd, iface: u8) -> Result<(), Freenect2Error> {
    // SAFETY: `fd` is an open `usbfs` fd and `c_uint` matches `USBDEVFS_RELEASEINTERFACE`.
    unsafe {
        let ctl =
            Setter::<{ USBDEVFS_RELEASEINTERFACE as Opcode }, c_uint>::new(c_uint::from(iface));
        ioctl::ioctl(fd, ctl)
    }
    .map_err(errno_to_freenect2)
}

/// Switch alternate setting on `iface` via `USBDEVFS_SETINTERFACE`.
pub(crate) fn set_interface<Fd: AsFd>(
    fd: Fd,
    iface: u8,
    alt_setting: u8,
) -> Result<(), Freenect2Error> {
    let arg = SetAltSetting {
        interface: c_int::from(iface),
        alt_setting: c_int::from(alt_setting),
    };
    // SAFETY: `fd` is an open `usbfs` fd and `SetAltSetting` matches `struct usbdevfs_setinterface`.
    unsafe {
        let ctl = Setter::<{ USBDEVFS_SETINTERFACE as Opcode }, SetAltSetting>::new(arg);
        ioctl::ioctl(fd, ctl)
    }
    .map_err(errno_to_freenect2)
}

unsafe fn submit_urb<Fd: AsFd>(fd: Fd, urb: *mut UsbfsUrbHeader) -> rustix::io::Result<()> {
    // SAFETY: Caller ensures `urb` is pinned, properly formatted, and stays alive until reaped.
    unsafe {
        let ctl = MutPassPtr::<{ USBDEVFS_SUBMITURB as Opcode }, UsbfsUrbHeader>::new(urb);
        ioctl::ioctl(fd, ctl)
    }
}

unsafe fn discard_urb<Fd: AsFd>(fd: Fd, urb: *mut UsbfsUrbHeader) -> rustix::io::Result<()> {
    // SAFETY: Caller passes a pointer to an active `UsbfsUrbHeader` previously submitted on `fd`.
    unsafe {
        let ctl = MutPassPtr::<{ USBDEVFS_DISCARDURB as Opcode }, UsbfsUrbHeader>::new(urb);
        ioctl::ioctl(fd, ctl)
    }
}

fn reap_urb_ndelay<Fd: AsFd>(fd: Fd) -> rustix::io::Result<*mut UsbfsUrbHeader> {
    // SAFETY: `USBDEVFS_REAPURBNDELAY` writes a previously submitted `urb` pointer on success.
    unsafe {
        let ctl = Getter::<{ USBDEVFS_REAPURBNDELAY as Opcode }, *mut UsbfsUrbHeader>::new();
        ioctl::ioctl(fd, ctl)
    }
}

/// Heap-allocated slice owned purely via a raw `*mut [T]` pointer (`Box::into_raw`).
///
/// Moving this wrapper by value never retags the pointee as `Unique`/`noalias` under
/// Stacked Borrows, preserving raw pointers registered with Linux `usbdevfs`.
struct RawHeapSlice<T> {
    ptr: NonNull<[T]>,
}

// SAFETY: `RawHeapSlice<T>` exclusively owns its heap allocation like `Box<[T]>`.
unsafe impl<T: Send> Send for RawHeapSlice<T> {}

impl<T> RawHeapSlice<T> {
    fn from_boxed_slice(boxed: Box<[T]>) -> Self {
        let raw = Box::into_raw(boxed);
        // SAFETY: `Box::into_raw` always returns a non-null pointer.
        let ptr = unsafe { NonNull::new_unchecked(raw) };
        Self { ptr }
    }

    const fn as_mut_ptr(&self) -> *mut T {
        self.ptr.as_ptr().cast::<T>()
    }

    fn leak(self) {
        std::mem::forget(self);
    }
}

impl<T> Drop for RawHeapSlice<T> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was created by `Box::into_raw` and is only dropped once no kernel
        // URB references this allocation.
        unsafe {
            drop(Box::from_raw(self.ptr.as_ptr()));
        }
    }
}

/// Backing payload buffer for one Linux `usbdevfs` isochronous URB.
///
/// Prefers zero-copy `usbdevfs` `mmap` (eliminating kernel `copy_to_user` of `~52 MB/s`),
/// automatically falling back to a raw-owned heap slice on `ENOMEM`/`EINVAL`/unsupported fds.
enum UrbBuffer {
    Mmap { ptr: NonNull<u8>, len: usize },
    Heap(RawHeapSlice<u8>),
}

// SAFETY: `UrbBuffer` exclusively owns either its `mmap` VMA or its `RawHeapSlice<u8>`.
unsafe impl Send for UrbBuffer {}

impl UrbBuffer {
    fn allocate<Fd: AsFd>(fd: Fd, len: usize, allow_mmap: bool) -> (Self, bool) {
        if allow_mmap && len > 0 {
            // SAFETY: `null_mut()` requests a kernel-chosen page-aligned coherent DMA mapping on
            // `fd`. Any failure (`ENOMEM` when `usbfs_memory_mb` is tight, `EINVAL`, `ENOSYS`,
            // non-`usbfs` fd) cleanly falls back to heap memory below.
            let mapped = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    ProtFlags::READ | ProtFlags::WRITE,
                    MapFlags::SHARED,
                    fd,
                    0,
                )
            };
            if let Ok(raw) = mapped
                && let Some(ptr) = NonNull::new(raw.cast::<u8>())
            {
                return (Self::Mmap { ptr, len }, true);
            }
        }
        (
            Self::Heap(RawHeapSlice::from_boxed_slice(
                vec![0_u8; len].into_boxed_slice(),
            )),
            false,
        )
    }

    #[cfg(test)]
    fn from_heap(boxed: Box<[u8]>) -> Self {
        Self::Heap(RawHeapSlice::from_boxed_slice(boxed))
    }

    const fn as_mut_ptr(&self) -> *mut u8 {
        match self {
            Self::Mmap { ptr, .. } => ptr.as_ptr(),
            Self::Heap(slice) => slice.as_mut_ptr(),
        }
    }

    #[cfg(test)]
    const fn is_mmap(&self) -> bool {
        matches!(self, Self::Mmap { .. })
    }

    fn leak(self) {
        std::mem::forget(self);
    }
}

impl Drop for UrbBuffer {
    fn drop(&mut self) {
        if let Self::Mmap { ptr, len } = *self {
            // SAFETY: `ptr` and `len` came directly from `rustix::mm::mmap` in `Self::allocate`,
            // and `Drop` only runs once the owning URB has retired from the kernel.
            let _ = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), len) };
        }
    }
}

/// Pinned allocation storing a `UsbfsUrbHeader` immediately followed by `num_packets`
/// `UsbfsIsoPacketDesc` elements in 8-byte-aligned `u64` storage, paired with its backing
/// DMA payload [`UrbBuffer`].
struct OwnedIsoUrb {
    storage: RawHeapSlice<u64>,
    data_buf: UrbBuffer,
    buf_ptr: *mut u8,
    num_packets: usize,
}

impl OwnedIsoUrb {
    fn new(
        index: usize,
        endpoint: u8,
        data_buf: UrbBuffer,
        xfer_len_i32: i32,
        num_packets: usize,
        packet_len_u32: u32,
    ) -> Result<Self, Freenect2Error> {
        let pkts_i32 =
            i32::try_from(num_packets).map_err(|_| Freenect2Error::Usb(UsbError::InvalidParam))?;
        let header_bytes = size_of::<UsbfsUrbHeader>();
        let descs_bytes = num_packets
            .checked_mul(size_of::<UsbfsIsoPacketDesc>())
            .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;
        let total_bytes = header_bytes
            .checked_add(descs_bytes)
            .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;
        let words = total_bytes.div_ceil(size_of::<u64>());
        let storage = RawHeapSlice::from_boxed_slice(vec![0_u64; words].into_boxed_slice());
        // Derive raw payload pointer once before storing `data_buf` so moving `OwnedIsoUrb`
        // never retags the backing allocation under Stacked/Tree Borrows.
        let buf_ptr = data_buf.as_mut_ptr();
        let owned = Self {
            storage,
            data_buf,
            buf_ptr,
            num_packets,
        };

        let hdr_ptr = owned.as_mut_ptr();
        // SAFETY: `storage` is 8-byte aligned and sized for `UsbfsUrbHeader` followed by
        // `num_packets` `UsbfsIsoPacketDesc` elements. Writing purely through raw pointers
        // avoids creating `&mut` retags that would invalidate sibling pointers cached in
        // `CancelState::urb_ptrs`.
        unsafe {
            hdr_ptr.write(UsbfsUrbHeader {
                ep_type: USBDEVFS_URB_TYPE_ISO,
                endpoint,
                status: 0,
                flags: USBDEVFS_URB_ISO_ASAP,
                buffer: buf_ptr,
                buffer_length: xfer_len_i32,
                actual_length: 0,
                start_frame: 0,
                number_of_packets: pkts_i32,
                error_count: 0,
                signr: 0,
                usercontext: std::ptr::without_provenance_mut(index),
            });
            let descs_base = hdr_ptr.add(1).cast::<UsbfsIsoPacketDesc>();
            for i in 0..num_packets {
                descs_base.add(i).write(UsbfsIsoPacketDesc {
                    length: packet_len_u32,
                    actual_length: 0,
                    status: 0,
                });
            }
        }
        Ok(owned)
    }

    const fn as_mut_ptr(&self) -> *mut UsbfsUrbHeader {
        self.storage.as_mut_ptr().cast::<UsbfsUrbHeader>()
    }

    const fn buf_ptr(&self) -> *mut u8 {
        self.buf_ptr
    }

    const fn iso_descs_ptr(&self) -> *mut UsbfsIsoPacketDesc {
        // SAFETY: `iso_frame_desc` starts immediately after `UsbfsUrbHeader` (offset `size_of::<UsbfsUrbHeader>()`,
        // 8-byte aligned on 64-bit / 4-byte aligned on 32-bit, >= `align_of::<UsbfsIsoPacketDesc>()`).
        unsafe { self.as_mut_ptr().add(1).cast::<UsbfsIsoPacketDesc>() }
    }

    #[cfg(test)]
    fn iso_descs(&self) -> &[UsbfsIsoPacketDesc] {
        // SAFETY: `storage` holds `num_packets` initialized `UsbfsIsoPacketDesc` entries after
        // `UsbfsUrbHeader`; test-only helper called when the URB is not submitted.
        unsafe { std::slice::from_raw_parts(self.iso_descs_ptr().cast_const(), self.num_packets) }
    }

    fn reset_for_resubmit(&self, packet_len_u32: u32) {
        let hdr_ptr = self.as_mut_ptr();
        let descs_base = self.iso_descs_ptr();
        // SAFETY: Caller only invokes this while the URB is retired (`in_flight == false`).
        // Writing through raw pointers preserves the Stacked Borrows provenance of
        // `CancelState::urb_ptrs[idx]` derived from `self.storage`.
        unsafe {
            std::ptr::addr_of_mut!((*hdr_ptr).status).write(0);
            std::ptr::addr_of_mut!((*hdr_ptr).actual_length).write(0);
            std::ptr::addr_of_mut!((*hdr_ptr).error_count).write(0);
            for i in 0..self.num_packets {
                let desc_ptr = descs_base.add(i);
                std::ptr::addr_of_mut!((*desc_ptr).length).write(packet_len_u32);
                std::ptr::addr_of_mut!((*desc_ptr).actual_length).write(0);
                std::ptr::addr_of_mut!((*desc_ptr).status).write(0);
            }
        }
    }

    fn leak(self) {
        self.storage.leak();
        self.data_buf.leak();
    }
}

/// Raw URB pointer shared with [`CancelState`] for lock-free-of-worker immediate cancellation.
struct UrbPtr(*mut UsbfsUrbHeader);

// SAFETY: `UrbPtr` points to a raw-owned `OwnedIsoUrb` allocation that stays live until after
// cancellation/drain (or is leaked if unretired) and is only passed to `USBDEVFS_DISCARDURB`
// while synchronized by `CancelState::submit_cancel_guard`.
unsafe impl Send for UrbPtr {}
unsafe impl Sync for UrbPtr {}

/// Dedicated cancel/submission coordination state separate from `WorkerState`'s outer mutex so
/// `disable_and_cancel()` can discard active URBs immediately while the worker is blocked in `poll`.
struct CancelState {
    ir_fd: Arc<OwnedFd>,
    urb_ptrs: Box<[UrbPtr]>,
    in_flight: Box<[AtomicBool]>,
    submit_cancel_guard: Mutex<()>,
}

impl CancelState {
    fn any_in_flight(&self) -> bool {
        self.in_flight
            .iter()
            .any(|flag| flag.load(Ordering::Acquire))
    }

    fn clear_all_in_flight(&self) {
        for flag in &self.in_flight {
            flag.store(false, Ordering::Release);
        }
    }

    fn discard_all_in_flight(&self) {
        let _guard = self
            .submit_cancel_guard
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (idx, urb_ptr) in self.urb_ptrs.iter().enumerate() {
            if self.in_flight[idx].load(Ordering::Acquire) {
                // SAFETY: `urb_ptr.0` belongs to an active submitted URB on `self.ir_fd`.
                let _ = unsafe { discard_urb(&*self.ir_fd, urb_ptr.0) };
            }
        }
    }
}

struct WorkerState {
    cancel: Arc<CancelState>,
    packet_size: usize,
    packet_len_u32: u32,
    urbs: Option<Vec<OwnedIsoUrb>>,
    enable_submit: Arc<AtomicBool>,
    device_dead: Arc<AtomicBool>,
    on_data: DataCallback,
}

impl WorkerState {
    fn reap_once(&mut self) -> Result<bool, Errno> {
        let urb_ptr = reap_urb_ndelay(&*self.cancel.ir_fd)?;
        if urb_ptr.is_null() {
            return Ok(true);
        }
        // SAFETY: Kernel returned a pointer to one of `self.urbs` previously submitted on `ir_fd`.
        // Read fields via raw pointer without creating references over kernel-shared URB storage.
        let (idx, urb_status) = unsafe { ((*urb_ptr).usercontext.addr(), (*urb_ptr).status) };
        let Some(urbs) = self.urbs.as_mut() else {
            return Ok(true);
        };
        if idx >= urbs.len() {
            return Ok(true);
        }
        self.cancel.in_flight[idx].store(false, Ordering::Release);

        // Linux `-errno` codes returned in `urb.status`.
        let cancelled = urb_status == -Errno::NOENT.raw_os_error()
            || urb_status == -Errno::CONNRESET.raw_os_error();
        let disconnected = urb_status == -Errno::NODEV.raw_os_error()
            || urb_status == -Errno::SHUTDOWN.raw_os_error();
        if disconnected || (cancelled && self.enable_submit.load(Ordering::Acquire)) {
            self.device_dead.store(true, Ordering::Release);
            return Ok(true);
        }

        if self.enable_submit.load(Ordering::Acquire) && !cancelled {
            let urb_buf_base = urbs[idx].buf_ptr();
            let descs_base = urbs[idx].iso_descs_ptr().cast_const();
            let num_packets = urbs[idx].num_packets;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut batch: [&[u8]; 64] = [&[]; 64];
                let mut count = 0_usize;
                for pkt_idx in 0..num_packets {
                    // SAFETY: `urbs[idx]` is retired (`in_flight[idx] == false`) and holds
                    // `num_packets` initialized `UsbfsIsoPacketDesc` descriptors.
                    let desc = unsafe { std::ptr::read(descs_base.add(pkt_idx)) };
                    if desc.status != 0 {
                        continue;
                    }
                    let actual = usize::try_from(desc.actual_length)
                        .unwrap_or(0)
                        .min(self.packet_size);
                    // SAFETY: `urbs[idx]` has been reaped (`in_flight[idx] == false`), so the
                    // kernel will not write its independent `UrbBuffer` until resubmission.
                    // Forward `actual == 0` verbatim for stream resync.
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            urb_buf_base.add(pkt_idx * self.packet_size).cast_const(),
                            actual,
                        )
                    };
                    batch[count] = slice;
                    count += 1;
                    if count == batch.len() {
                        (self.on_data)(&batch);
                        count = 0;
                    }
                }
                if count > 0 {
                    (self.on_data)(&batch[..count]);
                }
            }));
        }

        let _guard = self
            .cancel
            .submit_cancel_guard
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.enable_submit.load(Ordering::Acquire) || self.device_dead.load(Ordering::Acquire) {
            return Ok(true);
        }

        urbs[idx].reset_for_resubmit(self.packet_len_u32);
        let ptr = self.cancel.urb_ptrs[idx].0;
        // SAFETY: `urbs[idx]` is retired (`in_flight == false`), raw-owned inside `WorkerState`,
        // and its backing slice in `data_buf` stays valid until after cancel + drain.
        if let Err(err) = unsafe { submit_urb(&*self.cancel.ir_fd, ptr) } {
            if err == Errno::NODEV || err == Errno::NOENT {
                self.device_dead.store(true, Ordering::Release);
            }
        } else {
            self.cancel.in_flight[idx].store(true, Ordering::Release);
        }
        Ok(true)
    }

    fn run_until_stopped(&mut self) {
        while self.enable_submit.load(Ordering::Acquire)
            && !self.device_dead.load(Ordering::Acquire)
        {
            let mut fds = [PollFd::new(&*self.cancel.ir_fd, PollFlags::OUT)];
            match poll(&mut fds, Some(&REAP_POLL_TIMEOUT)) {
                Ok(_) | Err(Errno::INTR) => {}
                Err(err) => {
                    if err == Errno::NODEV {
                        self.device_dead.store(true, Ordering::Release);
                    }
                    break;
                }
            }
            let revents = fds[0].revents();
            let poll_error = revents.intersects(PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL);

            let mut reaped_any = false;
            loop {
                match self.reap_once() {
                    Ok(true) => {
                        reaped_any = true;
                    }
                    Err(Errno::NODEV) => {
                        self.device_dead.store(true, Ordering::Release);
                        self.cancel.clear_all_in_flight();
                        return;
                    }
                    Ok(false) | Err(_) => break,
                }
            }

            if (poll_error && !reaped_any) || !self.cancel.any_in_flight() {
                if self.enable_submit.load(Ordering::Acquire) {
                    self.device_dead.store(true, Ordering::Release);
                }
                break;
            }
        }
    }

    fn drain_remaining(&mut self) {
        for attempt in 0..20 {
            if !self.cancel.any_in_flight() {
                break;
            }
            let mut reaped_any = false;
            loop {
                match self.reap_once() {
                    Ok(_) => {
                        reaped_any = true;
                    }
                    Err(Errno::AGAIN | Errno::INTR) => break,
                    Err(Errno::NODEV) => {
                        self.device_dead.store(true, Ordering::Release);
                        self.cancel.clear_all_in_flight();
                        return;
                    }
                    Err(_) => {
                        // Leave `in_flight` flags intact so `Drop` leaks active URBs / `data_buf`
                        // rather than freeing memory still referenced by the kernel.
                        return;
                    }
                }
            }
            if !self.cancel.any_in_flight() || attempt == 19 {
                break;
            }
            let mut fds = [PollFd::new(&*self.cancel.ir_fd, PollFlags::OUT)];
            match poll(&mut fds, Some(&REAP_POLL_TIMEOUT)) {
                Ok(_) | Err(Errno::INTR) => {
                    let revents = fds[0].revents();
                    if revents.intersects(PollFlags::NVAL) {
                        return;
                    }
                    if revents.intersects(PollFlags::ERR | PollFlags::HUP) && !reaped_any {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
                Err(Errno::NODEV) => {
                    self.device_dead.store(true, Ordering::Release);
                    self.cancel.clear_all_in_flight();
                    return;
                }
                Err(_) => return,
            }
        }
        // Intentionally preserve `in_flight` flags if draining timed out so `Drop` leaks active
        // URBs and `data_buf` instead of causing a kernel UAF while `ir_fd` remains open.
    }
}

impl Drop for WorkerState {
    fn drop(&mut self) {
        if self.cancel.any_in_flight() {
            // Never free or unmap active kernel URBs / DMA buffers while `ir_fd` may remain open
            // in `NusbHandleTransport`; leak only still-in-flight URBs (plus their `UrbBuffer`s)
            // while releasing all retired URBs cleanly.
            if let Some(urbs) = self.urbs.take() {
                for (idx, urb) in urbs.into_iter().enumerate() {
                    if self.cancel.in_flight[idx].load(Ordering::Acquire) {
                        urb.leak();
                    }
                }
            }
        }
    }
}

// SAFETY: Raw pointers inside `OwnedIsoUrb` refer strictly to `RawHeapSlice` / `UrbBuffer`
// allocations owned inside `WorkerState`, never moved/retagged while submitted.
unsafe impl Send for WorkerState {}

/// Pre-allocated Linux `usbdevfs` isochronous IN transfer pool for Kinect v2 `0x84`.
pub(crate) struct NusbIsoPool {
    enable_submit: Arc<AtomicBool>,
    device_dead: Arc<AtomicBool>,
    cancel: Arc<CancelState>,
    state: Arc<Mutex<Option<WorkerState>>>,
    worker: Option<JoinHandle<()>>,
}

impl NusbIsoPool {
    pub(crate) fn allocate(
        ir_fd: Arc<OwnedFd>,
        endpoint: u8,
        num_transfers: usize,
        num_packets: usize,
        packet_size: usize,
        on_data: impl FnMut(&[&[u8]]) + Send + 'static,
    ) -> Result<Self, Freenect2Error> {
        if num_transfers == 0 || num_packets == 0 || packet_size == 0 {
            return Err(Freenect2Error::Usb(UsbError::InvalidParam));
        }
        let xfer_bytes = num_packets
            .checked_mul(packet_size)
            .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;
        let _ = num_transfers
            .checked_mul(xfer_bytes)
            .ok_or(Freenect2Error::Usb(UsbError::InvalidParam))?;
        let xfer_len_i32 =
            i32::try_from(xfer_bytes).map_err(|_| Freenect2Error::Usb(UsbError::InvalidParam))?;
        let packet_len_u32 =
            u32::try_from(packet_size).map_err(|_| Freenect2Error::Usb(UsbError::InvalidParam))?;

        let mut urbs = Vec::with_capacity(num_transfers);
        let mut urb_ptrs = Vec::with_capacity(num_transfers);
        let mut try_mmap = true;
        for idx in 0..num_transfers {
            let (data_buf, used_mmap) = UrbBuffer::allocate(&*ir_fd, xfer_bytes, try_mmap);
            if !used_mmap {
                try_mmap = false;
            }
            let urb = OwnedIsoUrb::new(
                idx,
                endpoint,
                data_buf,
                xfer_len_i32,
                num_packets,
                packet_len_u32,
            )?;
            urb_ptrs.push(UrbPtr(urb.as_mut_ptr()));
            urbs.push(urb);
        }

        let in_flight = (0..num_transfers)
            .map(|_| AtomicBool::new(false))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let enable_submit = Arc::new(AtomicBool::new(false));
        let device_dead = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(CancelState {
            ir_fd,
            urb_ptrs: urb_ptrs.into_boxed_slice(),
            in_flight,
            submit_cancel_guard: Mutex::new(()),
        });

        let worker_state = WorkerState {
            cancel: Arc::clone(&cancel),
            packet_size,
            packet_len_u32,
            urbs: Some(urbs),
            enable_submit: Arc::clone(&enable_submit),
            device_dead: Arc::clone(&device_dead),
            on_data: Box::new(on_data),
        };

        Ok(Self {
            enable_submit,
            device_dead,
            cancel,
            state: Arc::new(Mutex::new(Some(worker_state))),
            worker: None,
        })
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enable_submit.load(Ordering::Acquire)
    }

    pub(crate) fn is_device_dead(&self) -> bool {
        self.device_dead.load(Ordering::Acquire)
    }

    pub(crate) fn enable_and_submit(&mut self) -> Result<(), Freenect2Error> {
        if self.is_enabled() {
            return Ok(());
        }
        self.device_dead.store(false, Ordering::Release);

        let mut submitted = 0_usize;
        let (endpoint, urb_count) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| Freenect2Error::Usb(UsbError::Other("mutex poisoned".to_owned())))?;
            let Some(ws) = guard.as_mut() else {
                return Err(Freenect2Error::Usb(UsbError::InvalidParam));
            };
            let Some(urbs) = ws.urbs.as_mut() else {
                return Err(Freenect2Error::Usb(UsbError::InvalidParam));
            };
            let urb_count = urbs.len();
            let ep = urbs.first().map_or(0, |u| {
                // SAFETY: `OwnedIsoUrb` always stores a valid initialized header.
                unsafe { (*u.as_mut_ptr()).endpoint }
            });
            let _submit_guard = ws
                .cancel
                .submit_cancel_guard
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.enable_submit.store(true, Ordering::Release);

            let pkt_u32 = ws.packet_len_u32;
            for (idx, urb) in urbs.iter_mut().enumerate() {
                if ws.cancel.in_flight[idx].load(Ordering::Acquire) {
                    continue;
                }
                urb.reset_for_resubmit(pkt_u32);
                let ptr = ws.cancel.urb_ptrs[idx].0;
                // SAFETY: `urb` is raw-owned inside `WorkerState`, not currently in flight,
                // and `enable_submit` stays active until `disable_and_cancel()` discards/drains it.
                if unsafe { submit_urb(&*ws.cancel.ir_fd, ptr) }.is_ok() {
                    ws.cancel.in_flight[idx].store(true, Ordering::Release);
                    submitted += 1;
                }
            }
            (ep, urb_count)
        };

        if submitted == 0 && !self.cancel.any_in_flight() {
            self.enable_submit.store(false, Ordering::Release);
            return Err(Freenect2Error::TransferPoolSubmitFailed {
                endpoint,
                count: urb_count,
            });
        }

        let state_arc = Arc::clone(&self.state);
        match thread::Builder::new()
            .name("freenect2-nusb-ir".to_owned())
            .spawn(move || {
                let mut guard = state_arc.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(ws) = guard.as_mut() {
                    ws.run_until_stopped();
                }
            }) {
            Ok(handle) => {
                self.worker = Some(handle);
                Ok(())
            }
            Err(err) => {
                // Clean up all submitted URBs and clear `enable_submit` so a failed spawn
                // never leaks active kernel URBs or leaves the pool marked enabled.
                self.disable_and_cancel();
                Err(Freenect2Error::Usb(UsbError::from_io_error(&err)))
            }
        }
    }

    pub(crate) fn disable_and_cancel(&mut self) {
        if !self.is_enabled() && self.worker.is_none() && !self.cancel.any_in_flight() {
            return;
        }

        // Disable resubmission and discard all submitted URBs under `submit_cancel_guard`
        // (separate from `self.state`) so a worker blocked in `poll()` wakes immediately.
        {
            let _guard = self
                .cancel
                .submit_cancel_guard
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.enable_submit.store(false, Ordering::Release);
            for (idx, urb_ptr) in self.cancel.urb_ptrs.iter().enumerate() {
                if self.cancel.in_flight[idx].load(Ordering::Acquire) {
                    // SAFETY: `urb_ptr.0` belongs to an active submitted URB on `ir_fd`.
                    let _ = unsafe { discard_urb(&*self.cancel.ir_fd, urb_ptr.0) };
                }
            }
        }

        if let Some(join) = self.worker.take() {
            let _ = join.join();
        }

        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ws) = guard.as_mut() {
            self.cancel.discard_all_in_flight();
            ws.drain_remaining();
        }
    }
}

impl Drop for NusbIsoPool {
    fn drop(&mut self) {
        self.disable_and_cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usbfs_iso_urb_layout_matches_linux_kernel_abi() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(align_of::<UsbfsUrbHeader>(), align_of::<*mut c_void>());
        assert_eq!(size_of::<UsbfsIsoPacketDesc>(), 12);
        assert_eq!(align_of::<UsbfsIsoPacketDesc>(), 4);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<UsbfsUrbHeader>(), 56);
            assert_eq!(offset_of!(UsbfsUrbHeader, buffer), 16);
            assert_eq!(offset_of!(UsbfsUrbHeader, usercontext), 48);
        }
        #[cfg(target_pointer_width = "32")]
        {
            assert_eq!(size_of::<UsbfsUrbHeader>(), 44);
        }

        let data_buf = UrbBuffer::from_heap(vec![0_u8; 4096].into_boxed_slice());
        let urb = OwnedIsoUrb::new(3, 0x84, data_buf, 4096, 8, 512)?;
        assert_eq!(urb.iso_descs().len(), 8);
        assert_eq!(urb.iso_descs()[0].length, 512);
        assert_eq!(unsafe { &*urb.as_mut_ptr() }.usercontext.addr(), 3);
        Ok(())
    }

    #[test]
    fn owned_iso_urb_preserves_sibling_raw_provenance_across_moves_and_reset()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut urbs = Vec::with_capacity(2);
        let mut cached_ptrs = Vec::with_capacity(2);
        for idx in 0..2 {
            let data_buf = UrbBuffer::from_heap(vec![0_u8; 4096].into_boxed_slice());
            let urb = OwnedIsoUrb::new(idx, 0x84, data_buf, 4096, 8, 512)?;
            cached_ptrs.push(UrbPtr(urb.as_mut_ptr()));
            urbs.push(urb);
        }

        // Moving `urbs` (mirroring `WorkerState`) must not invalidate `cached_ptrs` or
        // `hdr.buffer` under Stacked/Tree Borrows.
        let moved = urbs;
        for (idx, urb) in moved.iter().enumerate() {
            let hdr_ptr = cached_ptrs[idx].0;
            // SAFETY: Simulating kernel writeback + worker reset through raw pointers only.
            unsafe {
                std::ptr::addr_of_mut!((*hdr_ptr).status).write(-5);
                std::ptr::addr_of_mut!((*hdr_ptr).actual_length).write(128);
                std::ptr::addr_of_mut!((*hdr_ptr).error_count).write(1);
                let descs = urb.iso_descs_ptr();
                std::ptr::addr_of_mut!((*descs.add(3)).actual_length).write(64);
                std::ptr::addr_of_mut!((*descs.add(3)).status).write(1);
            }
            urb.reset_for_resubmit(512);
            // SAFETY: Reading through the previously cached `CancelState`-style pointer after reset.
            unsafe {
                assert_eq!(std::ptr::addr_of!((*hdr_ptr).status).read(), 0);
                assert_eq!(std::ptr::addr_of!((*hdr_ptr).actual_length).read(), 0);
                assert_eq!(std::ptr::addr_of!((*hdr_ptr).error_count).read(), 0);
                assert_eq!(std::ptr::addr_of!((*hdr_ptr).endpoint).read(), 0x84);
                assert_eq!(
                    std::ptr::addr_of!((*hdr_ptr).usercontext).read().addr(),
                    idx
                );
                let buf = std::ptr::addr_of!((*hdr_ptr).buffer).read();
                assert_eq!(buf, urb.buf_ptr());
                buf.write(u8::try_from(idx + 1).unwrap_or(0));
                assert_eq!(buf.read(), u8::try_from(idx + 1).unwrap_or(0));
            }
            for desc in urb.iso_descs() {
                assert_eq!(desc.length, 512);
                assert_eq!(desc.actual_length, 0);
                assert_eq!(desc.status, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn urb_buffer_falls_back_to_heap_on_unmappable_fd_and_drops_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        // Heap path runs under Miri (Stacked & Tree Borrows + Strict Provenance) without OS syscalls.
        let (heap_direct, used_mmap_disabled) = UrbBuffer::allocate(std::io::stdin(), 4096, false);
        assert!(!used_mmap_disabled);
        assert!(!heap_direct.is_mmap());
        // SAFETY: `heap_direct` owns a 4096-byte heap allocation.
        unsafe {
            heap_direct.as_mut_ptr().write(0xA5);
            assert_eq!(heap_direct.as_mut_ptr().read(), 0xA5);
        }
        drop(heap_direct);

        // Live OS `mmap` fallback probe uses `open("/dev/null")` + `mmap(2)`, skipped under Miri isolation.
        #[cfg(not(miri))]
        {
            let dev_null = std::fs::File::open("/dev/null")?;
            let (buf, used_mmap) = UrbBuffer::allocate(&dev_null, 4096, true);
            assert!(!used_mmap);
            assert!(!buf.is_mmap());
            // SAFETY: `buf` owns a 4096-byte heap allocation.
            unsafe {
                buf.as_mut_ptr().write(0x5A);
                assert_eq!(buf.as_mut_ptr().read(), 0x5A);
            }
            drop(buf);
        }
        Ok(())
    }
}
