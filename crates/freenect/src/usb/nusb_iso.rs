#![allow(unsafe_code)]

//! Pure-Rust Linux `usbdevfs` Camera interface control and dual-endpoint (`0x82` depth + `0x81`
//! video) synchronous isochronous IN pump for Kinect v1 under `--features nusb`.

use std::ffi::{c_int, c_uchar, c_uint, c_void};
use std::mem::size_of;
#[cfg(test)]
use std::mem::{align_of, offset_of};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use linux_raw_sys::ioctl::{
    USBDEVFS_CLAIMINTERFACE, USBDEVFS_CONNECT, USBDEVFS_CONTROL, USBDEVFS_DISCARDURB,
    USBDEVFS_DISCONNECT, USBDEVFS_IOCTL, USBDEVFS_REAPURBNDELAY, USBDEVFS_RELEASEINTERFACE,
    USBDEVFS_SETINTERFACE, USBDEVFS_SUBMITURB,
};
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fd::{AsFd, OwnedFd};
use rustix::fs::{Mode, OFlags, open};
use rustix::io::Errno;
use rustix::ioctl::{self, Getter, Ioctl, IoctlOutput, Opcode, Setter};
use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};

use crate::error::{FreenectError, UsbError};
use crate::protocol::CAM_CMD_MAX_BUF;
use crate::usb::control::UsbControlIo;

const USBDEVFS_URB_TYPE_ISO: c_uchar = 0;
const USBDEVFS_URB_ISO_ASAP: c_uint = 0x02;

pub(crate) const DEPTH_STREAM_SLOT: usize = 0;
pub(crate) const VIDEO_STREAM_SLOT: usize = 1;

/// Maximum URBs reaped in a single `reap_available()` call so a slow user callback can never
/// livelock `process_events()`.
const MAX_REAP_PER_CALL: usize = 64;

const URB_SLOT_SHIFT: u32 = 8;
const URB_GEN_SHIFT: u32 = 16;
const URB_IDX_MASK: usize = 0xFF;
const URB_SLOT_MASK: usize = 0xFF;
const URB_GEN_MASK: usize = usize::MAX >> URB_GEN_SHIFT;

type PacketBatchCallback = Box<dyn FnMut(&[&[u8]]) + Send>;

const BATCH_STACK_CAP: usize = 32;
const INLINE_POLL_CAMS: usize = 4;

const fn encode_urb_tag(generation: usize, slot_idx: usize, urb_idx: usize) -> usize {
    ((generation & URB_GEN_MASK) << URB_GEN_SHIFT)
        | ((slot_idx & URB_SLOT_MASK) << URB_SLOT_SHIFT)
        | (urb_idx & URB_IDX_MASK)
}

const fn decode_urb_tag(tag: usize) -> (usize, usize, usize) {
    let generation = (tag >> URB_GEN_SHIFT) & URB_GEN_MASK;
    let slot_idx = (tag >> URB_SLOT_SHIFT) & URB_SLOT_MASK;
    let urb_idx = tag & URB_IDX_MASK;
    (generation, slot_idx, urb_idx)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UrbStatusKind {
    Ok,
    Cancelled,
    Disconnected,
    TransientError,
}

fn classify_urb_status(urb_status: c_int) -> UrbStatusKind {
    if urb_status == 0 {
        return UrbStatusKind::Ok;
    }
    let noent = -Errno::NOENT.raw_os_error();
    let connreset = -Errno::CONNRESET.raw_os_error();
    let nodev = -Errno::NODEV.raw_os_error();
    let shutdown = -Errno::SHUTDOWN.raw_os_error();

    if urb_status == noent || urb_status == connreset {
        UrbStatusKind::Cancelled
    } else if urb_status == nodev || urb_status == shutdown {
        UrbStatusKind::Disconnected
    } else {
        UrbStatusKind::TransientError
    }
}

#[derive(Debug, Clone, Copy)]
struct ReapBudget {
    max_urbs: usize,
    reaped: usize,
    deadline: Option<Instant>,
}

impl ReapBudget {
    const fn new(max_urbs: usize, deadline: Option<Instant>) -> Self {
        Self {
            max_urbs,
            reaped: 0,
            deadline,
        }
    }

    #[cfg(test)]
    fn can_continue(&self, now: Instant) -> bool {
        if self.reaped >= self.max_urbs {
            return false;
        }
        // Always permit at least one URB reap per call so a `poll()` that woke at the timeout
        // boundary still makes forward progress. Non-blocking `Duration::ZERO` drains pass
        // `deadline: None` and therefore drain all immediately ready URBs up to `max_urbs`.
        if self.reaped > 0
            && let Some(deadline) = self.deadline
            && now >= deadline
        {
            return false;
        }
        true
    }

    fn can_continue_now(&self) -> bool {
        if self.reaped >= self.max_urbs {
            return false;
        }
        if self.reaped > 0
            && let Some(deadline) = self.deadline
        {
            return Instant::now() < deadline;
        }
        true
    }

    const fn record_reap(&mut self) {
        self.reaped += 1;
    }
}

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
#[allow(non_snake_case)]
struct UsbfsCtrlTransfer {
    bRequestType: u8,
    bRequest: u8,
    wValue: u16,
    wIndex: u16,
    wLength: u16,
    timeout: u32,
    data: *mut c_void,
}

#[repr(C)]
struct UsbFsIoctl {
    interface: c_uint,
    ioctl_code: c_uint,
    data: *mut c_void,
}

#[repr(C)]
struct SetAltSetting {
    interface: c_int,
    alt_setting: c_int,
}

struct PassPtr<const OPCODE: Opcode, Input> {
    input: *mut Input,
}

impl<const OPCODE: Opcode, Input> PassPtr<OPCODE, Input> {
    const fn new(input: *mut Input) -> Self {
        Self { input }
    }
}

// SAFETY: `PassPtr` passes `self.input` verbatim to the specified kernel `USBDEVFS_*` ioctl;
// callers ensure `self.input` points to pinned ABI-compatible memory. `IS_MUTATING` is `true`
// because `USBDEVFS_SUBMITURB`/`DISCARDURB` register or update kernel-mutated URB state.
unsafe impl<const OPCODE: Opcode, Input> Ioctl for PassPtr<OPCODE, Input> {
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

struct MutTransfer<const OPCODE: Opcode, Input> {
    input: Input,
}

impl<const OPCODE: Opcode, Input> MutTransfer<OPCODE, Input> {
    const fn new(input: Input) -> Self {
        Self { input }
    }
}

// SAFETY: `USBDEVFS_CONTROL` reads/writes caller's data buffer and returns transferred byte count
// directly in the `ioctl()` return value (`r as usize`).
unsafe impl<const OPCODE: Opcode, Input> Ioctl for MutTransfer<OPCODE, Input> {
    type Output = usize;
    const IS_MUTATING: bool = true;

    fn opcode(&self) -> Opcode {
        OPCODE
    }

    fn as_ptr(&mut self) -> *mut c_void {
        (&raw mut self.input).cast::<c_void>()
    }

    unsafe fn output_from_ptr(r: IoctlOutput, _: *mut c_void) -> rustix::io::Result<Self::Output> {
        usize::try_from(r).map_err(|_| Errno::OVERFLOW)
    }
}

fn errno_to_freenect(err: Errno) -> FreenectError {
    FreenectError::Usb(UsbError::from_io_error(&std::io::Error::from(err)))
}

unsafe fn submit_urb<Fd: AsFd>(fd: Fd, urb: *mut UsbfsUrbHeader) -> rustix::io::Result<()> {
    // SAFETY: Caller keeps `urb` pinned and valid until `reap_urb_ndelay` retires it.
    unsafe {
        let ctl = PassPtr::<{ USBDEVFS_SUBMITURB as Opcode }, UsbfsUrbHeader>::new(urb);
        ioctl::ioctl(fd, ctl)
    }
}

unsafe fn discard_urb<Fd: AsFd>(fd: Fd, urb: *mut UsbfsUrbHeader) -> rustix::io::Result<()> {
    // SAFETY: Caller passes a pointer to a currently submitted `UsbfsUrbHeader`.
    unsafe {
        let ctl = PassPtr::<{ USBDEVFS_DISCARDURB as Opcode }, UsbfsUrbHeader>::new(urb);
        ioctl::ioctl(fd, ctl)
    }
}

fn reap_urb_ndelay<Fd: AsFd>(fd: Fd) -> rustix::io::Result<*mut UsbfsUrbHeader> {
    // SAFETY: `USBDEVFS_REAPURBNDELAY` writes a retired URB pointer or returns `EAGAIN`.
    unsafe {
        let ctl = Getter::<{ USBDEVFS_REAPURBNDELAY as Opcode }, *mut UsbfsUrbHeader>::new();
        ioctl::ioctl(fd, ctl)
    }
}

/// Heap-allocated slice owned purely via a raw `*mut [T]` pointer (`Box::into_raw`).
///
/// Moving this wrapper by value never retags the pointee as `Unique`/`noalias` under
/// Stacked/Tree Borrows, preserving raw pointers registered with Linux `usbdevfs`.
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
}

impl<T> Drop for RawHeapSlice<T> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was created by `Box::into_raw` and `SlotBacking` is only dropped
        // once no kernel URB references this allocation.
        unsafe {
            drop(Box::from_raw(self.ptr.as_ptr()));
        }
    }
}

/// Backing payload buffer for one Linux `usbdevfs` isochronous URB.
///
/// Prefers zero-copy `usbdevfs` `mmap` (eliminating per-URB kernel `alloc_pages` +
/// `copy_to_user` + `__free_pages` across Kinect v1 depth + video ISO streams), automatically
/// falling back to a raw-owned heap slice on `ENOMEM`/`EINVAL`/unsupported fds.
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
}

impl Drop for UrbBuffer {
    fn drop(&mut self) {
        if let Self::Mmap { ptr, len } = *self {
            // SAFETY: `ptr` and `len` came directly from `rustix::mm::mmap` in `Self::allocate`,
            // and `SlotBacking` is only dropped once every URB in the slot has retired from the
            // kernel (otherwise `stop_stream` intentionally leaks `Arc<SlotBacking>`).
            let _ = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), len) };
        }
    }
}

/// Heap-pinned `usbdevfs_urb` + trailing `iso_frame_desc[]` allocation paired with its per-URB
/// DMA payload [`UrbBuffer`], managed via raw pointers so moving the handle never retags
/// kernel-visible pointers under Stacked/Tree Borrows.
struct OwnedIsoUrb {
    storage: RawHeapSlice<u64>,
    _data_buf: UrbBuffer,
    buf_ptr: *mut u8,
    num_packets: usize,
}

impl OwnedIsoUrb {
    fn new(
        tag: usize,
        endpoint: u8,
        data_buf: UrbBuffer,
        xfer_len_i32: i32,
        num_packets: usize,
        packet_len_u32: u32,
    ) -> Result<Self, FreenectError> {
        let pkts_i32 =
            i32::try_from(num_packets).map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;
        let header_bytes = size_of::<UsbfsUrbHeader>();
        let descs_bytes = num_packets
            .checked_mul(size_of::<UsbfsIsoPacketDesc>())
            .ok_or(FreenectError::Usb(UsbError::InvalidParam))?;
        let total_bytes = header_bytes
            .checked_add(descs_bytes)
            .ok_or(FreenectError::Usb(UsbError::InvalidParam))?;
        let words = total_bytes.div_ceil(size_of::<u64>());
        let storage = RawHeapSlice::from_boxed_slice(vec![0_u64; words].into_boxed_slice());
        // Derive the payload pointer once before moving `data_buf` into `Self` so moving
        // `OwnedIsoUrb` never retags the backing allocation.
        let buf_ptr = data_buf.as_mut_ptr();
        let owned = Self {
            storage,
            _data_buf: data_buf,
            buf_ptr,
            num_packets,
        };

        let hdr_ptr = owned.as_ptr();
        // SAFETY: `storage` is 8-byte aligned and sized for `UsbfsUrbHeader` followed by
        // `num_packets` `UsbfsIsoPacketDesc` elements. Writing purely through raw pointers avoids
        // creating `&mut` retags over kernel-shared URB memory.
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
                usercontext: std::ptr::without_provenance_mut(tag),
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

    const fn as_ptr(&self) -> *mut UsbfsUrbHeader {
        self.storage.as_mut_ptr().cast::<UsbfsUrbHeader>()
    }

    const fn buf_ptr(&self) -> *mut u8 {
        self.buf_ptr
    }

    const fn iso_descs_ptr(&self) -> *mut UsbfsIsoPacketDesc {
        // SAFETY: `iso_frame_desc` immediately follows `UsbfsUrbHeader` inside the
        // `header_bytes + descs_bytes` allocation; 8-byte base alignment >= 4.
        unsafe { self.as_ptr().add(1).cast::<UsbfsIsoPacketDesc>() }
    }

    /// Borrow the trailing `iso_frame_desc` array for a retired (not in-flight) URB.
    ///
    /// # Safety
    ///
    /// Caller must ensure this URB is not currently in flight in the kernel and no concurrent
    /// mutable access to this URB exists.
    #[cfg(test)]
    unsafe fn iso_descs(&self) -> &[UsbfsIsoPacketDesc] {
        // SAFETY: `iso_frame_desc` immediately follows `UsbfsUrbHeader`; 8-byte base alignment >= 4.
        unsafe { std::slice::from_raw_parts(self.iso_descs_ptr().cast_const(), self.num_packets) }
    }

    /// Reset status and per-packet lengths on a retired URB before resubmission.
    ///
    /// # Safety
    ///
    /// Caller must hold `slots` mutex and guarantee this URB is not currently in flight.
    unsafe fn reset_for_resubmit(&self, packet_len_u32: u32) {
        let hdr = self.as_ptr();
        let descs_base = self.iso_descs_ptr();
        // SAFETY: Exclusive access to retired URB guaranteed by caller; write header and
        // descriptor fields purely via raw pointers so no `&mut` reference aliases sibling fields.
        unsafe {
            std::ptr::addr_of_mut!((*hdr).status).write(0);
            std::ptr::addr_of_mut!((*hdr).actual_length).write(0);
            std::ptr::addr_of_mut!((*hdr).error_count).write(0);
            for i in 0..self.num_packets {
                let desc_ptr = descs_base.add(i);
                std::ptr::addr_of_mut!((*desc_ptr).length).write(packet_len_u32);
                std::ptr::addr_of_mut!((*desc_ptr).actual_length).write(0);
                std::ptr::addr_of_mut!((*desc_ptr).status).write(0);
            }
        }
    }
}

/// Pinned kernel-visible URB + per-URB DMA buffer backing for a single stream slot.
///
/// Wrapped in `Arc` so `reap_available` can read a retired URB's independent [`UrbBuffer`] during
/// an unlocked user callback without racing `stop_stream`, and `stop_stream` can intentionally
/// leak `Arc<SlotBacking>` if any kernel URB failed to retire before timeout.
struct SlotBacking {
    pkt_len: usize,
    pkt_len_u32: u32,
    urbs: Box<[OwnedIsoUrb]>,
}

// SAFETY: `SlotBacking` owns heap-pinned `urbs` and each URB's independent `UrbBuffer` (`mmap`
// VMA or `RawHeapSlice<u8>`). Each URB `i` is accessed exclusively by either the kernel
// (`in_flight[i] == true`) or the single thread that reaped URB `i` (`in_flight[i] == false`).
unsafe impl Send for SlotBacking {}
// SAFETY: See above: disjoint per-URB ownership serialized by `USBDEVFS_REAPURBNDELAY` + `slots` mutex.
unsafe impl Sync for SlotBacking {}

struct StreamSlot {
    generation: usize,
    active: Arc<AtomicBool>,
    callback_panicked: AtomicBool,
    backing: Arc<SlotBacking>,
    in_flight: Box<[bool]>,
    on_packets: Arc<Mutex<PacketBatchCallback>>,
}

impl StreamSlot {
    fn any_in_flight(&self) -> bool {
        self.in_flight.iter().any(|&v| v)
    }

    fn clear_in_flight(&mut self) {
        self.in_flight.fill(false);
    }
}

/// Shared Linux `usbfs` camera subdevice handle owning Interface `0` control transfers and
/// multiplexed synchronous isochronous reaping across endpoints `0x82` (depth) and `0x81` (video).
pub(crate) struct UsbfsCameraHandle {
    fd: OwnedFd,
    detached_kernel_driver: bool,
    released: AtomicBool,
    device_dead: AtomicBool,
    next_generation: AtomicUsize,
    slots: Mutex<[Option<StreamSlot>; 2]>,
}

impl UsbfsCameraHandle {
    pub(crate) fn open_and_claim(
        bus_number: u8,
        device_address: u8,
    ) -> Result<Arc<Self>, FreenectError> {
        let path = format!("/dev/bus/usb/{bus_number:03}/{device_address:03}");
        let fd =
            open(path, OFlags::RDWR | OFlags::CLOEXEC, Mode::empty()).map_err(errno_to_freenect)?;

        // Try detaching kernel driver (`gspca_kinect`) if attached before claiming Interface 0.
        let detach_cmd = UsbFsIoctl {
            interface: 0,
            ioctl_code: USBDEVFS_DISCONNECT,
            data: std::ptr::null_mut(),
        };
        // SAFETY: `fd` is an open `usbfs` fd and `detach_cmd` matches `struct usbdevfs_ioctl`.
        let detached_kernel_driver = unsafe {
            let ctl = Setter::<{ USBDEVFS_IOCTL as Opcode }, UsbFsIoctl>::new(detach_cmd);
            ioctl::ioctl(&fd, ctl).is_ok()
        };

        // SAFETY: `fd` is an open `usbfs` fd and `0` is Interface 0 (`c_uint`).
        let claim_res = unsafe {
            let ctl = Setter::<{ USBDEVFS_CLAIMINTERFACE as Opcode }, c_uint>::new(0);
            ioctl::ioctl(&fd, ctl)
        };
        if let Err(err) = claim_res {
            if detached_kernel_driver {
                let attach_cmd = UsbFsIoctl {
                    interface: 0,
                    ioctl_code: USBDEVFS_CONNECT,
                    data: std::ptr::null_mut(),
                };
                // SAFETY: Roll back kernel driver detach when claiming interface 0 fails.
                let _ = unsafe {
                    let ctl = Setter::<{ USBDEVFS_IOCTL as Opcode }, UsbFsIoctl>::new(attach_cmd);
                    ioctl::ioctl(&fd, ctl)
                };
            }
            return Err(errno_to_freenect(err));
        }

        Ok(Arc::new(Self {
            fd,
            detached_kernel_driver,
            released: AtomicBool::new(false),
            device_dead: AtomicBool::new(false),
            next_generation: AtomicUsize::new(1),
            slots: Mutex::new([None, None]),
        }))
    }

    pub(crate) fn set_alternate_setting(&self, alt_setting: u8) -> Result<(), FreenectError> {
        let arg = SetAltSetting {
            interface: 0,
            alt_setting: c_int::from(alt_setting),
        };
        // SAFETY: `self.fd` is an open `usbfs` fd with Interface 0 claimed.
        unsafe {
            let ctl = Setter::<{ USBDEVFS_SETINTERFACE as Opcode }, SetAltSetting>::new(arg);
            ioctl::ioctl(&self.fd, ctl)
        }
        .map_err(errno_to_freenect)
    }

    pub(crate) fn detached_kernel_driver(&self) -> bool {
        self.detached_kernel_driver
    }

    pub(crate) fn is_device_dead(&self) -> bool {
        self.device_dead.load(Ordering::Acquire)
    }

    pub(crate) fn has_active_streams(&self) -> bool {
        let guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().flatten().any(StreamSlot::any_in_flight)
    }

    fn build_stream_slot(
        &self,
        slot_idx: usize,
        endpoint: u8,
        num_xfers: usize,
        pkts_per_xfer: usize,
        pkt_len: usize,
        on_packets: impl FnMut(&[&[u8]]) + Send + 'static,
    ) -> Result<(StreamSlot, Arc<AtomicBool>), FreenectError> {
        if slot_idx >= 2 || num_xfers == 0 || num_xfers > 256 || pkts_per_xfer == 0 || pkt_len == 0
        {
            return Err(FreenectError::Usb(UsbError::InvalidParam));
        }

        let xfer_bytes = pkts_per_xfer
            .checked_mul(pkt_len)
            .ok_or(FreenectError::Usb(UsbError::InvalidParam))?;
        let _ = num_xfers
            .checked_mul(xfer_bytes)
            .ok_or(FreenectError::Usb(UsbError::InvalidParam))?;
        let xfer_len_i32 =
            i32::try_from(xfer_bytes).map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;
        let pkt_len_u32 =
            u32::try_from(pkt_len).map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;

        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) & URB_GEN_MASK;
        let mut urbs = Vec::with_capacity(num_xfers);
        let mut try_mmap = true;
        for i in 0..num_xfers {
            let (data_buf, used_mmap) = UrbBuffer::allocate(&self.fd, xfer_bytes, try_mmap);
            if !used_mmap {
                try_mmap = false;
            }
            let tag = encode_urb_tag(generation, slot_idx, i);
            urbs.push(OwnedIsoUrb::new(
                tag,
                endpoint,
                data_buf,
                xfer_len_i32,
                pkts_per_xfer,
                pkt_len_u32,
            )?);
        }

        let active = Arc::new(AtomicBool::new(true));
        let backing = Arc::new(SlotBacking {
            pkt_len,
            pkt_len_u32,
            urbs: urbs.into_boxed_slice(),
        });
        let slot = StreamSlot {
            generation,
            active: Arc::clone(&active),
            callback_panicked: AtomicBool::new(false),
            backing,
            in_flight: vec![false; num_xfers].into_boxed_slice(),
            on_packets: Arc::new(Mutex::new(Box::new(on_packets))),
        };
        Ok((slot, active))
    }

    fn submit_initial_urbs(&self, slot: &mut StreamSlot) -> Result<(), (Errno, bool, usize)> {
        let mut submitted = 0_usize;
        let mut last_err: Option<Errno> = None;
        let mut disconnected = false;
        let mut fatal_err: Option<Errno> = None;

        for i in 0..slot.backing.urbs.len() {
            let ptr = slot.backing.urbs[i].as_ptr();
            // SAFETY: `slot.backing.urbs[i]` is heap-pinned and remains valid until
            // `stop_stream` retires it (or intentionally leaks it on drain timeout).
            match unsafe { submit_urb(&self.fd, ptr) } {
                Ok(()) => {
                    slot.in_flight[i] = true;
                    submitted += 1;
                }
                Err(err) => {
                    last_err = Some(err);
                    if err == Errno::NODEV || err == Errno::SHUTDOWN {
                        disconnected = true;
                        fatal_err = Some(err);
                        break;
                    }
                    if err != Errno::NOMEM {
                        fatal_err = Some(err);
                        break;
                    }
                }
            }
        }

        if submitted == 0 {
            return Err((last_err.unwrap_or(Errno::IO), disconnected, 0));
        }
        if let Some(err) = fatal_err {
            return Err((err, disconnected, submitted));
        }
        Ok(())
    }

    pub(crate) fn start_stream(
        &self,
        slot_idx: usize,
        endpoint: u8,
        num_xfers: usize,
        pkts_per_xfer: usize,
        pkt_len: usize,
        on_packets: impl FnMut(&[&[u8]]) + Send + 'static,
    ) -> Result<Arc<AtomicBool>, FreenectError> {
        let (slot, active) = self.build_stream_slot(
            slot_idx,
            endpoint,
            num_xfers,
            pkts_per_xfer,
            pkt_len,
            on_packets,
        )?;

        // Acquire `slots.lock()` BEFORE submitting any URB to prevent overwriting an active slot
        // (which would drop in-flight URBs) and to prevent racing `reap_available()` on the sibling slot.
        let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        if guard[slot_idx].is_some() {
            return Err(FreenectError::StreamAlreadyRunning(
                if slot_idx == DEPTH_STREAM_SLOT {
                    "depth"
                } else {
                    "video"
                },
            ));
        }

        guard[slot_idx] = Some(slot);
        let submit_res = match guard[slot_idx].as_mut() {
            Some(inserted) => self.submit_initial_urbs(inserted),
            None => Err((Errno::IO, false, 0)),
        };

        match submit_res {
            Ok(()) => Ok(active),
            Err((err, disconnected, submitted)) => {
                if submitted == 0 {
                    let _ = guard[slot_idx].take();
                    drop(guard);
                } else {
                    drop(guard);
                    self.stop_stream(slot_idx);
                }
                if disconnected {
                    self.device_dead.store(true, Ordering::Release);
                    return Err(FreenectError::DeviceDisconnected);
                }
                Err(errno_to_freenect(err))
            }
        }
    }

    pub(crate) fn stop_stream(&self, slot_idx: usize) {
        if slot_idx >= 2 {
            return;
        }
        {
            let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(slot) = guard[slot_idx].as_mut() {
                slot.active.store(false, Ordering::Release);
                for (i, &in_flight) in slot.in_flight.iter().enumerate() {
                    if in_flight {
                        let ptr = slot.backing.urbs[i].as_ptr();
                        // SAFETY: `ptr` is an active submitted URB belonging to `slot_idx`.
                        if let Err(Errno::NODEV) = unsafe { discard_urb(&self.fd, ptr) } {
                            self.device_dead.store(true, Ordering::Release);
                        }
                    }
                }
            } else {
                return;
            }
        }

        for _ in 0..100 {
            let done = {
                let guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
                guard[slot_idx].as_ref().is_none_or(|s| !s.any_in_flight())
            };
            if done {
                break;
            }
            let reap_deadline = Instant::now().checked_add(Duration::from_millis(50));
            let reap_res = self.reap_available(ReapBudget::new(MAX_REAP_PER_CALL, reap_deadline));
            let done_now = {
                let guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
                guard[slot_idx].as_ref().is_none_or(|s| !s.any_in_flight())
            };
            if done_now || matches!(reap_res, Err(FreenectError::DeviceDisconnected)) {
                break;
            }
            let ts = Timespec {
                tv_sec: 0,
                tv_nsec: 10_000_000,
            };
            let mut fds = [PollFd::new(&self.fd, PollFlags::OUT)];
            let _ = poll(&mut fds, Some(&ts));
        }

        let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = guard[slot_idx].take()
            && slot.any_in_flight()
        {
            // One or more kernel URBs did not retire before the drain timeout.
            // NEVER drop `slot.backing` (`urbs` + `data_buf`) while the kernel still holds
            // pointers to them: intentionally leak `slot.backing` rather than causing kernel UAF.
            std::mem::forget(slot.backing);
        }
    }

    pub(crate) fn pump_events(&self, timeout: Option<Duration>) -> Result<(), FreenectError> {
        if !self.has_active_streams() {
            return Ok(());
        }

        // Non-blocking drain (`Some(Duration::ZERO)`): skip `poll()` completely and reap all
        // immediately completed URBs until `EAGAIN` (capped at `MAX_REAP_PER_CALL`) so render-loop
        // callers never starve when multiple URBs complete between polls.
        if timeout == Some(Duration::ZERO) {
            return self.reap_available(ReapBudget::new(MAX_REAP_PER_CALL, None));
        }

        let start = Instant::now();
        let deadline = timeout.and_then(|dur| start.checked_add(dur));
        let ts = duration_to_timespec(timeout);
        let mut fds = [PollFd::new(&self.fd, PollFlags::OUT)];
        match poll(&mut fds, Some(&ts)) {
            Ok(0) => return Ok(()),
            Ok(_) => {
                let revents = fds[0].revents();
                if !revents
                    .intersects(PollFlags::OUT | PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL)
                {
                    return Ok(());
                }
            }
            Err(Errno::INTR) => {}
            Err(Errno::NODEV) => {
                self.device_dead.store(true, Ordering::Release);
                return Err(FreenectError::DeviceDisconnected);
            }
            Err(err) => return Err(errno_to_freenect(err)),
        }

        self.reap_available(ReapBudget::new(MAX_REAP_PER_CALL, deadline))
    }

    /// Poll and reap pending isochronous events across one or more open `UsbfsCameraHandle`s
    /// (used by `FreenectContext::process_events` under `UsbBackend::Nusb`).
    pub(crate) fn pump_multiple(
        cameras: &[Arc<Self>],
        timeout: Option<Duration>,
    ) -> Result<(), FreenectError> {
        if let [cam] = cameras {
            if cam.has_active_streams() {
                cam.pump_events(timeout)?;
            }
            if cam.is_device_dead() {
                return Err(FreenectError::DeviceDisconnected);
            }
            return Ok(());
        }

        // Stack fast path for up to `INLINE_POLL_CAMS` cameras (covers single/dual/quad Kinect v1
        // without any per-poll heap allocations).
        let mut inline_cams: [Option<&Arc<Self>>; INLINE_POLL_CAMS] = [None; INLINE_POLL_CAMS];
        let mut inline_len = 0_usize;
        let mut overflow_cams: Option<Vec<&Arc<Self>>> = None;

        for cam in cameras {
            if !cam.has_active_streams() {
                continue;
            }
            if let Some(vec) = overflow_cams.as_mut() {
                vec.push(cam);
            } else if inline_len < INLINE_POLL_CAMS {
                inline_cams[inline_len] = Some(cam);
                inline_len += 1;
            } else {
                let mut vec = Vec::with_capacity(cameras.len());
                for slot in inline_cams.iter().flatten() {
                    vec.push(*slot);
                }
                vec.push(cam);
                overflow_cams = Some(vec);
            }
        }

        if inline_len == 0 && overflow_cams.is_none() {
            if cameras.iter().any(|cam| cam.is_device_dead()) {
                return Err(FreenectError::DeviceDisconnected);
            }
            return Ok(());
        }
        if overflow_cams.is_none()
            && inline_len == 1
            && let Some(cam) = inline_cams[0]
        {
            cam.pump_events(timeout)?;
            if cam.is_device_dead() {
                return Err(FreenectError::DeviceDisconnected);
            }
            return Ok(());
        }

        if timeout == Some(Duration::ZERO) {
            return if let Some(active_cams) = overflow_cams {
                Self::reap_nonblocking_slice(&active_cams)
            } else {
                Self::reap_nonblocking_slice(
                    &Self::materialize_inline_refs(cameras, &inline_cams, inline_len)[..inline_len],
                )
            };
        }

        let start = Instant::now();
        let deadline = timeout.and_then(|dur| start.checked_add(dur));
        let ts = duration_to_timespec(timeout);

        if let Some(active_cams) = overflow_cams {
            let mut fds: Vec<PollFd<'_>> = active_cams
                .iter()
                .map(|cam| PollFd::new(&cam.fd, PollFlags::OUT))
                .collect();
            Self::poll_and_reap_slice(&active_cams, &mut fds, ts, deadline)
        } else {
            let active_refs = Self::materialize_inline_refs(cameras, &inline_cams, inline_len);
            let mut fds_arr: [PollFd<'_>; INLINE_POLL_CAMS] = [
                PollFd::new(&active_refs[0].fd, PollFlags::OUT),
                PollFd::new(&active_refs[1].fd, PollFlags::OUT),
                PollFd::new(&active_refs[2.min(inline_len - 1)].fd, PollFlags::OUT),
                PollFd::new(&active_refs[3.min(inline_len - 1)].fd, PollFlags::OUT),
            ];
            Self::poll_and_reap_slice(
                &active_refs[..inline_len],
                &mut fds_arr[..inline_len],
                ts,
                deadline,
            )
        }
    }

    fn materialize_inline_refs<'a>(
        cameras: &'a [Arc<Self>],
        inline_cams: &[Option<&'a Arc<Self>>; INLINE_POLL_CAMS],
        inline_len: usize,
    ) -> [&'a Arc<Self>; INLINE_POLL_CAMS] {
        let mut active_refs: [&Arc<Self>; INLINE_POLL_CAMS] = [&cameras[0]; INLINE_POLL_CAMS];
        for (dst, src) in active_refs[..inline_len]
            .iter_mut()
            .zip(inline_cams[..inline_len].iter())
        {
            if let Some(cam) = *src {
                *dst = cam;
            }
        }
        active_refs
    }

    fn reap_nonblocking_slice(active_cams: &[&Arc<Self>]) -> Result<(), FreenectError> {
        let mut disconnected = false;
        for cam in active_cams {
            match cam.reap_available(ReapBudget::new(MAX_REAP_PER_CALL, None)) {
                Ok(()) => {}
                Err(FreenectError::DeviceDisconnected) => disconnected = true,
                Err(err) => return Err(err),
            }
            if cam.is_device_dead() {
                disconnected = true;
            }
        }
        if disconnected {
            return Err(FreenectError::DeviceDisconnected);
        }
        Ok(())
    }

    fn poll_and_reap_slice(
        active_cams: &[&Arc<Self>],
        fds: &mut [PollFd<'_>],
        ts: Timespec,
        deadline: Option<Instant>,
    ) -> Result<(), FreenectError> {
        match poll(fds, Some(&ts)) {
            Ok(0) => return Ok(()),
            Ok(_) | Err(Errno::INTR) => {}
            Err(Errno::NODEV) => return Err(FreenectError::DeviceDisconnected),
            Err(err) => return Err(errno_to_freenect(err)),
        }

        let mut disconnected = false;
        for (cam, pfd) in active_cams.iter().zip(fds.iter()) {
            let revents = pfd.revents();
            if revents.intersects(PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL)
                || revents.contains(PollFlags::OUT)
            {
                match cam.reap_available(ReapBudget::new(MAX_REAP_PER_CALL, deadline)) {
                    Ok(()) => {}
                    Err(FreenectError::DeviceDisconnected) => disconnected = true,
                    Err(err) => return Err(err),
                }
            }
            if cam.is_device_dead() {
                disconnected = true;
            }
        }

        if disconnected {
            return Err(FreenectError::DeviceDisconnected);
        }
        Ok(())
    }

    fn resubmit_slot_urb(&self, slot: &mut StreamSlot, urb_idx: usize) {
        let pkt_len_u32 = slot.backing.pkt_len_u32;
        // SAFETY: `self.slots.lock()` is held and `slot.in_flight[urb_idx]` is `false` (just
        // reaped exclusively by this thread), so neither the kernel nor another thread accesses it.
        unsafe {
            slot.backing.urbs[urb_idx].reset_for_resubmit(pkt_len_u32);
        }
        let ptr = slot.backing.urbs[urb_idx].as_ptr();
        // SAFETY: `urb_idx` retired (`in_flight == false`) and `slot.backing` remains pinned.
        if let Err(err) = unsafe { submit_urb(&self.fd, ptr) } {
            if err == Errno::NODEV || err == Errno::NOENT || err == Errno::SHUTDOWN {
                self.device_dead.store(true, Ordering::Release);
            }
        } else {
            slot.in_flight[urb_idx] = true;
        }
    }

    fn reap_available(&self, mut budget: ReapBudget) -> Result<(), FreenectError> {
        while budget.can_continue_now() {
            let urb_ptr = match reap_urb_ndelay(&self.fd) {
                Ok(ptr) => ptr,
                Err(Errno::AGAIN | Errno::INTR) => return Ok(()),
                Err(Errno::NODEV) => {
                    self.device_dead.store(true, Ordering::Release);
                    let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
                    for slot in guard.iter_mut().flatten() {
                        slot.clear_in_flight();
                    }
                    return Err(FreenectError::DeviceDisconnected);
                }
                Err(err) => return Err(errno_to_freenect(err)),
            };
            if urb_ptr.is_null() {
                return Ok(());
            }
            budget.record_reap();

            // SAFETY: Kernel returned a pointer to one of our pinned `OwnedIsoUrb`s (even for a
            // previously timed-out/leaked slot, `SlotBacking` remains valid in memory). Read
            // fields through raw pointers so we never narrow provenance over trailing descriptors.
            let (tag, urb_status) = unsafe {
                (
                    std::ptr::addr_of!((*urb_ptr).usercontext).read().addr(),
                    std::ptr::addr_of!((*urb_ptr).status).read(),
                )
            };
            let (tag_gen, slot_idx, urb_idx) = decode_urb_tag(tag);

            // Phase 1: Validate slot generation + pointer identity under `slots.lock()`, mark the
            // URB retired, and clone `Arc` handles for unlocked user callback dispatch.
            let callback_job = {
                let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
                let Some(slot) = guard.get_mut(slot_idx).and_then(Option::as_mut) else {
                    continue;
                };
                if slot.generation != tag_gen
                    || urb_idx >= slot.backing.urbs.len()
                    || slot.backing.urbs[urb_idx].as_ptr() != urb_ptr
                {
                    // Stale URB from a previously timed-out/leaked slot generation: safely ignore.
                    continue;
                }
                slot.in_flight[urb_idx] = false;

                let status_kind = classify_urb_status(urb_status);
                let active = slot.active.load(Ordering::Acquire);
                if status_kind == UrbStatusKind::Disconnected
                    || (status_kind == UrbStatusKind::Cancelled && active)
                {
                    self.device_dead.store(true, Ordering::Release);
                    continue;
                }

                if !active
                    || status_kind == UrbStatusKind::Cancelled
                    || slot.callback_panicked.load(Ordering::Acquire)
                {
                    continue;
                }

                // Transient errors (`urb_status != 0` other than cancel/disconnect) skip callback
                // and resubmit immediately, matching `usb_libusb10.c:795`.
                if status_kind != UrbStatusKind::Ok {
                    self.resubmit_slot_urb(slot, urb_idx);
                    continue;
                }

                (Arc::clone(&slot.backing), Arc::clone(&slot.on_packets))
            };

            // Phase 2: Invoke user callback WITHOUT holding `self.slots.lock()`, catching panics
            // so `slots` is never poisoned and `stop_stream` can always drain cleanly.
            let (backing, on_packets) = callback_job;
            let callback_failed = invoke_urb_callback(&backing, &on_packets, urb_idx);
            drop(backing);
            drop(on_packets);

            // Phase 3: Re-acquire `slots.lock()` and resubmit if this exact generation is still
            // active and the callback did not panic.
            let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(slot) = guard.get_mut(slot_idx).and_then(Option::as_mut) else {
                continue;
            };
            if slot.generation != tag_gen
                || urb_idx >= slot.backing.urbs.len()
                || slot.backing.urbs[urb_idx].as_ptr() != urb_ptr
            {
                continue;
            }
            if callback_failed {
                slot.callback_panicked.store(true, Ordering::Release);
                continue;
            }
            if slot.active.load(Ordering::Acquire)
                && !slot.callback_panicked.load(Ordering::Acquire)
            {
                self.resubmit_slot_urb(slot, urb_idx);
            }
        }
        Ok(())
    }

    pub(crate) fn release_and_reattach(&self) {
        if self.released.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut guard = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            for slot in guard.iter_mut().flatten() {
                slot.active.store(false, Ordering::Release);
            }
        }
        self.stop_stream(DEPTH_STREAM_SLOT);
        self.stop_stream(VIDEO_STREAM_SLOT);

        // SAFETY: Releases Interface 0 claimed in `open_and_claim`.
        let _ = unsafe {
            let ctl = Setter::<{ USBDEVFS_RELEASEINTERFACE as Opcode }, c_uint>::new(0);
            ioctl::ioctl(&self.fd, ctl)
        };
        if self.detached_kernel_driver {
            let attach_cmd = UsbFsIoctl {
                interface: 0,
                ioctl_code: USBDEVFS_CONNECT,
                data: std::ptr::null_mut(),
            };
            // SAFETY: Reattaches kernel driver detached during open.
            let _ = unsafe {
                let ctl = Setter::<{ USBDEVFS_IOCTL as Opcode }, UsbFsIoctl>::new(attach_cmd);
                ioctl::ioctl(&self.fd, ctl)
            };
        }
    }
}

impl Drop for UsbfsCameraHandle {
    fn drop(&mut self) {
        self.release_and_reattach();
    }
}

fn invoke_urb_callback(
    backing: &SlotBacking,
    on_packets: &Mutex<PacketBatchCallback>,
    urb_idx: usize,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Ok(mut cb) = on_packets.lock() else {
            return true;
        };
        let urb = &backing.urbs[urb_idx];
        let urb_buf_base = urb.buf_ptr().cast_const();
        let descs_base = urb.iso_descs_ptr().cast_const();
        let mut batch: [&[u8]; BATCH_STACK_CAP] = [&[]; BATCH_STACK_CAP];
        let mut count = 0_usize;

        for pkt_idx in 0..urb.num_packets {
            // SAFETY: `urb_idx` is retired (`in_flight == false`) and `backing` is kept alive
            // by our `Arc<SlotBacking>` clone; no other code mutates `urbs[urb_idx]` until we
            // re-acquire `slots` and resubmit it.
            let desc = unsafe { std::ptr::read(descs_base.add(pkt_idx)) };
            if desc.status != 0 {
                continue;
            }
            let actual = usize::try_from(desc.actual_length)
                .unwrap_or(0)
                .min(backing.pkt_len);
            if actual > 0 {
                // SAFETY: `pkt_idx * backing.pkt_len + actual <= urb.num_packets * backing.pkt_len`
                // and `urb_idx` is not in flight in the kernel while reading its independent
                // `UrbBuffer`.
                let pkt = unsafe {
                    std::slice::from_raw_parts(urb_buf_base.add(pkt_idx * backing.pkt_len), actual)
                };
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
        false
    }))
    .unwrap_or(true)
}

fn duration_to_timespec(timeout: Option<Duration>) -> Timespec {
    timeout.map_or(
        Timespec {
            tv_sec: 0,
            tv_nsec: 50_000_000,
        },
        |dur| Timespec {
            tv_sec: i64::try_from(dur.as_secs()).unwrap_or(i64::MAX),
            tv_nsec: i64::from(dur.subsec_nanos()),
        },
    )
}

impl UsbControlIo for UsbfsCameraHandle {
    fn write_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        if (request_type & 0x80) != 0 {
            return Err(FreenectError::Usb(UsbError::InvalidParam));
        }
        let w_length =
            u16::try_from(data.len()).map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;
        let timeout_ms = u32::try_from(timeout.as_millis())
            .map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;
        let mut stack_buf = [0_u8; CAM_CMD_MAX_BUF];
        let mut heap_buf = Vec::new();
        let data_ptr = if data.is_empty() {
            std::ptr::null_mut()
        } else if data.len() <= stack_buf.len() {
            stack_buf[..data.len()].copy_from_slice(data);
            stack_buf.as_mut_ptr().cast::<c_void>()
        } else {
            heap_buf.extend_from_slice(data);
            heap_buf.as_mut_ptr().cast::<c_void>()
        };
        let xfer = UsbfsCtrlTransfer {
            bRequestType: request_type,
            bRequest: request,
            wValue: value,
            wIndex: index,
            wLength: w_length,
            timeout: timeout_ms,
            data: data_ptr,
        };
        // SAFETY: `self.fd` is an open `usbfs` fd and `stack_buf`/`heap_buf` stays alive across synchronous ioctl.
        unsafe {
            let ctl = MutTransfer::<{ USBDEVFS_CONTROL as Opcode }, UsbfsCtrlTransfer>::new(xfer);
            ioctl::ioctl(&self.fd, ctl)
        }
        .map_err(errno_to_freenect)
    }

    fn read_control(
        &self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, FreenectError> {
        if (request_type & 0x80) == 0 {
            return Err(FreenectError::Usb(UsbError::InvalidParam));
        }
        let w_length =
            u16::try_from(buf.len()).map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;
        let timeout_ms = u32::try_from(timeout.as_millis())
            .map_err(|_| FreenectError::Usb(UsbError::InvalidParam))?;
        let xfer = UsbfsCtrlTransfer {
            bRequestType: request_type,
            bRequest: request,
            wValue: value,
            wIndex: index,
            wLength: w_length,
            timeout: timeout_ms,
            data: if buf.is_empty() {
                std::ptr::null_mut()
            } else {
                buf.as_mut_ptr().cast::<c_void>()
            },
        };
        // SAFETY: `self.fd` is an open `usbfs` fd and `buf` covers `w_length` writable bytes.
        unsafe {
            let ctl = MutTransfer::<{ USBDEVFS_CONTROL as Opcode }, UsbfsCtrlTransfer>::new(xfer);
            ioctl::ioctl(&self.fd, ctl)
        }
        .map_err(errno_to_freenect)
    }

    fn write_bulk(
        &self,
        _endpoint: u8,
        _data: &[u8],
        _timeout: Duration,
    ) -> Result<usize, FreenectError> {
        Err(FreenectError::Usb(UsbError::NotSupported))
    }

    fn read_bulk(
        &self,
        _endpoint: u8,
        _buf: &mut [u8],
        _timeout: Duration,
    ) -> Result<usize, FreenectError> {
        Err(FreenectError::Usb(UsbError::NotSupported))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usbfs_camera_abi_layouts_match_linux_headers() {
        assert_eq!(size_of::<UsbfsIsoPacketDesc>(), 12);
        assert_eq!(align_of::<UsbfsIsoPacketDesc>(), 4);
        assert_eq!(align_of::<UsbfsUrbHeader>(), align_of::<*mut c_void>());
        assert_eq!(align_of::<UsbfsCtrlTransfer>(), align_of::<*mut c_void>());
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<UsbfsUrbHeader>(), 56);
            assert_eq!(offset_of!(UsbfsUrbHeader, usercontext), 48);
            assert_eq!(size_of::<UsbfsCtrlTransfer>(), 24);
            assert_eq!(offset_of!(UsbfsCtrlTransfer, timeout), 8);
            assert_eq!(offset_of!(UsbfsCtrlTransfer, data), 16);
        }
        #[cfg(target_pointer_width = "32")]
        {
            assert_eq!(size_of::<UsbfsUrbHeader>(), 44);
            assert_eq!(size_of::<UsbfsCtrlTransfer>(), 16);
        }
    }

    #[test]
    fn urb_status_classification_uses_errno_constants() {
        assert_eq!(classify_urb_status(0), UrbStatusKind::Ok);
        assert_eq!(
            classify_urb_status(-Errno::NOENT.raw_os_error()),
            UrbStatusKind::Cancelled
        );
        assert_eq!(
            classify_urb_status(-Errno::CONNRESET.raw_os_error()),
            UrbStatusKind::Cancelled
        );
        assert_eq!(
            classify_urb_status(-Errno::NODEV.raw_os_error()),
            UrbStatusKind::Disconnected
        );
        assert_eq!(
            classify_urb_status(-Errno::SHUTDOWN.raw_os_error()),
            UrbStatusKind::Disconnected
        );
        assert_eq!(
            classify_urb_status(-Errno::PROTO.raw_os_error()),
            UrbStatusKind::TransientError
        );
    }

    #[test]
    fn urb_tag_roundtrips_generation_slot_and_index() {
        let tag = encode_urb_tag(42, VIDEO_STREAM_SLOT, 15);
        assert_eq!(decode_urb_tag(tag), (42, VIDEO_STREAM_SLOT, 15));

        let stale_tag = encode_urb_tag(41, VIDEO_STREAM_SLOT, 15);
        assert_ne!(decode_urb_tag(stale_tag).0, 42);
    }

    #[test]
    fn reap_budget_enforces_iteration_cap_and_deadline() {
        let now = Instant::now();

        // Elapsed deadline still permits one reap for forward progress after a timed poll().
        let mut elapsed_budget = ReapBudget::new(64, Some(now));
        assert!(elapsed_budget.can_continue(now));
        elapsed_budget.record_reap();
        assert!(!elapsed_budget.can_continue(now));

        // Non-blocking `Duration::ZERO` drain passes `deadline: None` and drains up to `max_urbs`.
        let mut nonblocking = ReapBudget::new(MAX_REAP_PER_CALL, None);
        for _ in 0..MAX_REAP_PER_CALL {
            assert!(nonblocking.can_continue(now));
            nonblocking.record_reap();
        }
        assert!(!nonblocking.can_continue(now));

        // Without deadline, still caps at max_urbs.
        let mut capped = ReapBudget::new(3, None);
        for _ in 0..3 {
            assert!(capped.can_continue(now));
            capped.record_reap();
        }
        assert!(!capped.can_continue(now));

        // Future deadline allows multiple reaps until deadline is reached.
        let future = now + Duration::from_millis(20);
        let mut timed = ReapBudget::new(64, Some(future));
        assert!(timed.can_continue(now));
        timed.record_reap();
        assert!(timed.can_continue(now + Duration::from_millis(5)));
        timed.record_reap();
        assert!(!timed.can_continue(future));
    }

    #[test]
    fn owned_iso_urb_and_urb_buffer_preserve_raw_provenance_across_moves()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut urbs = Vec::with_capacity(2);
        for idx in 0..2 {
            let data_buf = UrbBuffer::from_heap(vec![0_u8; 2048].into_boxed_slice());
            let tag = encode_urb_tag(7, DEPTH_STREAM_SLOT, idx);
            urbs.push(OwnedIsoUrb::new(tag, 0x82, data_buf, 2048, 4, 512)?);
        }
        let backing = Arc::new(SlotBacking {
            pkt_len: 512,
            pkt_len_u32: 512,
            urbs: urbs.into_boxed_slice(),
        });
        for (idx, urb) in backing.urbs.iter().enumerate() {
            let hdr_ptr = urb.as_ptr();
            // SAFETY: URB is retired (never submitted to kernel) and exclusively owned here.
            unsafe {
                std::ptr::addr_of_mut!((*hdr_ptr).status).write(-2);
                std::ptr::addr_of_mut!((*hdr_ptr).actual_length).write(512);
                let descs = urb.iso_descs_ptr();
                std::ptr::addr_of_mut!((*descs.add(1)).actual_length).write(128);
                std::ptr::addr_of_mut!((*descs.add(1)).status).write(1);
                urb.reset_for_resubmit(512);
                assert_eq!(std::ptr::addr_of!((*hdr_ptr).status).read(), 0);
                assert_eq!(std::ptr::addr_of!((*hdr_ptr).actual_length).read(), 0);
                assert_eq!(
                    decode_urb_tag(std::ptr::addr_of!((*hdr_ptr).usercontext).read().addr()),
                    (7, DEPTH_STREAM_SLOT, idx)
                );
                let buf = std::ptr::addr_of!((*hdr_ptr).buffer).read();
                assert_eq!(buf, urb.buf_ptr());
                buf.write(0x5A);
                assert_eq!(urb.buf_ptr().read(), 0x5A);
                assert_eq!(urb.iso_descs().len(), 4);
                for d in urb.iso_descs() {
                    assert_eq!(d.length, 512);
                    assert_eq!(d.actual_length, 0);
                    assert_eq!(d.status, 0);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn invoke_urb_callback_filters_errors_clamps_lengths_and_skips_empty_packets()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut payload = vec![0_u8; 4 * 16];
        payload[0..6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        payload[16..32].fill(0xAB);
        payload[48..64].copy_from_slice(&[0x10; 16]);
        let urb = OwnedIsoUrb::new(
            encode_urb_tag(1, DEPTH_STREAM_SLOT, 0),
            0x82,
            UrbBuffer::from_heap(payload.into_boxed_slice()),
            64,
            4,
            16,
        )?;
        // SAFETY: URB is not submitted; populate simulated kernel completion descriptors.
        unsafe {
            let descs = urb.iso_descs_ptr();
            // pkt 0: valid 6 bytes
            std::ptr::addr_of_mut!((*descs.add(0)).actual_length).write(6);
            std::ptr::addr_of_mut!((*descs.add(0)).status).write(0);
            // pkt 1: non-zero status -> must be skipped
            std::ptr::addr_of_mut!((*descs.add(1)).actual_length).write(16);
            std::ptr::addr_of_mut!((*descs.add(1)).status).write(1);
            // pkt 2: zero-length -> skipped by Kinect v1 callback
            std::ptr::addr_of_mut!((*descs.add(2)).actual_length).write(0);
            std::ptr::addr_of_mut!((*descs.add(2)).status).write(0);
            // pkt 3: over-reported length -> clamped to `pkt_len = 16`
            std::ptr::addr_of_mut!((*descs.add(3)).actual_length).write(99);
            std::ptr::addr_of_mut!((*descs.add(3)).status).write(0);
        }

        let backing = Arc::new(SlotBacking {
            pkt_len: 16,
            pkt_len_u32: 16,
            urbs: vec![urb].into_boxed_slice(),
        });
        let received: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let recv_clone = Arc::clone(&received);
        let on_packets: Mutex<PacketBatchCallback> = Mutex::new(Box::new(move |pkts| {
            if let Ok(mut guard) = recv_clone.lock() {
                for &pkt in pkts {
                    guard.push(pkt.to_vec());
                }
            }
        }));

        assert!(!invoke_urb_callback(&backing, &on_packets, 0));
        let got = received.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(got[1], vec![0x10; 16]);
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
