use core::ffi::{CStr, c_char};
use core::mem::size_of;
use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};

use openkinect::OpenKinectError;

use crate::types::OkStatus;

thread_local! {
    static HAS_LAST_ERROR: Cell<bool> = const { Cell::new(false) };
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn set_last_error(msg: &str) {
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            buf.reserve(msg.len() + 1);
            for &b in msg.as_bytes() {
                buf.push(if b == 0 { b'?' } else { b });
            }
            buf.push(0);
            let _ = HAS_LAST_ERROR.try_with(|flag| flag.set(true));
        }
    });
}

pub(crate) fn clear_last_error() {
    let has_err = HAS_LAST_ERROR.try_with(Cell::get).unwrap_or(false);
    if !has_err {
        return;
    }
    let _ = HAS_LAST_ERROR.try_with(|flag| flag.set(false));
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
        }
    });
}

pub(crate) fn ffi_status(f: impl FnOnce() -> Result<(), (OkStatus, String)>) -> OkStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            OkStatus::Ok
        }
        Ok(Err((status, msg))) => {
            set_last_error(&msg);
            status
        }
        Err(_) => {
            set_last_error("Rust panic crossed openkinect-ffi boundary");
            OkStatus::Panic
        }
    }
}

pub(crate) fn map_error(err: &OpenKinectError) -> (OkStatus, String) {
    let status = match err {
        #[cfg(feature = "v1")]
        OpenKinectError::V1(_) => OkStatus::Driver,
        #[cfg(feature = "v2")]
        OpenKinectError::V2(_) => OkStatus::Driver,
        OpenKinectError::InvalidBufferLength { .. } | OpenKinectError::InvalidOption(_) => {
            OkStatus::InvalidArgument
        }
        OpenKinectError::InvalidIntrinsics { .. } => OkStatus::InvalidIntrinsics,
        OpenKinectError::DeviceNotFound(_) => OkStatus::DeviceNotFound,
        OpenKinectError::UnsupportedBackend(_) => OkStatus::UnsupportedBackend,
        OpenKinectError::InvalidState(_) => OkStatus::InvalidState,
    };
    (status, err.to_string())
}

pub(crate) fn copy_c_str<const N: usize>(src: &str, dst: &mut [c_char; N]) {
    dst.fill(0);
    let max_bytes = N.saturating_sub(1);
    for (slot, &byte) in dst.iter_mut().take(max_bytes).zip(src.as_bytes()) {
        *slot = (if byte == 0 { b'?' } else { byte }).cast_signed();
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ByteRange {
    start: usize,
    end: usize,
}

impl ByteRange {
    pub(crate) const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

pub(crate) fn ensure_aligned<T>(ptr: *const T, label: &str) -> Result<(), (OkStatus, String)> {
    if !ptr.is_aligned() {
        return Err((
            OkStatus::InvalidArgument,
            format!("{label} pointer is misaligned"),
        ));
    }
    Ok(())
}

pub(crate) fn checked_byte_range<T>(
    ptr: *const T,
    len: usize,
    label: &str,
) -> Result<ByteRange, (OkStatus, String)> {
    if ptr.is_null() {
        return Err((
            OkStatus::NullPointer,
            format!("{label} pointer must not be NULL"),
        ));
    }
    ensure_aligned(ptr, label)?;
    let byte_len = len.checked_mul(size_of::<T>()).ok_or_else(|| {
        (
            OkStatus::InvalidArgument,
            format!("{label} length overflow"),
        )
    })?;
    if byte_len > isize::MAX as usize {
        return Err((
            OkStatus::InvalidArgument,
            format!("{label} byte length exceeds isize::MAX"),
        ));
    }
    let start = ptr.addr();
    let end = start.checked_add(byte_len).ok_or_else(|| {
        (
            OkStatus::InvalidArgument,
            format!("{label} pointer range wraps address space"),
        )
    })?;
    Ok(ByteRange { start, end })
}

pub(crate) fn ensure_disjoint(
    src: ByteRange,
    dst: ByteRange,
    label: &str,
) -> Result<(), (OkStatus, String)> {
    if src.overlaps(dst) {
        return Err((
            OkStatus::InvalidArgument,
            format!("{label} input and output buffers must not overlap"),
        ));
    }
    Ok(())
}

pub(crate) fn parse_optional_c_str<'a>(
    ptr: *const c_char,
    label: &str,
) -> Result<Option<&'a str>, (OkStatus, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees NUL-terminated C string when pointer is non-NULL.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let text = cstr.to_str().map_err(|_| {
        (
            OkStatus::InvalidArgument,
            format!("{label} is not valid UTF-8"),
        )
    })?;
    Ok(Some(text))
}

/// Returns the thread-local error message from the most recent failed `ok_*` call,
/// or `""` if no error occurred.
#[unsafe(no_mangle)]
pub extern "C" fn ok_last_error() -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR
            .try_with(|cell| {
                if let Ok(buf) = cell.try_borrow()
                    && !buf.is_empty()
                    && buf.last() == Some(&0)
                {
                    return buf.as_ptr().cast::<c_char>();
                }
                c"".as_ptr()
            })
            .unwrap_or(c"".as_ptr())
    }))
    .unwrap_or(c"".as_ptr())
}

/// Clears the thread-local error message on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn ok_clear_error() {
    let _ = catch_unwind(AssertUnwindSafe(clear_last_error));
}
