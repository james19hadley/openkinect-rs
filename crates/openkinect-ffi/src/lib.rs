//! C11 and C++20 FFI bindings for `openkinect` (`Kinect v1` and `Kinect v2`).
//!
//! Exposes a zero-copy C-ABI facade matching `crates/openkinect-ffi/include/openkinect.h` and
//! an optional header-only C++20 RAII wrapper (`openkinect.hpp`).

mod capture;
mod error;
mod mock;
mod options;
mod source;
mod types;

pub use capture::{
    ok_color_view_to_rgb24, ok_color_view_to_rgba8, ok_depth_view_ir_to_f32,
    ok_depth_view_ir_to_u16, ok_depth_view_to_f32, ok_depth_view_to_u16, ok_depth_view_to_xyz,
    ok_project_pixel_to_3d,
};
pub use error::{ok_clear_error, ok_last_error};
pub use mock::{
    ok_mock_push_depth_f32, ok_mock_push_depth_u16, ok_mock_push_frame_f32, ok_mock_push_frame_u16,
    ok_source_create_mock,
};
pub use options::{ok_discover_devices, ok_host_monotonic_ns, ok_options_default};
pub use source::{
    ok_source_destroy, ok_source_is_streaming, ok_source_metadata, ok_source_open_by_index,
    ok_source_open_by_serial, ok_source_open_default, ok_source_poll_events,
    ok_source_set_color_callback, ok_source_set_depth_callback, ok_source_start, ok_source_stop,
};
pub use types::{
    OK_COLOR_BGRX32, OK_COLOR_RAW, OK_COLOR_RGB24, OK_COLOR_RGBA8, OK_DEPTH_COMPUTE_AUTO,
    OK_DEPTH_COMPUTE_CPU, OK_DEPTH_COMPUTE_KDE, OK_DEPTH_COMPUTE_WGPU, OK_DEPTH_MM_F32,
    OK_DEPTH_MM_U16, OK_DEPTH_PACKED_U8, OK_GENERATION_V1, OK_GENERATION_V2, OK_IR_F32, OK_IR_NONE,
    OK_IR_U8, OK_IR_U16, OK_STRING_BUF_LEN, OK_USB_DEFAULT, OK_USB_NUSB, OK_USB_RUSB,
    OkColorCallback, OkColorFormat, OkColorFrameView, OkDepthCallback, OkDepthCompute,
    OkDepthFormat, OkDepthFrameView, OkDeviceInfo, OkDimensions, OkGeneration, OkIntrinsics,
    OkIrFormat, OkMetadata, OkOptions, OkSource, OkStatus, OkUsbBackend,
};
