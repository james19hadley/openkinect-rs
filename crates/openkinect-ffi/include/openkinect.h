#ifndef OPENKINECT_FFI_H
#define OPENKINECT_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Fixed maximum byte capacity (including NUL terminator) for serial/version strings. */
#define OK_STRING_BUF_LEN 64u

/** API return status codes (`0` = success, negative = error). */
typedef enum OkStatus {
    OK_STATUS_OK = 0,
    OK_STATUS_NULL_POINTER = -1,
    OK_STATUS_INVALID_ARGUMENT = -2,
    OK_STATUS_DEVICE_NOT_FOUND = -3,
    OK_STATUS_UNSUPPORTED_BACKEND = -4,
    OK_STATUS_INVALID_STATE = -5,
    OK_STATUS_INVALID_INTRINSICS = -6,
    OK_STATUS_DRIVER = -7,
    OK_STATUS_PANIC = -99
} OkStatus;

/** Kinect sensor generation (`1` = v1, `2` = v2). */
typedef uint32_t OkGeneration;
#define OK_GENERATION_V1 1u
#define OK_GENERATION_V2 2u

/** USB transport backend selection. */
typedef uint32_t OkUsbBackend;
#define OK_USB_DEFAULT 0u
#define OK_USB_RUSB 1u
#define OK_USB_NUSB 2u

/** Kinect v2 ToF depth processor backend selection. */
typedef uint32_t OkDepthCompute;
#define OK_DEPTH_COMPUTE_CPU 0u
#define OK_DEPTH_COMPUTE_WGPU 1u
#define OK_DEPTH_COMPUTE_KDE 2u
#define OK_DEPTH_COMPUTE_AUTO 3u

/** Pixel representation in `OkDepthFrameView.depth_ptr`. */
typedef uint32_t OkDepthFormat;
#define OK_DEPTH_MM_U16 1u
#define OK_DEPTH_MM_F32 2u
#define OK_DEPTH_PACKED_U8 3u

/** Pixel representation in `OkDepthFrameView.ir_ptr`. */
typedef uint32_t OkIrFormat;
#define OK_IR_NONE 0u
#define OK_IR_U16 1u
#define OK_IR_F32 2u
#define OK_IR_U8 3u

/** Pixel representation in `OkColorFrameView.data_ptr`. */
typedef uint32_t OkColorFormat;
#define OK_COLOR_RGB24 1u
#define OK_COLOR_BGRX32 2u
#define OK_COLOR_RAW 3u
#define OK_COLOR_RGBA8 4u

/** Opaque handle owning an open or mock Kinect `DepthSource`. */
typedef struct OkSource OkSource;

/** Frame resolution in pixels. */
typedef struct OkDimensions {
    uint32_t width;
    uint32_t height;
} OkDimensions;

/** Pinhole + Brown-Conrady distortion intrinsics for depth/IR projection. */
typedef struct OkIntrinsics {
    float fx;
    float fy;
    float cx;
    float cy;
    float k1;
    float k2;
    float k3;
    float p1;
    float p2;
} OkIntrinsics;

/** Configuration options for opening a live sensor. Initialize with `ok_options_default()`. */
typedef struct OkOptions {
    OkUsbBackend usb_backend;
    OkDepthCompute depth_compute;
    uint8_t enable_color;
    uint8_t enable_ir;
    uint8_t enable_bilateral_filter;
    uint8_t enable_edge_aware_filter;
    uint8_t v1_registered_depth;
    uint8_t v2_undistort_depth;
    uint8_t v2_register_color_to_depth;
    /**
     * Preferred Kinect v2 color output format:
     * `0` or `OK_COLOR_BGRX32` (2) = `BGRX32`, `OK_COLOR_RGBA8` (4) = `RGBA8`.
     * Other values return `OK_STATUS_INVALID_ARGUMENT`. Ignored by Kinect v1.
     */
    uint8_t v2_color_format;
    float min_depth_mm;
    float max_depth_mm;
} OkOptions;

/** Discovered Kinect USB device entry returned by `ok_discover_devices()`. */
typedef struct OkDeviceInfo {
    OkGeneration generation;
    uint32_t index;
    uint16_t vendor_id;
    uint16_t product_id;
    char serial[OK_STRING_BUF_LEN];
} OkDeviceInfo;

/** Device and calibration metadata returned by `ok_source_metadata()`. */
typedef struct OkMetadata {
    OkGeneration generation;
    OkDimensions depth_dimensions;
    OkDimensions color_dimensions;
    uint8_t has_color;
    uint8_t has_intrinsics;
    uint16_t reserved;
    OkIntrinsics intrinsics;
    char serial[OK_STRING_BUF_LEN];
    char firmware_version[OK_STRING_BUF_LEN];
} OkMetadata;

/**
 * Borrowed zero-copy view over one depth (+ optional IR) frame inside `OkDepthCallback`.
 *
 * Pointers are valid only for the duration of the callback invocation.
 */
typedef struct OkDepthFrameView {
    OkDepthFormat depth_format;
    OkIrFormat ir_format;
    uint32_t width;
    uint32_t height;
    uint64_t device_ticks;
    uint64_t monotonic_ns;
    uint32_t sequence;
    uint8_t has_monotonic_ns;
    uint8_t has_sequence;
    uint16_t reserved;
    const void* depth_ptr;
    size_t depth_len;
    const void* ir_ptr;
    size_t ir_len;
} OkDepthFrameView;

/**
 * Borrowed zero-copy view over one color frame inside `OkColorCallback`.
 *
 * `data_ptr` is valid only for the duration of the callback invocation.
 */
typedef struct OkColorFrameView {
    OkColorFormat format;
    uint32_t width;
    uint32_t height;
    uint64_t device_ticks;
    uint64_t monotonic_ns;
    uint32_t sequence;
    uint8_t has_monotonic_ns;
    uint8_t has_sequence;
    uint16_t reserved;
    const uint8_t* data_ptr;
    size_t data_len;
} OkColorFrameView;

/** Callback invoked with a borrowed `OkDepthFrameView`. */
typedef void (*OkDepthCallback)(const OkDepthFrameView* frame, void* user_data);

/** Callback invoked with a borrowed `OkColorFrameView`. */
typedef void (*OkColorCallback)(const OkColorFrameView* frame, void* user_data);

/**
 * Returns the thread-local error message from the most recent failed `ok_*` call,
 * or an empty string `""` if no error occurred. Valid until the next `ok_*` call on this thread.
 */
const char* ok_last_error(void);

/** Clears the thread-local error message on the current thread. */
void ok_clear_error(void);

/** Returns default `OkOptions` (`Cpu`, `500..4500 mm`, color & IR enabled). */
OkOptions ok_options_default(void);

/** Returns monotonic nanoseconds elapsed since the shared `openkinect` clock epoch. */
uint64_t ok_host_monotonic_ns(void);

/**
 * Enumerates connected Kinect devices using `backend`, writing up to `max_devices` entries into
 * `out_devices` (which may be NULL when `max_devices == 0`) and the total discovered count into
 * `out_count` (which must be non-NULL).
 */
OkStatus ok_discover_devices(
    OkUsbBackend backend,
    OkDeviceInfo* out_devices,
    size_t max_devices,
    size_t* out_count
);

/**
 * Opens the first available Kinect device across enabled generations (preferring v2, then v1).
 * On failure, `*out_source` is set to `NULL` whenever `out_source` is valid.
 */
OkStatus ok_source_open_default(const OkOptions* options, OkSource** out_source);

/**
 * Opens a Kinect sensor by generation and per-generation index (`0`, `1`, ...).
 * On failure, `*out_source` is set to `NULL` whenever `out_source` is valid.
 */
OkStatus ok_source_open_by_index(
    OkGeneration generation,
    size_t index,
    const OkOptions* options,
    OkSource** out_source
);

/**
 * Opens a Kinect sensor matching `generation` and NUL-terminated USB `serial` string.
 * On failure, `*out_source` is set to `NULL` whenever `out_source` is valid.
 */
OkStatus ok_source_open_by_serial(
    OkGeneration generation,
    const char* serial,
    const OkOptions* options,
    OkSource** out_source
);

/**
 * Creates an offline `MockDepthSource` handle for deterministic testing and C/C++ integration.
 * `serial` may be NULL (`"mock"`), and `intrinsics_opt` may be NULL. Color is enabled when both
 * `color_width` and `color_height` are non-zero. On failure, `*out_source` is set to `NULL`
 * whenever `out_source` is valid.
 */
OkStatus ok_source_create_mock(
    OkGeneration generation,
    const char* serial,
    const OkIntrinsics* intrinsics_opt,
    uint32_t color_width,
    uint32_t color_height,
    OkSource** out_source
);

/** Pushes an `u16` millimeter depth frame (+ optional `u16` IR) into a mock `OkSource`. */
OkStatus ok_mock_push_depth_u16(
    OkSource* source,
    uint32_t width,
    uint32_t height,
    const uint16_t* depth_mm,
    size_t depth_len,
    const uint16_t* ir_opt,
    size_t ir_len,
    uint64_t device_ticks
);

/** Pushes an `f32` millimeter depth frame (+ optional `f32` IR) into a mock `OkSource`. */
OkStatus ok_mock_push_depth_f32(
    OkSource* source,
    uint32_t width,
    uint32_t height,
    const float* depth_mm,
    size_t depth_len,
    const float* ir_opt,
    size_t ir_len,
    uint64_t device_ticks
);

/**
 * Pushes a `u16` millimeter depth frame (+ optional `u16` IR and optional `RGB24`/`BGRX32` color)
 * into a mock `OkSource`. Pass `color_opt == NULL` to omit color, or `monotonic_ns == 0` to
 * stamp with `ok_host_monotonic_ns()`.
 */
OkStatus ok_mock_push_frame_u16(
    OkSource* source,
    uint32_t depth_width,
    uint32_t depth_height,
    const uint16_t* depth_mm,
    size_t depth_len,
    const uint16_t* ir_opt,
    size_t ir_len,
    OkColorFormat color_format,
    uint32_t color_width,
    uint32_t color_height,
    const uint8_t* color_opt,
    size_t color_bytes,
    uint64_t device_ticks,
    uint64_t monotonic_ns,
    uint32_t sequence
);

/**
 * Pushes an `f32` millimeter depth frame (+ optional `f32` IR and optional `RGB24`/`BGRX32` color)
 * into a mock `OkSource`. Pass `color_opt == NULL` to omit color, or `monotonic_ns == 0` to
 * stamp with `ok_host_monotonic_ns()`.
 */
OkStatus ok_mock_push_frame_f32(
    OkSource* source,
    uint32_t depth_width,
    uint32_t depth_height,
    const float* depth_mm,
    size_t depth_len,
    const float* ir_opt,
    size_t ir_len,
    OkColorFormat color_format,
    uint32_t color_width,
    uint32_t color_height,
    const uint8_t* color_opt,
    size_t color_bytes,
    uint64_t device_ticks,
    uint64_t monotonic_ns,
    uint32_t sequence
);

/**
 * Destroys an `OkSource` handle cleanly (stops streaming and joins worker threads if active).
 * Passing NULL is a no-op. Must not be called concurrently with other operations on `source`
 * or re-entrantly from inside a frame callback.
 */
void ok_source_destroy(OkSource* source);

/** Reads immutable device & calibration metadata from `source` into `*out_meta`. */
OkStatus ok_source_metadata(const OkSource* source, OkMetadata* out_meta);

/**
 * Registers (or clears when `cb == NULL`) the depth callback on `source`.
 * Replacing or clearing synchronizes with any in-flight callback before returning so the previous
 * `user_data` may be freed immediately afterward. Must not be called re-entrantly from a callback.
 */
OkStatus ok_source_set_depth_callback(OkSource* source, OkDepthCallback cb, void* user_data);

/**
 * Registers (or clears when `cb == NULL`) the color callback on `source`.
 * Replacing or clearing synchronizes with any in-flight callback before returning so the previous
 * `user_data` may be freed immediately afterward. Must not be called re-entrantly from a callback.
 */
OkStatus ok_source_set_color_callback(OkSource* source, OkColorCallback cb, void* user_data);

/** Starts calibration/streaming on `source`. */
OkStatus ok_source_start(OkSource* source);

/** Stops active streams on `source`. */
OkStatus ok_source_stop(OkSource* source);

/** Returns `1` if streaming is active, `0` if stopped/NULL. */
int32_t ok_source_is_streaming(const OkSource* source);

/**
 * Pumps driver events (`timeout_ms <= 0` is non-blocking; `timeout_ms > 0` waits up to
 * `timeout_ms` milliseconds).
 */
OkStatus ok_source_poll_events(OkSource* source, int32_t timeout_ms);

/**
 * Projects a pixel coordinate `(x, y)` with `depth_mm` into pinhole camera space `[X, Y, Z]` (mm).
 */
OkStatus ok_project_pixel_to_3d(
    const OkIntrinsics* intrinsics,
    float x,
    float y,
    float depth_mm,
    float out_xyz[3]
);

/**
 * Batch-projects an `OkDepthFrameView` (`OK_DEPTH_MM_U16` or `OK_DEPTH_MM_F32`) into a
 * caller-supplied interleaved `[X, Y, Z]` float buffer (mm), requiring `out_floats == 3 * width * height`.
 * Input and output buffers must not overlap (`OK_STATUS_INVALID_ARGUMENT` otherwise).
 */
OkStatus ok_depth_view_to_xyz(
    const OkDepthFrameView* view,
    const OkIntrinsics* intrinsics,
    float* out_xyz,
    size_t out_floats
);

/**
 * Converts `OkDepthFrameView` into a caller-supplied `f32` millimeter buffer (`0.0` = invalid).
 * Input and output buffers must not overlap.
 */
OkStatus ok_depth_view_to_f32(const OkDepthFrameView* view, float* out_mm, size_t out_len);

/**
 * Converts `OkDepthFrameView` into a caller-supplied `u16` millimeter buffer (`0` = invalid).
 * Input and output buffers must not overlap.
 */
OkStatus ok_depth_view_to_u16(const OkDepthFrameView* view, uint16_t* out_mm, size_t out_len);

/**
 * Converts `OkDepthFrameView` attached IR buffer into a caller-supplied `f32` buffer.
 * Input and output buffers must not overlap.
 */
OkStatus ok_depth_view_ir_to_f32(const OkDepthFrameView* view, float* out_ir, size_t out_len);

/**
 * Converts `OkDepthFrameView` attached IR buffer into a caller-supplied `u16` buffer.
 * Input and output buffers must not overlap.
 */
OkStatus ok_depth_view_ir_to_u16(const OkDepthFrameView* view, uint16_t* out_ir, size_t out_len);

/**
 * Converts `OkColorFrameView` into a caller-supplied `RGBA8` buffer (`4 * pixels` bytes).
 * Input and output buffers must not overlap.
 */
OkStatus ok_color_view_to_rgba8(const OkColorFrameView* view, uint8_t* out_rgba, size_t out_bytes);

/**
 * Converts `OkColorFrameView` into a caller-supplied `RGB24` buffer (`3 * pixels` bytes).
 * Input and output buffers must not overlap.
 */
OkStatus ok_color_view_to_rgb24(const OkColorFrameView* view, uint8_t* out_rgb, size_t out_bytes);

#ifdef __cplusplus
}
#endif

#endif /* OPENKINECT_FFI_H */
