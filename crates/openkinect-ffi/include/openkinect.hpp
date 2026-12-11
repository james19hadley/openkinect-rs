#ifndef OPENKINECT_FFI_HPP
#define OPENKINECT_FFI_HPP

#include "openkinect.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace openkinect {

/// Exception thrown by C++20 wrappers when an `ok_*` call returns a non-zero `OkStatus`.
class Error final : public std::runtime_error {
public:
    explicit Error(OkStatus status, const char* msg)
        : std::runtime_error(msg != nullptr && msg[0] != '\0' ? msg : "openkinect C-API error"),
          status_(status) {}

    [[nodiscard]] OkStatus status() const noexcept { return status_; }

private:
    OkStatus status_;
};

inline void check_status(OkStatus status) {
    if (status != OK_STATUS_OK) {
        throw Error(status, ok_last_error());
    }
}

/// Discover connected Kinect USB devices using `backend`.
[[nodiscard]] inline std::vector<OkDeviceInfo> discover_devices(
    OkUsbBackend backend = OK_USB_DEFAULT) {
    size_t count = 0;
    check_status(ok_discover_devices(backend, nullptr, 0, &count));
    std::vector<OkDeviceInfo> out;
    for (int attempt = 0; attempt < 4 && count > 0; ++attempt) {
        out.resize(count);
        size_t observed = 0;
        check_status(ok_discover_devices(backend, out.data(), out.size(), &observed));
        if (observed <= out.size()) {
            out.resize(observed);
            return out;
        }
        count = observed;
    }
    out.resize(std::min(count, out.size()));
    return out;
}

/// Project `(x, y, depth_mm)` to camera-space `[X, Y, Z]` (mm) using `intrinsics`.
[[nodiscard]] inline std::array<float, 3> project_pixel_to_3d(
    const OkIntrinsics& intrinsics, float x, float y, float depth_mm) {
    std::array<float, 3> xyz{};
    check_status(ok_project_pixel_to_3d(&intrinsics, x, y, depth_mm, xyz.data()));
    return xyz;
}

/// Returns nanoseconds elapsed since the shared `openkinect` monotonic clock epoch.
[[nodiscard]] inline uint64_t host_monotonic_ns() noexcept {
    return ok_host_monotonic_ns();
}

/// Borrow a zero-copy read-only span of `uint16_t` depth millimeters when `format == OK_DEPTH_MM_U16`.
[[nodiscard]] inline std::span<const uint16_t> depth_span_u16(
    const OkDepthFrameView& view) noexcept {
    if (view.depth_format != OK_DEPTH_MM_U16 || view.depth_ptr == nullptr || view.depth_len == 0) {
        return {};
    }
    return {static_cast<const uint16_t*>(view.depth_ptr), view.depth_len};
}

/// Borrow a zero-copy read-only span of `float` depth millimeters when `format == OK_DEPTH_MM_F32`.
[[nodiscard]] inline std::span<const float> depth_span_f32(const OkDepthFrameView& view) noexcept {
    if (view.depth_format != OK_DEPTH_MM_F32 || view.depth_ptr == nullptr || view.depth_len == 0) {
        return {};
    }
    return {static_cast<const float*>(view.depth_ptr), view.depth_len};
}

/// Borrow a zero-copy read-only span of packed depth bytes when `format == OK_DEPTH_PACKED_U8`.
[[nodiscard]] inline std::span<const uint8_t> depth_span_packed_u8(
    const OkDepthFrameView& view) noexcept {
    if (view.depth_format != OK_DEPTH_PACKED_U8 || view.depth_ptr == nullptr || view.depth_len == 0) {
        return {};
    }
    return {static_cast<const uint8_t*>(view.depth_ptr), view.depth_len};
}

/// Borrow a zero-copy read-only span of `uint16_t` IR samples when `ir_format == OK_IR_U16`.
[[nodiscard]] inline std::span<const uint16_t> ir_span_u16(const OkDepthFrameView& view) noexcept {
    if (view.ir_format != OK_IR_U16 || view.ir_ptr == nullptr || view.ir_len == 0) {
        return {};
    }
    return {static_cast<const uint16_t*>(view.ir_ptr), view.ir_len};
}

/// Borrow a zero-copy read-only span of `float` IR samples when `ir_format == OK_IR_F32`.
[[nodiscard]] inline std::span<const float> ir_span_f32(const OkDepthFrameView& view) noexcept {
    if (view.ir_format != OK_IR_F32 || view.ir_ptr == nullptr || view.ir_len == 0) {
        return {};
    }
    return {static_cast<const float*>(view.ir_ptr), view.ir_len};
}

/// Borrow a zero-copy read-only span of `uint8_t` IR samples when `ir_format == OK_IR_U8`.
[[nodiscard]] inline std::span<const uint8_t> ir_span_u8(const OkDepthFrameView& view) noexcept {
    if (view.ir_format != OK_IR_U8 || view.ir_ptr == nullptr || view.ir_len == 0) {
        return {};
    }
    return {static_cast<const uint8_t*>(view.ir_ptr), view.ir_len};
}

/// Borrow a zero-copy read-only span over raw color bytes in `OkColorFrameView`.
[[nodiscard]] inline std::span<const uint8_t> color_span(const OkColorFrameView& view) noexcept {
    if (view.data_ptr == nullptr || view.data_len == 0) {
        return {};
    }
    return {view.data_ptr, view.data_len};
}

/// Convert `OkDepthFrameView` depth samples into a caller-supplied `float` millimeter span.
inline void depth_to_f32(const OkDepthFrameView& view, std::span<float> out_mm) {
    check_status(ok_depth_view_to_f32(&view, out_mm.data(), out_mm.size()));
}

/// Convert `OkDepthFrameView` depth samples into a caller-supplied `uint16_t` millimeter span.
inline void depth_to_u16(const OkDepthFrameView& view, std::span<uint16_t> out_mm) {
    check_status(ok_depth_view_to_u16(&view, out_mm.data(), out_mm.size()));
}

/// Convert `OkDepthFrameView` attached IR samples into a caller-supplied `float` span.
inline void depth_ir_to_f32(const OkDepthFrameView& view, std::span<float> out_ir) {
    check_status(ok_depth_view_ir_to_f32(&view, out_ir.data(), out_ir.size()));
}

/// Convert `OkDepthFrameView` attached IR samples into a caller-supplied `uint16_t` span.
inline void depth_ir_to_u16(const OkDepthFrameView& view, std::span<uint16_t> out_ir) {
    check_status(ok_depth_view_ir_to_u16(&view, out_ir.data(), out_ir.size()));
}

/// Convert `OkColorFrameView` into a caller-supplied `RGBA8` (`4 * pixels` bytes) span.
inline void color_to_rgba8(const OkColorFrameView& view, std::span<uint8_t> out_rgba) {
    check_status(ok_color_view_to_rgba8(&view, out_rgba.data(), out_rgba.size()));
}

/// Convert `OkColorFrameView` into a caller-supplied `RGB24` (`3 * pixels` bytes) span.
inline void color_to_rgb24(const OkColorFrameView& view, std::span<uint8_t> out_rgb) {
    check_status(ok_color_view_to_rgb24(&view, out_rgb.data(), out_rgb.size()));
}

/// Batch-project an `OkDepthFrameView` into interleaved `[X, Y, Z]` (mm) floats (`3 * pixels`).
inline void depth_to_xyz(
    const OkDepthFrameView& view, const OkIntrinsics& intrinsics, std::span<float> out_xyz) {
    check_status(ok_depth_view_to_xyz(&view, &intrinsics, out_xyz.data(), out_xyz.size()));
}

/// Batch-project a `uint16_t` millimeter depth buffer into interleaved `[X, Y, Z]` (mm) floats.
inline void project_depth_to_xyz(
    uint32_t width,
    uint32_t height,
    std::span<const uint16_t> depth_mm,
    const OkIntrinsics& intrinsics,
    std::span<float> out_xyz) {
    OkDepthFrameView view{};
    view.depth_format = OK_DEPTH_MM_U16;
    view.ir_format = OK_IR_NONE;
    view.width = width;
    view.height = height;
    view.depth_ptr = depth_mm.data();
    view.depth_len = depth_mm.size();
    depth_to_xyz(view, intrinsics, out_xyz);
}

/// Batch-project a `float` millimeter depth buffer into interleaved `[X, Y, Z]` (mm) floats.
inline void project_depth_to_xyz(
    uint32_t width,
    uint32_t height,
    std::span<const float> depth_mm,
    const OkIntrinsics& intrinsics,
    std::span<float> out_xyz) {
    OkDepthFrameView view{};
    view.depth_format = OK_DEPTH_MM_F32;
    view.ir_format = OK_IR_NONE;
    view.width = width;
    view.height = height;
    view.depth_ptr = depth_mm.data();
    view.depth_len = depth_mm.size();
    depth_to_xyz(view, intrinsics, out_xyz);
}

namespace detail {
extern "C" {

static inline void openkinect_cpp_depth_trampoline(
    const OkDepthFrameView* view, void* ctx) noexcept {
    auto* handler = static_cast<std::function<void(const OkDepthFrameView&)>*>(ctx);
    if (handler != nullptr && *handler && view != nullptr) {
        try {
            (*handler)(*view);
        } catch (...) {
        }
    }
}

static inline void openkinect_cpp_color_trampoline(
    const OkColorFrameView* view, void* ctx) noexcept {
    auto* handler = static_cast<std::function<void(const OkColorFrameView&)>*>(ctx);
    if (handler != nullptr && *handler && view != nullptr) {
        try {
            (*handler)(*view);
        } catch (...) {
        }
    }
}

}  // extern "C"
}  // namespace detail

/// RAII owner for an `OkSource*` handle with `std::function` callbacks.
class Source final {
public:
    using DepthHandler = std::function<void(const OkDepthFrameView&)>;
    using ColorHandler = std::function<void(const OkColorFrameView&)>;

    Source() noexcept = default;
    ~Source() { reset(); }

    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    Source(Source&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)),
          depth_cb_(std::move(other.depth_cb_)),
          color_cb_(std::move(other.color_cb_)) {}

    Source& operator=(Source&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
            depth_cb_ = std::move(other.depth_cb_);
            color_cb_ = std::move(other.color_cb_);
        }
        return *this;
    }

    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

    [[nodiscard]] static Source open_default(const OkOptions& options = ok_options_default()) {
        OkSource* raw = nullptr;
        check_status(ok_source_open_default(&options, &raw));
        return Source(raw);
    }

    [[nodiscard]] static Source open_by_index(
        OkGeneration generation, size_t index, const OkOptions& options = ok_options_default()) {
        OkSource* raw = nullptr;
        check_status(ok_source_open_by_index(generation, index, &options, &raw));
        return Source(raw);
    }

    [[nodiscard]] static Source open_by_serial(
        OkGeneration generation, const char* serial,
        const OkOptions& options = ok_options_default()) {
        OkSource* raw = nullptr;
        check_status(ok_source_open_by_serial(generation, serial, &options, &raw));
        return Source(raw);
    }

    [[nodiscard]] static Source create_mock(
        OkGeneration generation,
        const char* serial = "mock",
        std::optional<OkIntrinsics> intrinsics = std::nullopt,
        uint32_t color_width = 0,
        uint32_t color_height = 0) {
        OkSource* raw = nullptr;
        const OkIntrinsics* intr_ptr = intrinsics ? &(*intrinsics) : nullptr;
        check_status(ok_source_create_mock(generation, serial, intr_ptr, color_width, color_height, &raw));
        return Source(raw);
    }

    void reset() noexcept {
        if (handle_ != nullptr) {
            ok_source_destroy(handle_);
            handle_ = nullptr;
        }
        depth_cb_.reset();
        color_cb_.reset();
    }

    [[nodiscard]] OkMetadata metadata() const {
        OkMetadata meta{};
        check_status(ok_source_metadata(handle_, &meta));
        return meta;
    }

    void set_depth_callback(DepthHandler handler) {
        auto next = handler ? std::make_unique<DepthHandler>(std::move(handler)) : nullptr;
        check_status(ok_source_set_depth_callback(
            handle_,
            next ? &detail::openkinect_cpp_depth_trampoline : nullptr,
            next.get()));
        depth_cb_ = std::move(next);
    }

    void set_color_callback(ColorHandler handler) {
        auto next = handler ? std::make_unique<ColorHandler>(std::move(handler)) : nullptr;
        check_status(ok_source_set_color_callback(
            handle_,
            next ? &detail::openkinect_cpp_color_trampoline : nullptr,
            next.get()));
        color_cb_ = std::move(next);
    }

    void start() { check_status(ok_source_start(handle_)); }
    void stop() { check_status(ok_source_stop(handle_)); }
    void poll_events(int32_t timeout_ms = 0) {
        check_status(ok_source_poll_events(handle_, timeout_ms));
    }

    [[nodiscard]] bool is_streaming() const noexcept {
        return ok_source_is_streaming(handle_) != 0;
    }

    void push_mock_depth_u16(
        uint32_t width,
        uint32_t height,
        std::span<const uint16_t> depth_mm,
        std::span<const uint16_t> ir_opt = {},
        uint64_t device_ticks = 0) {
        check_status(ok_mock_push_depth_u16(
            handle_,
            width,
            height,
            depth_mm.data(),
            depth_mm.size(),
            ir_opt.empty() ? nullptr : ir_opt.data(),
            ir_opt.size(),
            device_ticks));
    }

    void push_mock_depth_f32(
        uint32_t width,
        uint32_t height,
        std::span<const float> depth_mm,
        std::span<const float> ir_opt = {},
        uint64_t device_ticks = 0) {
        check_status(ok_mock_push_depth_f32(
            handle_,
            width,
            height,
            depth_mm.data(),
            depth_mm.size(),
            ir_opt.empty() ? nullptr : ir_opt.data(),
            ir_opt.size(),
            device_ticks));
    }

    void push_mock_frame_u16(
        uint32_t depth_width,
        uint32_t depth_height,
        std::span<const uint16_t> depth_mm,
        std::span<const uint16_t> ir_opt = {},
        OkColorFormat color_format = 0,
        uint32_t color_width = 0,
        uint32_t color_height = 0,
        std::span<const uint8_t> color_opt = {},
        uint64_t device_ticks = 0,
        uint64_t monotonic_ns = 0,
        uint32_t sequence = 0) {
        check_status(ok_mock_push_frame_u16(
            handle_,
            depth_width,
            depth_height,
            depth_mm.data(),
            depth_mm.size(),
            ir_opt.empty() ? nullptr : ir_opt.data(),
            ir_opt.size(),
            color_format,
            color_width,
            color_height,
            color_opt.empty() ? nullptr : color_opt.data(),
            color_opt.size(),
            device_ticks,
            monotonic_ns,
            sequence));
    }

    void push_mock_frame_f32(
        uint32_t depth_width,
        uint32_t depth_height,
        std::span<const float> depth_mm,
        std::span<const float> ir_opt = {},
        OkColorFormat color_format = 0,
        uint32_t color_width = 0,
        uint32_t color_height = 0,
        std::span<const uint8_t> color_opt = {},
        uint64_t device_ticks = 0,
        uint64_t monotonic_ns = 0,
        uint32_t sequence = 0) {
        check_status(ok_mock_push_frame_f32(
            handle_,
            depth_width,
            depth_height,
            depth_mm.data(),
            depth_mm.size(),
            ir_opt.empty() ? nullptr : ir_opt.data(),
            ir_opt.size(),
            color_format,
            color_width,
            color_height,
            color_opt.empty() ? nullptr : color_opt.data(),
            color_opt.size(),
            device_ticks,
            monotonic_ns,
            sequence));
    }

    [[nodiscard]] OkSource* raw() noexcept { return handle_; }
    [[nodiscard]] const OkSource* raw() const noexcept { return handle_; }

private:
    explicit Source(OkSource* raw) noexcept : handle_(raw) {}

    OkSource* handle_ = nullptr;
    std::unique_ptr<DepthHandler> depth_cb_;
    std::unique_ptr<ColorHandler> color_cb_;
};

}  // namespace openkinect

#endif /* OPENKINECT_FFI_HPP */
