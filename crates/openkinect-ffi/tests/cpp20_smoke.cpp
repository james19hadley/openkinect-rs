#include "openkinect.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

static_assert(sizeof(OkDimensions) == 8u);
static_assert(sizeof(OkIntrinsics) == 36u);
static_assert(sizeof(OkOptions) == 24u);
static_assert(sizeof(OkDeviceInfo) == 76u);
static_assert(sizeof(OkMetadata) == 188u);
static_assert(offsetof(OkDepthFrameView, depth_ptr) == 40u);
static_assert(offsetof(OkColorFrameView, data_ptr) == 40u);

namespace {

#define CPP_CHECK(cond)                                                                             \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::cerr << "cpp20_smoke FAILED at " << __FILE__ << ":" << __LINE__ << ": " << #cond   \
                      << "\n";                                                                      \
            return 1;                                                                               \
        }                                                                                           \
    } while (false)

#define CB_CHECK(ok_flag, cond)                                                                     \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::cerr << "cpp20_smoke callback FAILED at " << __FILE__ << ":" << __LINE__ << ": "   \
                      << #cond << "\n";                                                             \
            (ok_flag) = false;                                                                      \
            return;                                                                                 \
        }                                                                                           \
    } while (false)

int test_synthetic_cpp20_span_helpers() {
    const OkIntrinsics intr{2.0f, 4.0f, 1.0f, 0.5f, 0.f, 0.f, 0.f, 0.f, 0.f};
    auto src = openkinect::Source::create_mock(OK_GENERATION_V2, "cpp20-synth", intr, 2, 2);

    const auto t0 = openkinect::host_monotonic_ns();
    const auto t1 = openkinect::host_monotonic_ns();
    CPP_CHECK(t1 >= t0);

    std::vector<float> depth_f32_buf(4);
    std::vector<uint16_t> depth_u16_buf(4);
    std::vector<float> ir_f32_buf(4);
    std::vector<uint16_t> ir_u16_buf(4);
    std::vector<float> xyz_buf(12);
    std::vector<uint8_t> rgb24_buf(12);
    std::vector<uint8_t> rgba8_buf(16);

    size_t depth_frames = 0;
    size_t color_frames = 0;
    bool depth_cb_ok = true;
    bool color_cb_ok = true;

    src.set_depth_callback([&](const OkDepthFrameView& view) {
        depth_frames++;
        auto u16_view = openkinect::depth_span_u16(view);
        if (!u16_view.empty()) {
            CB_CHECK(depth_cb_ok, u16_view.size() == 4u);
            CB_CHECK(depth_cb_ok, openkinect::depth_span_f32(view).empty());
            CB_CHECK(depth_cb_ok, openkinect::ir_span_u16(view).size() == 4u);
        } else {
            auto f32_view = openkinect::depth_span_f32(view);
            CB_CHECK(depth_cb_ok, f32_view.size() == 4u);
            CB_CHECK(depth_cb_ok, openkinect::ir_span_f32(view).size() == 4u);
        }

        openkinect::depth_to_f32(view, depth_f32_buf);
        openkinect::depth_to_u16(view, depth_u16_buf);
        openkinect::depth_ir_to_f32(view, ir_f32_buf);
        openkinect::depth_ir_to_u16(view, ir_u16_buf);
        openkinect::depth_to_xyz(view, intr, xyz_buf);
    });

    src.set_color_callback([&](const OkColorFrameView& view) {
        color_frames++;
        auto cspan = openkinect::color_span(view);
        CB_CHECK(color_cb_ok, !cspan.empty());
        openkinect::color_to_rgb24(view, rgb24_buf);
        openkinect::color_to_rgba8(view, rgba8_buf);
        CB_CHECK(color_cb_ok, rgba8_buf[3] == 255u);
    });

    src.start();
    const std::array<uint16_t, 4> d_u16{0u, 1000u, 2000u, 4000u};
    const std::array<uint16_t, 4> ir_u16{10u, 20u, 30u, 40u};
    const std::array<uint8_t, 16> bgrx{3u, 2u, 1u, 0u, 6u, 5u, 4u, 0u,
                                       9u, 8u, 7u, 0u, 12u, 11u, 10u, 0u};
    src.push_mock_frame_u16(2, 2, d_u16, ir_u16, OK_COLOR_BGRX32, 2, 2, bgrx, 111, 222, 1);
    src.poll_events(0);

    CPP_CHECK(depth_cb_ok);
    CPP_CHECK(color_cb_ok);
    CPP_CHECK(depth_frames == 1u);
    CPP_CHECK(color_frames == 1u);
    CPP_CHECK(rgb24_buf[0] == 1u && rgb24_buf[1] == 2u && rgb24_buf[2] == 3u);
    CPP_CHECK(std::abs(xyz_buf[3] - 0.0f) < 1e-4f);
    CPP_CHECK(std::abs(xyz_buf[4] - (-125.0f)) < 1e-3f);
    CPP_CHECK(std::abs(xyz_buf[5] - 1000.0f) < 1e-4f);

    // Direct span projection overload consistency check.
    std::vector<float> direct_xyz(12);
    openkinect::project_depth_to_xyz(2, 2, std::span<const uint16_t>(d_u16), intr, direct_xyz);
    for (size_t i = 0; i < direct_xyz.size(); ++i) {
        CPP_CHECK(std::abs(direct_xyz[i] - xyz_buf[i]) < 1e-4f);
    }

    const std::array<float, 4> d_f32{
        std::numeric_limits<float>::quiet_NaN(), 1000.0f, -1.0f, 4000.0f};
    const std::array<float, 4> ir_f32{1.2f, 2.8f, 3.0f, 4.0f};
    const std::array<uint8_t, 12> rgb24{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u};
    src.push_mock_frame_f32(2, 2, d_f32, ir_f32, OK_COLOR_RGB24, 2, 2, rgb24, 333, 444, 2);
    src.poll_events(-1);

    CPP_CHECK(depth_cb_ok);
    CPP_CHECK(color_cb_ok);
    CPP_CHECK(depth_frames == 2u);
    CPP_CHECK(color_frames == 2u);
    CPP_CHECK(ir_u16_buf[1] == 3u);
    CPP_CHECK(depth_u16_buf[0] == 0u && depth_u16_buf[1] == 1000u);

    openkinect::project_depth_to_xyz(2, 2, std::span<const float>(d_f32), intr, direct_xyz);
    CPP_CHECK(direct_xyz[0] == 0.0f && direct_xyz[6] == 0.0f);
    CPP_CHECK(std::abs(direct_xyz[5] - 1000.0f) < 1e-4f);

    // Verify exception mapping on mismatched buffer length.
    bool caught = false;
    try {
        std::array<float, 3> bad_xyz{};
        openkinect::project_depth_to_xyz(2, 2, std::span<const uint16_t>(d_u16), intr, bad_xyz);
    } catch (const openkinect::Error& e) {
        caught = (e.status() == OK_STATUS_INVALID_ARGUMENT);
    }
    CPP_CHECK(caught);

    // Verify move semantics, explicit bool conversion, packed span, callback replacement/clearing,
    // and exception containment inside user callbacks.
    CPP_CHECK(static_cast<bool>(src));
    openkinect::Source moved_src(std::move(src));
    CPP_CHECK(!static_cast<bool>(src));
    CPP_CHECK(static_cast<bool>(moved_src));

    // Setting a callback on a moved-from (null) Source throws without modifying state.
    bool null_threw = false;
    try {
        src.set_depth_callback([](const OkDepthFrameView&) {});
    } catch (const openkinect::Error& e) {
        null_threw = (e.status() == OK_STATUS_NULL_POINTER);
    }
    CPP_CHECK(null_threw);

    size_t replaced_count = 0;
    moved_src.set_depth_callback([&](const OkDepthFrameView&) {
        replaced_count++;
        throw std::runtime_error("user callback exception must not cross C ABI");
    });
    moved_src.push_mock_depth_u16(2, 2, d_u16);
    moved_src.poll_events(0);
    CPP_CHECK(replaced_count == 1u);

    moved_src.set_depth_callback({});
    moved_src.set_color_callback({});
    moved_src.push_mock_depth_u16(2, 2, d_u16);
    moved_src.poll_events(0);
    CPP_CHECK(replaced_count == 1u);

    const std::array<uint8_t, 5> packed{1u, 2u, 3u, 4u, 5u};
    OkDepthFrameView packed_view{};
    packed_view.depth_format = OK_DEPTH_PACKED_U8;
    packed_view.depth_ptr = packed.data();
    packed_view.depth_len = packed.size();
    CPP_CHECK(openkinect::depth_span_packed_u8(packed_view).size() == 5u);

    moved_src.stop();
    return 0;
}

}  // namespace

int main() {
    if (test_synthetic_cpp20_span_helpers() != 0) {
        return 1;
    }
    std::cout << "cpp20_smoke PASSED\n";
    return 0;
}
