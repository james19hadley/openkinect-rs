#include "openkinect.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(sizeof(OkDimensions) == 8u);
static_assert(sizeof(OkIntrinsics) == 36u);
static_assert(sizeof(OkOptions) == 24u);
static_assert(offsetof(OkOptions, v2_color_format) == 15u);
static_assert(offsetof(OkOptions, min_depth_mm) == 16u);
static_assert(sizeof(OkDeviceInfo) == 76u);
static_assert(sizeof(OkMetadata) == 188u);
static_assert(offsetof(OkDepthFrameView, depth_ptr) == 40u);
static_assert(offsetof(OkColorFrameView, data_ptr) == 40u);

namespace {

#define CPP_CHECK(cond)                                                                             \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::cerr << "cpp20_replay FAILED at " << __FILE__ << ":" << __LINE__ << ": " << #cond  \
                      << "\n";                                                                      \
            return 1;                                                                               \
        }                                                                                           \
    } while (false)

#define CB_CHECK(ok_flag, cond)                                                                     \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::cerr << "cpp20_replay callback FAILED at " << __FILE__ << ":" << __LINE__ << ": "  \
                      << #cond << "\n";                                                             \
            (ok_flag) = false;                                                                      \
            return;                                                                                 \
        }                                                                                           \
    } while (false)

constexpr uint32_t kKintMagic = 0x4B494E54u;
constexpr size_t kMaxReplayFrames = 10u;

struct KintFrame {
    uint64_t timestamp_ns = 0;
    uint32_t depth_width = 0;
    uint32_t depth_height = 0;
    std::vector<uint16_t> depth_mm;
    uint32_t color_width = 0;
    uint32_t color_height = 0;
    std::vector<uint8_t> color_rgb;
};

bool read_u32_le(std::ifstream& f, uint32_t& out) {
    uint8_t b[4]{};
    if (!f.read(reinterpret_cast<char*>(b), 4)) {
        return false;
    }
    out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
          (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

bool read_u64_le(std::ifstream& f, uint64_t& out) {
    uint8_t b[8]{};
    if (!f.read(reinterpret_cast<char*>(b), 8)) {
        return false;
    }
    out = 0;
    for (int i = 0; i < 8; ++i) {
        out |= static_cast<uint64_t>(b[i]) << (i * 8);
    }
    return true;
}

bool read_kint_prefix(
    const std::filesystem::path& path,
    size_t max_frames,
    uint32_t& out_header_frames,
    std::vector<KintFrame>& out_frames) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    uint32_t magic = 0;
    uint32_t version = 0;
    if (!read_u32_le(f, magic) || !read_u32_le(f, version) ||
        !read_u32_le(f, out_header_frames)) {
        return false;
    }
    if (magic != kKintMagic || version != 1u || out_header_frames == 0u) {
        return false;
    }
    f.seekg(20, std::ios::cur);
    if (!f.good()) {
        return false;
    }

    const size_t limit = std::min(static_cast<size_t>(out_header_frames), max_frames);
    out_frames.clear();
    out_frames.reserve(limit);

    for (size_t idx = 0; idx < limit; ++idx) {
        KintFrame fr;
        uint32_t dsize = 0;
        if (!read_u64_le(f, fr.timestamp_ns) || !read_u32_le(f, fr.depth_width) ||
            !read_u32_le(f, fr.depth_height) || !read_u32_le(f, dsize)) {
            return false;
        }
        const uint64_t expected_d =
            static_cast<uint64_t>(fr.depth_width) * static_cast<uint64_t>(fr.depth_height);
        if (expected_d == 0 || dsize != expected_d || dsize > 16u * 1024u * 1024u) {
            return false;
        }
        std::vector<uint8_t> dbytes(static_cast<size_t>(dsize) * 2u);
        if (!f.read(reinterpret_cast<char*>(dbytes.data()),
                    static_cast<std::streamsize>(dbytes.size()))) {
            return false;
        }
        fr.depth_mm.resize(dsize);
        for (size_t p = 0; p < dsize; ++p) {
            fr.depth_mm[p] = static_cast<uint16_t>(dbytes[p * 2u]) |
                             (static_cast<uint16_t>(dbytes[p * 2u + 1u]) << 8);
        }

        uint32_t csize = 0;
        if (!read_u32_le(f, fr.color_width) || !read_u32_le(f, fr.color_height) ||
            !read_u32_le(f, csize)) {
            return false;
        }
        if (csize > 0u) {
            if (csize > 32u * 1024u * 1024u) {
                return false;
            }
            fr.color_rgb.resize(csize);
            if (!f.read(reinterpret_cast<char*>(fr.color_rgb.data()),
                        static_cast<std::streamsize>(csize))) {
                return false;
            }
        }
        out_frames.push_back(std::move(fr));
    }
    return !out_frames.empty();
}

std::optional<float> parse_json_float(const std::string& json, const char* key) {
    const std::string needle = std::string("\"") + key + "\":";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    const char* start = json.c_str() + pos + needle.size();
    char* end = nullptr;
    const float val = std::strtof(start, &end);
    if (end == start || !std::isfinite(val)) {
        return std::nullopt;
    }
    return val;
}

std::optional<OkIntrinsics> load_meta_intrinsics(
    const std::filesystem::path& meta_path, uint32_t width, uint32_t height) {
    std::ifstream mf(meta_path);
    if (!mf.is_open()) {
        return std::nullopt;
    }
    std::string content((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    const auto fx = parse_json_float(content, "fx");
    const auto fy = parse_json_float(content, "fy");
    const auto cx = parse_json_float(content, "cx");
    const auto cy = parse_json_float(content, "cy");
    if (!fx || !fy || !cx || !cy || *fx <= 0.0f || *fy <= 0.0f) {
        if (width == 640u && height == 480u) {
            return OkIntrinsics{580.0f, 580.0f, 320.0f, 240.0f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
        return OkIntrinsics{365.45f, 365.45f, 256.0f, 212.0f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    return OkIntrinsics{
        *fx,
        *fy,
        *cx,
        *cy,
        parse_json_float(content, "k1").value_or(0.0f),
        parse_json_float(content, "k2").value_or(0.0f),
        parse_json_float(content, "k3").value_or(0.0f),
        parse_json_float(content, "p1").value_or(0.0f),
        parse_json_float(content, "p2").value_or(0.0f),
    };
}

int test_synthetic_cpp20_span_helpers() {
    const OkOptions default_opts = ok_options_default();
    CPP_CHECK(default_opts.v2_color_format == 0u);
    for (uint8_t valid_fmt : std::array<uint8_t, 3>{
             0u, static_cast<uint8_t>(OK_COLOR_BGRX32), static_cast<uint8_t>(OK_COLOR_RGBA8)}) {
        OkOptions opts = default_opts;
        opts.v2_color_format = valid_fmt;
        bool valid_status = false;
        try {
            (void)openkinect::Source::open_by_serial(OK_GENERATION_V2, "NONEXISTENT-CPP20", opts);
        } catch (const openkinect::Error& e) {
            valid_status = (e.status() == OK_STATUS_DEVICE_NOT_FOUND ||
                            e.status() == OK_STATUS_UNSUPPORTED_BACKEND ||
                            e.status() == OK_STATUS_DRIVER);
        }
        CPP_CHECK(valid_status);
    }
    for (uint8_t invalid_fmt : std::array<uint8_t, 3>{
             static_cast<uint8_t>(OK_COLOR_RGB24), static_cast<uint8_t>(OK_COLOR_RAW), 99u}) {
        OkOptions opts = default_opts;
        opts.v2_color_format = invalid_fmt;
        bool rejected = false;
        try {
            (void)openkinect::Source::open_by_serial(OK_GENERATION_V2, "NONEXISTENT-CPP20", opts);
        } catch (const openkinect::Error& e) {
            rejected = (e.status() == OK_STATUS_INVALID_ARGUMENT);
        }
        CPP_CHECK(rejected);
    }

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

    // Direct OK_COLOR_RGBA8 roundtrip (zero swizzle pass-through + RGB24 pack).
    const std::array<uint8_t, 16> rgba8{10u, 20u, 30u, 255u, 40u, 50u, 60u, 255u,
                                        70u, 80u, 90u, 255u, 100u, 110u, 120u, 255u};
    src.push_mock_frame_f32(2, 2, d_f32, ir_f32, OK_COLOR_RGBA8, 2, 2, rgba8, 555, 666, 3);
    src.poll_events(0);
    CPP_CHECK(color_cb_ok);
    CPP_CHECK(color_frames == 3u);
    CPP_CHECK(rgb24_buf[0] == 10u && rgb24_buf[1] == 20u && rgb24_buf[2] == 30u);
    CPP_CHECK(rgba8_buf[0] == 10u && rgba8_buf[1] == 20u && rgba8_buf[2] == 30u &&
              rgba8_buf[3] == 255u);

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

int replay_cdump_clip(const std::filesystem::path& cdump_path, OkGeneration expected_gen) {
    uint32_t header_frames = 0;
    std::vector<KintFrame> frames;
    CPP_CHECK(read_kint_prefix(cdump_path, kMaxReplayFrames, header_frames, frames));
    CPP_CHECK(!frames.empty());

    const uint32_t dw = frames[0].depth_width;
    const uint32_t dh = frames[0].depth_height;
    const size_t npix = static_cast<size_t>(dw) * static_cast<size_t>(dh);
    const bool has_color = !frames[0].color_rgb.empty();
    const uint32_t cw = has_color ? frames[0].color_width : 0u;
    const uint32_t ch = has_color ? frames[0].color_height : 0u;

    auto meta_path = cdump_path;
    meta_path += ".meta.json";
    auto intr_opt = load_meta_intrinsics(meta_path, dw, dh);
    CPP_CHECK(intr_opt.has_value());
    const OkIntrinsics intr = *intr_opt;

    auto src = openkinect::Source::create_mock(expected_gen, "cdump-cpp20", intr, cw, ch);

    // Pre-allocate all callback buffers ONCE outside the 30 FPS callback path.
    std::vector<float> depth_f32(npix, 0.0f);
    std::vector<uint16_t> depth_u16(npix, 0u);
    std::vector<float> xyz(npix * 3u, 0.0f);
    std::vector<uint8_t> rgb24(has_color ? static_cast<size_t>(cw) * static_cast<size_t>(ch) * 3u : 0u);
    std::vector<uint8_t> rgba8(has_color ? static_cast<size_t>(cw) * static_cast<size_t>(ch) * 4u : 0u);

    const float* const f32_ptr = depth_f32.data();
    const float* const xyz_ptr = xyz.data();
    const uint8_t* const rgba_ptr = rgba8.data();

    size_t depth_count = 0;
    size_t color_count = 0;
    uint64_t prev_ts = 0;
    size_t valid_depth_samples = 0;
    bool depth_cb_ok = true;
    bool color_cb_ok = true;

    src.set_depth_callback([&](const OkDepthFrameView& view) {
        CB_CHECK(depth_cb_ok, view.width == dw && view.height == dh);
        CB_CHECK(depth_cb_ok, view.has_monotonic_ns == 1u);
        CB_CHECK(depth_cb_ok, view.monotonic_ns >= prev_ts);
        prev_ts = view.monotonic_ns;

        auto dspan = openkinect::depth_span_u16(view);
        CB_CHECK(depth_cb_ok, dspan.size() == npix);

        openkinect::depth_to_f32(view, depth_f32);
        openkinect::depth_to_u16(view, depth_u16);
        openkinect::depth_to_xyz(view, intr, xyz);
        CB_CHECK(depth_cb_ok, depth_f32.data() == f32_ptr);
        CB_CHECK(depth_cb_ok, xyz.data() == xyz_ptr);

        for (size_t i = 0; i < npix; i += 97u) {
            if (dspan[i] > 0u) {
                CB_CHECK(depth_cb_ok, std::isfinite(xyz[i * 3u + 0u]));
                CB_CHECK(depth_cb_ok, std::isfinite(xyz[i * 3u + 1u]));
                CB_CHECK(depth_cb_ok,
                         std::abs(xyz[i * 3u + 2u] - static_cast<float>(dspan[i])) < 1e-4f);
                valid_depth_samples++;
            } else {
                CB_CHECK(depth_cb_ok,
                         xyz[i * 3u + 0u] == 0.0f && xyz[i * 3u + 1u] == 0.0f &&
                             xyz[i * 3u + 2u] == 0.0f);
            }
        }
        depth_count++;
    });

    src.set_color_callback([&](const OkColorFrameView& view) {
        if (!has_color) {
            return;
        }
        CB_CHECK(color_cb_ok, view.format == OK_COLOR_RGB24);
        CB_CHECK(color_cb_ok, view.width == cw && view.height == ch);
        auto cspan = openkinect::color_span(view);
        CB_CHECK(color_cb_ok, cspan.size() == rgb24.size());
        openkinect::color_to_rgb24(view, rgb24);
        openkinect::color_to_rgba8(view, rgba8);
        CB_CHECK(color_cb_ok, rgba8.data() == rgba_ptr);
        CB_CHECK(color_cb_ok, rgba8[3] == 255u);
        color_count++;
    });

    src.start();
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& fr = frames[i];
        src.push_mock_frame_u16(
            fr.depth_width,
            fr.depth_height,
            fr.depth_mm,
            {},
            has_color ? OK_COLOR_RGB24 : 0u,
            fr.color_width,
            fr.color_height,
            fr.color_rgb,
            static_cast<uint64_t>(i * 33u),
            fr.timestamp_ns,
            static_cast<uint32_t>(i));
        src.poll_events(0);
    }
    src.stop();

    CPP_CHECK(depth_cb_ok);
    CPP_CHECK(color_cb_ok);
    CPP_CHECK(depth_count == frames.size());
    if (has_color) {
        CPP_CHECK(color_count == frames.size());
    }
    CPP_CHECK(valid_depth_samples > 0u);
    return 0;
}

}  // namespace

int main() {
    if (test_synthetic_cpp20_span_helpers() != 0) {
        return 1;
    }

    const char* env_dir = std::getenv("OPENKINECT_RECORDINGS_DIR");
    if (env_dir == nullptr || env_dir[0] == '\0') {
        env_dir = std::getenv("CALDERA_RECORDINGS_DIR");
    }
    if (env_dir == nullptr || env_dir[0] == '\0') {
        std::cout << "SKIP cpp20_replay .cdump checks: set OPENKINECT_RECORDINGS_DIR or CALDERA_RECORDINGS_DIR to run\n";
        std::cout << "cpp20_replay PASSED (synthetic)\n";
        return 0;
    }
    const std::filesystem::path recordings_dir(env_dir);

    if (!std::filesystem::exists(recordings_dir)) {
        std::cout << "SKIP cpp20_replay .cdump checks: missing " << recordings_dir << "\n";
        std::cout << "cpp20_replay PASSED (synthetic)\n";
        return 0;
    }

    struct ClipCase {
        const char* rel;
        OkGeneration gen;
    };
    const std::array<ClipCase, 7> clips{{
        {"01_static_flat.cdump", OK_GENERATION_V2},
        {"02_sculpted_terrain.cdump", OK_GENERATION_V2},
        {"03_hands_moving.cdump", OK_GENERATION_V2},
        {"office_2026_11_25/dual_06_charuco_rgb_v1.cdump", OK_GENERATION_V1},
        {"office_2026_11_25/dual_06_charuco_rgb_v2.cdump", OK_GENERATION_V2},
        {"office_2026_12_07/01_flat_v1.cdump", OK_GENERATION_V1},
        {"office_2026_12_07/01_flat_v2.cdump", OK_GENERATION_V2},
    }};

    size_t replayed = 0;
    for (const auto& c : clips) {
        const auto p = recordings_dir / c.rel;
        if (std::filesystem::exists(p)) {
            if (replay_cdump_clip(p, c.gen) != 0) {
                return 1;
            }
            replayed++;
        }
    }
    CPP_CHECK(replayed > 0u);
    std::cout << "cpp20_replay PASSED (" << replayed << " real .cdump clips replayed)\n";
    return 0;
}
