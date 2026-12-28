#include "openkinect.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(OkDimensions) == 8u, "OkDimensions size mismatch");
_Static_assert(sizeof(OkIntrinsics) == 36u, "OkIntrinsics size mismatch");
_Static_assert(sizeof(OkOptions) == 24u, "OkOptions size mismatch");
_Static_assert(offsetof(OkOptions, v2_color_format) == 15u, "OkOptions::v2_color_format offset mismatch");
_Static_assert(offsetof(OkOptions, min_depth_mm) == 16u, "OkOptions::min_depth_mm offset mismatch");
_Static_assert(sizeof(OkDeviceInfo) == 76u, "OkDeviceInfo size mismatch");
_Static_assert(sizeof(OkMetadata) == 188u, "OkMetadata size mismatch");
_Static_assert(offsetof(OkMetadata, intrinsics) == 24u, "OkMetadata::intrinsics offset mismatch");
_Static_assert(offsetof(OkDepthFrameView, device_ticks) == 16u, "OkDepthFrameView::device_ticks offset");
_Static_assert(offsetof(OkDepthFrameView, depth_ptr) == 40u, "OkDepthFrameView::depth_ptr offset");
_Static_assert(offsetof(OkColorFrameView, device_ticks) == 16u, "OkColorFrameView::device_ticks offset");
_Static_assert(offsetof(OkColorFrameView, data_ptr) == 40u, "OkColorFrameView::data_ptr offset");

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            fprintf(stderr, "c11_smoke FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

typedef struct DepthCapture {
    int count;
    OkStatus last_status;
    uint32_t last_width;
    uint32_t last_height;
    OkDepthFormat last_format;
    OkIrFormat last_ir_format;
    uint64_t last_monotonic_ns;
    uint32_t last_sequence;
    OkIntrinsics intrinsics;
    float depth_f32[16];
    uint16_t depth_u16[16];
    float ir_f32[16];
    uint16_t ir_u16[16];
    float xyz[48];
} DepthCapture;

typedef struct ColorCapture {
    int count;
    OkStatus last_status;
    OkColorFormat last_format;
    uint8_t rgb24[48];
    uint8_t rgba8[64];
} ColorCapture;

static void on_depth(const OkDepthFrameView* view, void* user_data) {
    DepthCapture* cap = (DepthCapture*)user_data;
    if (view == NULL || cap == NULL) {
        return;
    }
    cap->count += 1;
    cap->last_width = view->width;
    cap->last_height = view->height;
    cap->last_format = view->depth_format;
    cap->last_ir_format = view->ir_format;
    cap->last_monotonic_ns = view->has_monotonic_ns ? view->monotonic_ns : 0u;
    cap->last_sequence = view->has_sequence ? view->sequence : 0u;

    cap->last_status = ok_depth_view_to_f32(view, cap->depth_f32, 16u);
    if (cap->last_status != OK_STATUS_OK) {
        return;
    }
    cap->last_status = ok_depth_view_to_u16(view, cap->depth_u16, 16u);
    if (cap->last_status != OK_STATUS_OK) {
        return;
    }
    cap->last_status = ok_depth_view_ir_to_f32(view, cap->ir_f32, 16u);
    if (cap->last_status != OK_STATUS_OK) {
        return;
    }
    cap->last_status = ok_depth_view_ir_to_u16(view, cap->ir_u16, 16u);
    if (cap->last_status != OK_STATUS_OK) {
        return;
    }
    cap->last_status = ok_depth_view_to_xyz(view, &cap->intrinsics, cap->xyz, 48u);
}

static void on_color(const OkColorFrameView* view, void* user_data) {
    ColorCapture* cap = (ColorCapture*)user_data;
    if (view == NULL || cap == NULL) {
        return;
    }
    cap->count += 1;
    cap->last_format = view->format;
    cap->last_status = ok_color_view_to_rgb24(view, cap->rgb24, 48u);
    if (cap->last_status != OK_STATUS_OK) {
        return;
    }
    cap->last_status = ok_color_view_to_rgba8(view, cap->rgba8, 64u);
}

int main(void) {
    OkOptions opts = ok_options_default();
    CHECK(opts.enable_color == 1u);
    CHECK(opts.depth_compute == OK_DEPTH_COMPUTE_CPU);
    CHECK(opts.v2_color_format == 0u);
    CHECK(OK_DEPTH_COMPUTE_AUTO == 3u);

    /* Validate OkOptions::v2_color_format parsing (0, BGRX32, RGBA8 valid; others rejected). */
    const uint8_t valid_v2_fmts[3] = {0u, (uint8_t)OK_COLOR_BGRX32, (uint8_t)OK_COLOR_RGBA8};
    for (size_t i = 0; i < 3u; ++i) {
        OkOptions v2_opts = opts;
        v2_opts.v2_color_format = valid_v2_fmts[i];
        OkSource* probe_src = NULL;
        OkStatus st = ok_source_open_by_serial(OK_GENERATION_V2, "NONEXISTENT-C11", &v2_opts, &probe_src);
        CHECK(st == OK_STATUS_DEVICE_NOT_FOUND || st == OK_STATUS_UNSUPPORTED_BACKEND || st == OK_STATUS_DRIVER);
        CHECK(probe_src == NULL);
    }
    const uint8_t invalid_v2_fmts[3] = {(uint8_t)OK_COLOR_RGB24, (uint8_t)OK_COLOR_RAW, 99u};
    for (size_t i = 0; i < 3u; ++i) {
        OkOptions bad_opts = opts;
        bad_opts.v2_color_format = invalid_v2_fmts[i];
        OkSource* probe_src = NULL;
        CHECK(ok_source_open_by_serial(OK_GENERATION_V2, "NONEXISTENT-C11", &bad_opts, &probe_src) ==
              OK_STATUS_INVALID_ARGUMENT);
        CHECK(probe_src == NULL);
    }

    uint64_t t0 = ok_host_monotonic_ns();
    uint64_t t1 = ok_host_monotonic_ns();
    CHECK(t1 >= t0);

    CHECK(ok_source_create_mock(OK_GENERATION_V2, NULL, NULL, 0u, 0u, NULL) == OK_STATUS_NULL_POINTER);
    CHECK(ok_last_error()[0] != '\0');
    ok_clear_error();
    CHECK(ok_last_error()[0] == '\0');

    OkIntrinsics intr = {
        2.0f, 4.0f, 1.0f, 0.5f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    OkSource* src = NULL;
    CHECK(ok_source_create_mock(OK_GENERATION_V2, "c11-mock", &intr, 4u, 4u, &src) == OK_STATUS_OK);
    CHECK(src != NULL);

    OkMetadata meta;
    memset(&meta, 0, sizeof(meta));
    CHECK(ok_source_metadata(src, &meta) == OK_STATUS_OK);
    CHECK(meta.generation == OK_GENERATION_V2);
    CHECK(meta.has_intrinsics == 1u);
    CHECK(meta.has_color == 1u);
    CHECK(meta.color_dimensions.width == 4u);
    CHECK(meta.color_dimensions.height == 4u);
    CHECK(strcmp(meta.serial, "c11-mock") == 0);

    DepthCapture dcap;
    memset(&dcap, 0, sizeof(dcap));
    dcap.intrinsics = intr;

    ColorCapture ccap;
    memset(&ccap, 0, sizeof(ccap));

    CHECK(ok_source_set_depth_callback(src, on_depth, &dcap) == OK_STATUS_OK);
    CHECK(ok_source_set_color_callback(src, on_color, &ccap) == OK_STATUS_OK);
    CHECK(ok_source_is_streaming(src) == 0);
    CHECK(ok_source_start(src) == OK_STATUS_OK);
    CHECK(ok_source_is_streaming(src) == 1);

    uint16_t depth_u16[16];
    uint16_t ir_u16[16];
    uint8_t bgrx[64];
    for (size_t i = 0; i < 16u; ++i) {
        depth_u16[i] = (i == 0u) ? 0u : (uint16_t)(1000u + i * 10u);
        ir_u16[i] = (uint16_t)(500u + i);
        bgrx[i * 4u + 0u] = 30u; /* B */
        bgrx[i * 4u + 1u] = 20u; /* G */
        bgrx[i * 4u + 2u] = 10u; /* R */
        bgrx[i * 4u + 3u] = 0u;  /* X */
    }

    CHECK(ok_mock_push_frame_u16(
              src,
              4u,
              4u,
              depth_u16,
              16u,
              ir_u16,
              16u,
              OK_COLOR_BGRX32,
              4u,
              4u,
              bgrx,
              64u,
              777u,
              123456789ULL,
              7u) == OK_STATUS_OK);
    CHECK(ok_source_poll_events(src, 0) == OK_STATUS_OK);

    CHECK(dcap.count == 1);
    CHECK(dcap.last_status == OK_STATUS_OK);
    CHECK(dcap.last_format == OK_DEPTH_MM_U16);
    CHECK(dcap.last_ir_format == OK_IR_U16);
    CHECK(dcap.last_monotonic_ns == 123456789ULL);
    CHECK(dcap.last_sequence == 7u);
    CHECK(dcap.depth_u16[0] == 0u);
    CHECK(dcap.depth_u16[1] == 1010u);
    CHECK(dcap.ir_u16[3] == 503u);
    CHECK(fabsf(dcap.ir_f32[3] - 503.0f) < 1e-4f);
    CHECK(fabsf(dcap.xyz[0]) < 1e-6f && fabsf(dcap.xyz[1]) < 1e-6f && fabsf(dcap.xyz[2]) < 1e-6f);

    float px10[3] = {0.0f, 0.0f, 0.0f};
    CHECK(ok_project_pixel_to_3d(&intr, 1.0f, 0.0f, 1010.0f, px10) == OK_STATUS_OK);
    CHECK(fabsf(dcap.xyz[3] - px10[0]) < 1e-3f);
    CHECK(fabsf(dcap.xyz[4] - px10[1]) < 1e-3f);
    CHECK(fabsf(dcap.xyz[5] - px10[2]) < 1e-3f);

    CHECK(ccap.count == 1);
    CHECK(ccap.last_status == OK_STATUS_OK);
    CHECK(ccap.last_format == OK_COLOR_BGRX32);
    CHECK(ccap.rgb24[0] == 10u && ccap.rgb24[1] == 20u && ccap.rgb24[2] == 30u);
    CHECK(ccap.rgba8[0] == 10u && ccap.rgba8[1] == 20u && ccap.rgba8[2] == 30u && ccap.rgba8[3] == 255u);

    float depth_f32[16];
    float ir_f32[16];
    uint8_t rgb24[48];
    for (size_t i = 0; i < 16u; ++i) {
        depth_f32[i] = (i == 0u) ? 0.0f : (1500.0f + (float)i);
        ir_f32[i] = 321.6f;
        rgb24[i * 3u + 0u] = 90u;
        rgb24[i * 3u + 1u] = 80u;
        rgb24[i * 3u + 2u] = 70u;
    }

    CHECK(ok_mock_push_frame_f32(
              src,
              4u,
              4u,
              depth_f32,
              16u,
              ir_f32,
              16u,
              OK_COLOR_RGB24,
              4u,
              4u,
              rgb24,
              48u,
              888u,
              987654321ULL,
              8u) == OK_STATUS_OK);
    CHECK(ok_source_poll_events(src, -1) == OK_STATUS_OK);

    CHECK(dcap.count == 2);
    CHECK(dcap.last_status == OK_STATUS_OK);
    CHECK(dcap.last_format == OK_DEPTH_MM_F32);
    CHECK(dcap.last_ir_format == OK_IR_F32);
    CHECK(dcap.ir_u16[0] == 322u);
    CHECK(ccap.count == 2);
    CHECK(ccap.last_format == OK_COLOR_RGB24);
    CHECK(ccap.rgb24[0] == 90u && ccap.rgb24[1] == 80u && ccap.rgb24[2] == 70u);
    CHECK(ccap.rgba8[3] == 255u);

    uint8_t rgba8_in[64];
    for (size_t i = 0; i < 16u; ++i) {
        rgba8_in[i * 4u + 0u] = 15u;
        rgba8_in[i * 4u + 1u] = 25u;
        rgba8_in[i * 4u + 2u] = 35u;
        rgba8_in[i * 4u + 3u] = 255u;
    }
    CHECK(ok_mock_push_frame_f32(
              src,
              4u,
              4u,
              depth_f32,
              16u,
              ir_f32,
              16u,
              OK_COLOR_RGBA8,
              4u,
              4u,
              rgba8_in,
              64u,
              999u,
              1122334455ULL,
              9u) == OK_STATUS_OK);
    CHECK(ok_source_poll_events(src, 0) == OK_STATUS_OK);
    CHECK(ccap.count == 3);
    CHECK(ccap.last_format == OK_COLOR_RGBA8);
    CHECK(ccap.rgb24[0] == 15u && ccap.rgb24[1] == 25u && ccap.rgb24[2] == 35u);
    CHECK(ccap.rgba8[0] == 15u && ccap.rgba8[1] == 25u && ccap.rgba8[2] == 35u && ccap.rgba8[3] == 255u);

    /* Validate negative error codes for missing IR and RAW color. */
    OkDepthFrameView no_ir_view;
    memset(&no_ir_view, 0, sizeof(no_ir_view));
    no_ir_view.depth_format = OK_DEPTH_MM_U16;
    no_ir_view.ir_format = OK_IR_NONE;
    no_ir_view.width = 4u;
    no_ir_view.height = 4u;
    no_ir_view.depth_ptr = depth_u16;
    no_ir_view.depth_len = 16u;
    CHECK(ok_depth_view_ir_to_f32(&no_ir_view, dcap.ir_f32, 16u) == OK_STATUS_INVALID_ARGUMENT);

    OkColorFrameView raw_cview;
    memset(&raw_cview, 0, sizeof(raw_cview));
    raw_cview.format = OK_COLOR_RAW;
    raw_cview.width = 4u;
    raw_cview.height = 4u;
    raw_cview.data_ptr = rgb24;
    raw_cview.data_len = 48u;
    CHECK(ok_color_view_to_rgb24(&raw_cview, ccap.rgb24, 48u) == OK_STATUS_UNSUPPORTED_BACKEND);

    /* Overlapping input/output buffers must be rejected cleanly. */
    CHECK(ok_depth_view_to_u16(&no_ir_view, depth_u16, 16u) == OK_STATUS_INVALID_ARGUMENT);
    OkColorFrameView overlap_cview;
    memset(&overlap_cview, 0, sizeof(overlap_cview));
    overlap_cview.format = OK_COLOR_BGRX32;
    overlap_cview.width = 4u;
    overlap_cview.height = 4u;
    overlap_cview.data_ptr = bgrx;
    overlap_cview.data_len = 64u;
    CHECK(ok_color_view_to_rgba8(&overlap_cview, bgrx, 64u) == OK_STATUS_INVALID_ARGUMENT);

    /* Clearing callbacks stops delivery without error. */
    CHECK(ok_source_set_depth_callback(src, NULL, NULL) == OK_STATUS_OK);
    CHECK(ok_source_set_color_callback(src, NULL, NULL) == OK_STATUS_OK);
    CHECK(ok_mock_push_depth_u16(src, 4u, 4u, depth_u16, 16u, NULL, 0u, 999u) == OK_STATUS_OK);
    CHECK(ok_source_poll_events(src, 0) == OK_STATUS_OK);
    CHECK(dcap.count == 3);
    CHECK(ccap.count == 3);

    /* Failed open/create zeroes out_source. */
    OkSource* bad_src = src;
    CHECK(ok_source_create_mock(999u, NULL, NULL, 0u, 0u, &bad_src) == OK_STATUS_INVALID_ARGUMENT);
    CHECK(bad_src == NULL);

    CHECK(ok_source_stop(src) == OK_STATUS_OK);
    CHECK(ok_source_is_streaming(src) == 0);
    ok_source_destroy(src);
    ok_source_destroy(NULL);

    printf("c11_smoke PASSED\n");
    return 0;
}
