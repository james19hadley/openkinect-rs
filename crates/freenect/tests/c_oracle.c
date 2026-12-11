/*
 * Test-only C parity oracle for `crates/freenect` differential tests.
 * Includes unmodified reference C implementations directly from `reference/libfreenect/src/`.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "freenect_internal.h"
#include "registration.h"
#include "cameras.h"
#include "flags.h"

/* Minimal link stubs for functions unused by the offline math/unpack/registration oracle. */
void fn_log(freenect_context *ctx, freenect_loglevel level, const char *fmt, ...) {
    (void)ctx; (void)level; (void)fmt;
}
int send_cmd(freenect_device *dev, uint16_t cmd, void *cmdbuf, unsigned int cmd_len, void *replybuf, int reply_len) {
    (void)dev; (void)cmd; (void)cmdbuf; (void)cmd_len; (void)replybuf; (void)reply_len;
    return -1;
}
int write_register(freenect_device *dev, uint16_t reg, uint16_t data) {
    (void)dev; (void)reg; (void)data;
    return -1;
}
int fnusb_get_max_iso_packet_size(fnusb_dev *dev, unsigned char endpoint, int default_size) {
    (void)dev; (void)endpoint;
    return default_size;
}
int fnusb_start_iso(fnusb_dev *dev, fnusb_isoc_stream *strm, fnusb_iso_cb cb, unsigned char endpoint, int xfers, int pkts, int len) {
    (void)dev; (void)strm; (void)cb; (void)endpoint; (void)xfers; (void)pkts; (void)len;
    return -1;
}
int fnusb_stop_iso(fnusb_dev *dev, fnusb_isoc_stream *strm) {
    (void)dev; (void)strm;
    return 0;
}
int fnusb_control(fnusb_dev *dev, uint8_t bmRequestType, uint8_t bRequest, uint16_t wValue, uint16_t wIndex, uint8_t *data, uint16_t wLength) {
    (void)dev; (void)bmRequestType; (void)bRequest; (void)wValue; (void)wIndex; (void)data; (void)wLength;
    return -1;
}
int fnusb_bulk(fnusb_dev *dev, uint8_t endpoint, uint8_t *data, int len, int *transferred) {
    (void)dev; (void)endpoint; (void)data; (void)len; (void)transferred;
    return -1;
}
int fnusb_set_led_alt(libusb_device_handle *dev, freenect_context *ctx, freenect_led_options state) {
    (void)dev; (void)ctx; (void)state;
    return -1;
}

#include "cameras.c"
#include "registration.c"

static int read_exact(void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        size_t r = fread(p + got, 1, n - got, stdin);
        if (r == 0) return 0;
        got += r;
    }
    return 1;
}

static void write_exact(const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        size_t w = fwrite(p + sent, 1, n - sent, stdout);
        if (w == 0) exit(2);
        sent += w;
    }
}

static int read_reg_setup(freenect_device *dev) {
    memset(dev, 0, sizeof(*dev));
    if (!read_exact(&dev->registration.reg_info, sizeof(freenect_reg_info))) return 0;
    if (!read_exact(&dev->registration.reg_pad_info, sizeof(freenect_reg_pad_info))) return 0;
    if (!read_exact(&dev->registration.zero_plane_info, sizeof(freenect_zero_plane_info))) return 0;
    if (!read_exact(&dev->registration.const_shift, sizeof(double))) return 0;
    freenect_init_registration(dev);
    return 1;
}

enum {
    OP_UNPACK_11 = 1,
    OP_UNPACK_16 = 2,
    OP_UNPACK_8 = 3,
    OP_BAYER_RGB = 4,
    OP_UYVY_RGB = 5,
    OP_REG_TABLES = 6,
    OP_APPLY_DEPTH_MM_PACKED = 7,
    OP_APPLY_DEPTH_MM_UNPACKED = 8,
    OP_APPLY_REG_PACKED = 9,
    OP_APPLY_REG_UNPACKED = 10,
    OP_MAP_RGB_TO_DEPTH = 11,
    OP_CAMERA_TO_WORLD = 12,
    OP_STREAM_PROCESS = 13
};

int main(void) {
    uint32_t op = 0;
    while (read_exact(&op, sizeof(op))) {
        switch (op) {
            case OP_UNPACK_11: {
                uint32_t n = 0;
                if (!read_exact(&n, 4)) return 1;
                size_t raw_len = (size_t)(n / 8) * 11;
                uint8_t *raw = (uint8_t *)malloc(raw_len ? raw_len : 1);
                uint16_t *out = (uint16_t *)calloc(n ? n : 1, sizeof(uint16_t));
                if (!read_exact(raw, raw_len)) return 1;
                convert_packed11_to_16bit(raw, out, (int)n);
                write_exact(out, (size_t)n * sizeof(uint16_t));
                free(raw);
                free(out);
                break;
            }
            case OP_UNPACK_16: {
                uint32_t vw = 0, n = 0;
                if (!read_exact(&vw, 4) || !read_exact(&n, 4)) return 1;
                size_t raw_len = ((size_t)n * vw + 7) / 8;
                uint8_t *raw = (uint8_t *)malloc(raw_len ? raw_len : 1);
                uint16_t *out = (uint16_t *)calloc(n ? n : 1, sizeof(uint16_t));
                if (!read_exact(raw, raw_len)) return 1;
                convert_packed_to_16bit(raw, out, (int)vw, (int)n);
                write_exact(out, (size_t)n * sizeof(uint16_t));
                free(raw);
                free(out);
                break;
            }
            case OP_UNPACK_8: {
                uint32_t vw = 0, n = 0;
                if (!read_exact(&vw, 4) || !read_exact(&n, 4)) return 1;
                size_t raw_len = ((size_t)n * vw + 7) / 8;
                uint8_t *raw = (uint8_t *)malloc(raw_len ? raw_len : 1);
                uint8_t *out = (uint8_t *)calloc(n ? n : 1, 1);
                if (!read_exact(raw, raw_len)) return 1;
                convert_packed_to_8bit(raw, out, (int)vw, (int)n);
                write_exact(out, (size_t)n);
                free(raw);
                free(out);
                break;
            }
            case OP_BAYER_RGB: {
                uint32_t w = 0, h = 0;
                if (!read_exact(&w, 4) || !read_exact(&h, 4)) return 1;
                size_t src_len = (size_t)w * h;
                size_t dst_len = src_len * 3;
                uint8_t *src = (uint8_t *)malloc(src_len);
                uint8_t *dst = (uint8_t *)calloc(dst_len, 1);
                if (!read_exact(src, src_len)) return 1;
                freenect_frame_mode mode = {0};
                mode.width = (int16_t)w;
                mode.height = (int16_t)h;
                convert_bayer_to_rgb(src, dst, mode);
                write_exact(dst, dst_len);
                free(src);
                free(dst);
                break;
            }
            case OP_UYVY_RGB: {
                uint32_t w = 0, h = 0;
                if (!read_exact(&w, 4) || !read_exact(&h, 4)) return 1;
                size_t src_len = (size_t)w * h * 2;
                size_t dst_len = (size_t)w * h * 3;
                uint8_t *src = (uint8_t *)malloc(src_len);
                uint8_t *dst = (uint8_t *)calloc(dst_len, 1);
                if (!read_exact(src, src_len)) return 1;
                freenect_frame_mode mode = {0};
                mode.width = (int16_t)w;
                mode.height = (int16_t)h;
                convert_uyvy_to_rgb(src, dst, mode);
                write_exact(dst, dst_len);
                free(src);
                free(dst);
                break;
            }
            case OP_REG_TABLES: {
                freenect_device dev;
                if (!read_reg_setup(&dev)) return 1;
                write_exact(dev.registration.raw_to_mm_shift, DEPTH_MAX_RAW_VALUE * sizeof(uint16_t));
                write_exact(dev.registration.depth_to_rgb_shift, DEPTH_MAX_METRIC_VALUE * sizeof(int32_t));
                write_exact(dev.registration.registration_table, DEPTH_X_RES * DEPTH_Y_RES * 2 * sizeof(int32_t));
                freenect_destroy_registration(&dev.registration);
                break;
            }
            case OP_APPLY_DEPTH_MM_PACKED: {
                freenect_device dev;
                if (!read_reg_setup(&dev)) return 1;
                size_t in_len = DEPTH_X_RES * DEPTH_Y_RES * 11 / 8;
                uint8_t *in = (uint8_t *)malloc(in_len);
                uint16_t *out = (uint16_t *)calloc(DEPTH_X_RES * DEPTH_Y_RES, sizeof(uint16_t));
                if (!read_exact(in, in_len)) return 1;
                freenect_apply_depth_to_mm(&dev, in, out);
                write_exact(out, DEPTH_X_RES * DEPTH_Y_RES * sizeof(uint16_t));
                free(in);
                free(out);
                freenect_destroy_registration(&dev.registration);
                break;
            }
            case OP_APPLY_DEPTH_MM_UNPACKED: {
                freenect_device dev;
                if (!read_reg_setup(&dev)) return 1;
                size_t pixels = DEPTH_X_RES * DEPTH_Y_RES;
                uint16_t *in = (uint16_t *)malloc(pixels * sizeof(uint16_t));
                uint16_t *out = (uint16_t *)calloc(pixels, sizeof(uint16_t));
                if (!read_exact(in, pixels * sizeof(uint16_t))) return 1;
                freenect_apply_depth_unpacked_to_mm(&dev, in, out);
                write_exact(out, pixels * sizeof(uint16_t));
                free(in);
                free(out);
                freenect_destroy_registration(&dev.registration);
                break;
            }
            case OP_APPLY_REG_PACKED: {
                freenect_device dev;
                if (!read_reg_setup(&dev)) return 1;
                size_t in_len = DEPTH_X_RES * DEPTH_Y_RES * 11 / 8;
                uint8_t *in = (uint8_t *)malloc(in_len);
                uint16_t *out = (uint16_t *)calloc(DEPTH_X_RES * DEPTH_Y_RES, sizeof(uint16_t));
                if (!read_exact(in, in_len)) return 1;
                freenect_apply_registration(&dev, in, out, false);
                write_exact(out, DEPTH_X_RES * DEPTH_Y_RES * sizeof(uint16_t));
                free(in);
                free(out);
                freenect_destroy_registration(&dev.registration);
                break;
            }
            case OP_APPLY_REG_UNPACKED: {
                freenect_device dev;
                if (!read_reg_setup(&dev)) return 1;
                size_t pixels = DEPTH_X_RES * DEPTH_Y_RES;
                uint16_t *in = (uint16_t *)malloc(pixels * sizeof(uint16_t));
                uint16_t *out = (uint16_t *)calloc(pixels, sizeof(uint16_t));
                if (!read_exact(in, pixels * sizeof(uint16_t))) return 1;
                freenect_apply_registration(&dev, (uint8_t *)in, out, true);
                write_exact(out, pixels * sizeof(uint16_t));
                free(in);
                free(out);
                freenect_destroy_registration(&dev.registration);
                break;
            }
            case OP_MAP_RGB_TO_DEPTH: {
                freenect_device dev;
                if (!read_reg_setup(&dev)) return 1;
                size_t pixels = DEPTH_X_RES * DEPTH_Y_RES;
                uint16_t *depth_mm = (uint16_t *)malloc(pixels * sizeof(uint16_t));
                uint8_t *rgb_raw = (uint8_t *)malloc(pixels * 3);
                uint8_t *rgb_reg = (uint8_t *)calloc(pixels * 3, 1);
                if (!read_exact(depth_mm, pixels * sizeof(uint16_t))) return 1;
                if (!read_exact(rgb_raw, pixels * 3)) return 1;
                freenect_map_rgb_to_depth(&dev, depth_mm, rgb_raw, rgb_reg);
                write_exact(rgb_reg, pixels * 3);
                free(depth_mm);
                free(rgb_raw);
                free(rgb_reg);
                freenect_destroy_registration(&dev.registration);
                break;
            }
            case OP_CAMERA_TO_WORLD: {
                freenect_device dev;
                memset(&dev, 0, sizeof(dev));
                int32_t cx = 0, cy = 0, wz = 0;
                if (!read_exact(&dev.registration.zero_plane_info, sizeof(freenect_zero_plane_info))) return 1;
                if (!read_exact(&cx, 4) || !read_exact(&cy, 4) || !read_exact(&wz, 4)) return 1;
                double wx = 0.0, wy = 0.0;
                freenect_camera_to_world(&dev, cx, cy, wz, &wx, &wy);
                write_exact(&wx, sizeof(double));
                write_exact(&wy, sizeof(double));
                break;
            }
            case OP_STREAM_PROCESS: {
                uint8_t flag = 0, var_len = 0;
                uint32_t pkt_size = 0, frame_size = 0, num_pkts = 0;
                if (!read_exact(&flag, 1) || !read_exact(&var_len, 1)) return 1;
                if (!read_exact(&pkt_size, 4) || !read_exact(&frame_size, 4) || !read_exact(&num_pkts, 4)) return 1;
                freenect_context ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.log_level = LL_FATAL;
                packet_stream strm;
                memset(&strm, 0, sizeof(strm));
                strm.flag = flag;
                strm.variable_length = var_len;
                strm.pkt_size = (int)pkt_size;
                stream_init(&ctx, &strm, 0, (int)frame_size);
                for (uint32_t i = 0; i < num_pkts; i++) {
                    uint32_t plen = 0;
                    if (!read_exact(&plen, 4)) return 1;
                    uint8_t *p = (uint8_t *)malloc(plen ? plen : 1);
                    if (!read_exact(p, plen)) return 1;
                    int32_t got = (int32_t)stream_process(&ctx, &strm, p, (int)plen, NULL, NULL);
                    uint8_t synced = (uint8_t)(strm.synced ? 1 : 0);
                    int32_t pkt_num = (int32_t)strm.pkt_num;
                    uint32_t lost_pkts = (uint32_t)strm.lost_pkts;
                    uint32_t valid_frames = (uint32_t)strm.valid_frames;
                    uint32_t ts = strm.timestamp;
                    write_exact(&got, 4);
                    write_exact(&synced, 1);
                    write_exact(&pkt_num, 4);
                    write_exact(&lost_pkts, 4);
                    write_exact(&valid_frames, 4);
                    write_exact(&ts, 4);
                    free(p);
                }
                write_exact(strm.raw_buf, frame_size);
                stream_freebufs(&ctx, &strm);
                break;
            }
            default:
                return 3;
        }
        fflush(stdout);
    }
    return 0;
}
