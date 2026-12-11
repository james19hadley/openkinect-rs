/*
 * Test-only C++ parity oracle for `crates/freenect2` differential tests.
 * Includes unmodified reference headers and `cpu_depth_packet_processor.cpp`
 * directly from `reference/libfreenect2/`.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/logging.h>
#include <libfreenect2/logger.h>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/registration.h>
#include <libfreenect2/protocol/command.h>
#include <libfreenect2/protocol/command_transaction.h>
#include <libfreenect2/protocol/response.h>
#include <turbojpeg.h>

#ifndef ORACLE_LIB_MODE
#include <libfreenect2/allocator.h>
#include <libfreenect2/rgb_packet_processor.h>

/* Minimal link stubs for logging, timing, Frame, and Config unused by P0 loading. */
namespace libfreenect2
{
Logger *getGlobalLogger() { return NULL; }

WithPerfLogging::WithPerfLogging() : impl_(NULL) {}
WithPerfLogging::~WithPerfLogging() {}
void WithPerfLogging::startTiming() {}
std::ostream &WithPerfLogging::stopTiming(std::ostream &stream) { return stream; }

static std::ostream &null_ostream()
{
  static std::ostringstream sink;
  sink.str("");
  sink.clear();
  return sink;
}

LogMessage::LogMessage(Logger *logger, Logger::Level level)
  : logger_(logger), level_(level) {}
LogMessage::LogMessage(Logger *logger, Logger::Level level, const char *)
  : logger_(logger), level_(level) {}
LogMessage::~LogMessage() {}
std::ostream &LogMessage::stream() { return null_ostream(); }

Frame::Frame(size_t w, size_t h, size_t bpp, unsigned char *data_)
  : width(w),
    height(h),
    bytes_per_pixel(bpp),
    data(data_),
    timestamp(0),
    sequence(0),
    exposure(0.0f),
    gain(0.0f),
    gamma(0.0f),
    status(0),
    format(Frame::Invalid),
    rawdata(NULL)
{
  if (!data_)
  {
    rawdata = new unsigned char[w * h * bpp];
    data = rawdata;
  }
}

Frame::~Frame()
{
  delete[] rawdata;
}

FrameListener::~FrameListener() {}

Freenect2Device::Config::Config()
  : MinDepth(0.5f),
    MaxDepth(4.5f),
    EnableBilateralFilter(true),
    EnableEdgeAwareFilter(true) {}

PoolAllocator::PoolAllocator() : impl_(NULL) {}
PoolAllocator::PoolAllocator(Allocator *) : impl_(NULL) {}
PoolAllocator::~PoolAllocator() {}
Buffer *PoolAllocator::allocate(size_t size)
{
  Buffer *b = new Buffer();
  b->capacity = size;
  b->length = 0;
  b->data = new unsigned char[size];
  b->allocator = this;
  return b;
}
void PoolAllocator::free(Buffer *b)
{
  if (b)
  {
    delete[] b->data;
    delete b;
  }
}
} // namespace libfreenect2

#include "depth_packet_processor.cpp"
#include "cpu_depth_packet_processor.cpp"
#include "rgb_packet_processor.cpp"
#include "turbo_jpeg_rgb_packet_processor.cpp"
#include "depth_packet_stream_parser.cpp"
#include "rgb_packet_stream_parser.cpp"
#endif

namespace
{
bool read_exact(void *buf, size_t n)
{
  uint8_t *p = static_cast<uint8_t *>(buf);
  size_t got = 0;
  while (got < n)
  {
    size_t r = std::fread(p + got, 1, n - got, stdin);
    if (r == 0)
      return false;
    got += r;
  }
  return true;
}

void write_exact(const void *buf, size_t n)
{
  const uint8_t *p = static_cast<const uint8_t *>(buf);
  size_t sent = 0;
  while (sent < n)
  {
    size_t w = std::fwrite(p + sent, 1, n - sent, stdout);
    if (w == 0)
      std::exit(2);
    sent += w;
  }
}

void write_u32(uint32_t v) { write_exact(&v, sizeof(v)); }
void write_u16(uint16_t v) { write_exact(&v, sizeof(v)); }
void write_f32(float v) { write_exact(&v, sizeof(v)); }

void emit_command(const libfreenect2::protocol::CommandBase &cmd)
{
  write_u32(cmd.size());
  write_u32(cmd.maxResponseLength());
  write_u32(cmd.minResponseLength());
  write_u32(cmd.sequence());
  write_exact(cmd.data(), cmd.size());
}

enum Op : uint32_t
{
  OP_STRUCT_SIZES = 1,
  OP_ENCODE_COMMAND = 2,
  OP_SERIAL_NUMBER = 3,
  OP_FIRMWARE_VERSION = 4,
  OP_STATUS_0X090000 = 5,
  OP_COLOR_SETTING_RESP = 6,
  OP_DEPTH_CAMERA_PARAMS = 7,
  OP_RGB_CAMERA_PARAMS = 8,
  OP_P0_TABLES = 9,
  OP_IR_CAMERA_TABLES = 10,
  OP_TRIG_TABLES = 11,
  OP_DECODE_PIXEL = 12,
  OP_TOF_PROCESS = 13,
  OP_JPEG_COMPRESS_AND_PROCESS = 14,
  OP_REG_INIT = 15,
  OP_REG_APPLY_POINT = 16,
  OP_REG_UNDISTORT = 17,
  OP_REG_APPLY_FRAME = 18,
  OP_REG_POINT_XYZ = 19,
  OP_REG_POINT_XYZRGB = 20,
  OP_DEPTH_STREAM_PARSE = 21,
  OP_RGB_STREAM_PARSE = 22,
};

#ifndef ORACLE_LIB_MODE
struct OracleFrameListener : public libfreenect2::FrameListener
{
  std::vector<float> ir;
  std::vector<float> depth;
  std::vector<uint8_t> color;

  bool onNewFrame(libfreenect2::Frame::Type type, libfreenect2::Frame *frame)
  {
    const size_t n = 512 * 424;
    if (type == libfreenect2::Frame::Ir && frame && frame->data)
    {
      ir.resize(n);
      std::memcpy(ir.data(), frame->data, n * sizeof(float));
    }
    else if (type == libfreenect2::Frame::Depth && frame && frame->data)
    {
      depth.resize(n);
      std::memcpy(depth.data(), frame->data, n * sizeof(float));
    }
    else if (type == libfreenect2::Frame::Color && frame && frame->data)
    {
      const size_t color_bytes = frame->width * frame->height * frame->bytes_per_pixel;
      color.resize(color_bytes);
      std::memcpy(color.data(), frame->data, color_bytes);
    }
    return false;
  }
};

struct EmittedDepthPacket
{
  uint32_t sequence;
  uint32_t timestamp;
  std::vector<uint8_t> data;
};

struct OracleDepthStreamSink : public libfreenect2::BaseDepthPacketProcessor
{
  bool ready_flag;
  std::vector<EmittedDepthPacket> emitted;

  OracleDepthStreamSink() : ready_flag(true) {}
  virtual bool ready() { return ready_flag; }
  virtual void process(const libfreenect2::DepthPacket &packet)
  {
    EmittedDepthPacket out;
    out.sequence = packet.sequence;
    out.timestamp = packet.timestamp;
    out.data.assign(packet.buffer, packet.buffer + packet.buffer_length);
    emitted.push_back(out);
  }
};

struct EmittedRgbPacket
{
  uint32_t sequence;
  uint32_t timestamp;
  float exposure;
  float gain;
  float gamma;
  std::vector<uint8_t> jpeg;
};

struct OracleRgbStreamSink : public libfreenect2::BaseRgbPacketProcessor
{
  bool ready_flag;
  std::vector<EmittedRgbPacket> emitted;

  OracleRgbStreamSink() : ready_flag(true) {}
  virtual bool ready() { return ready_flag; }
  virtual void process(const libfreenect2::RgbPacket &packet)
  {
    EmittedRgbPacket out;
    out.sequence = packet.sequence;
    out.timestamp = packet.timestamp;
    out.exposure = packet.exposure;
    out.gain = packet.gain;
    out.gamma = packet.gamma;
    out.jpeg.assign(packet.jpeg_buffer, packet.jpeg_buffer + packet.jpeg_buffer_length);
    emitted.push_back(out);
  }
};
#endif
} // namespace

int main()
{
  using namespace libfreenect2;
  using namespace libfreenect2::protocol;

#ifdef ORACLE_LIB_MODE
  setGlobalLogger(NULL);
  std::unique_ptr<Registration> active_reg;
  uint32_t op = 0;
  while (read_exact(&op, sizeof(op)))
  {
    switch (op)
    {
      case OP_IR_CAMERA_TABLES:
      {
        Freenect2Device::IrCameraParams ir;
        if (!read_exact(&ir.fx, 4) || !read_exact(&ir.fy, 4) ||
            !read_exact(&ir.cx, 4) || !read_exact(&ir.cy, 4) ||
            !read_exact(&ir.k1, 4) || !read_exact(&ir.k2, 4) ||
            !read_exact(&ir.k3, 4) || !read_exact(&ir.p1, 4) ||
            !read_exact(&ir.p2, 4))
          return 1;

        Freenect2Replay replay;
        DumpPacketPipeline *dump = new DumpPacketPipeline();
        std::vector<std::string> empty_files;
        Freenect2Device *dev = replay.openDevice(empty_files, dump);
        if (!dev)
          return 2;
        dev->setIrCameraParams(ir);

        size_t xlen = 0, zlen = 0, llen = 0;
        const float *xt = dump->getDepthXTable(&xlen);
        const float *zt = dump->getDepthZTable(&zlen);
        const short *lut = dump->getDepthLookupTable(&llen);
        if (!xt || !zt || !lut || xlen != 512 * 424 || zlen != 512 * 424 || llen != 2048)
          return 2;

        write_exact(xt, xlen * sizeof(float));
        write_exact(zt, zlen * sizeof(float));
        write_exact(lut, llen * sizeof(int16_t));
        dev->close();
        break;
      }
      case OP_REG_INIT:
      {
        Freenect2Device::IrCameraParams ir;
        Freenect2Device::ColorCameraParams color;
        if (!read_exact(&ir.fx, 4) || !read_exact(&ir.fy, 4) ||
            !read_exact(&ir.cx, 4) || !read_exact(&ir.cy, 4) ||
            !read_exact(&ir.k1, 4) || !read_exact(&ir.k2, 4) ||
            !read_exact(&ir.k3, 4) || !read_exact(&ir.p1, 4) ||
            !read_exact(&ir.p2, 4))
          return 1;
        if (!read_exact(&color.fx, 4) || !read_exact(&color.fy, 4) ||
            !read_exact(&color.cx, 4) || !read_exact(&color.cy, 4) ||
            !read_exact(&color.shift_d, 4) || !read_exact(&color.shift_m, 4) ||
            !read_exact(&color.mx_x3y0, 4) || !read_exact(&color.mx_x0y3, 4) ||
            !read_exact(&color.mx_x2y1, 4) || !read_exact(&color.mx_x1y2, 4) ||
            !read_exact(&color.mx_x2y0, 4) || !read_exact(&color.mx_x0y2, 4) ||
            !read_exact(&color.mx_x1y1, 4) || !read_exact(&color.mx_x1y0, 4) ||
            !read_exact(&color.mx_x0y1, 4) || !read_exact(&color.mx_x0y0, 4) ||
            !read_exact(&color.my_x3y0, 4) || !read_exact(&color.my_x0y3, 4) ||
            !read_exact(&color.my_x2y1, 4) || !read_exact(&color.my_x1y2, 4) ||
            !read_exact(&color.my_x2y0, 4) || !read_exact(&color.my_x0y2, 4) ||
            !read_exact(&color.my_x1y1, 4) || !read_exact(&color.my_x1y0, 4) ||
            !read_exact(&color.my_x0y1, 4) || !read_exact(&color.my_x0y0, 4))
          return 1;
        active_reg.reset(new Registration(ir, color));
        uint8_t ok = 1;
        write_exact(&ok, 1);
        break;
      }
      case OP_REG_APPLY_POINT:
      {
        if (!active_reg)
          return 2;
        uint32_t count = 0;
        if (!read_exact(&count, 4))
          return 1;
        for (uint32_t i = 0; i < count; ++i)
        {
          int32_t dx = 0, dy = 0;
          float dz = 0.0f;
          if (!read_exact(&dx, 4) || !read_exact(&dy, 4) || !read_exact(&dz, 4))
            return 1;
          float cx = 0.0f, cy = 0.0f;
          active_reg->apply(dx, dy, dz, cx, cy);
          write_f32(cx);
          write_f32(cy);
        }
        break;
      }
      case OP_REG_UNDISTORT:
      {
        if (!active_reg)
          return 2;
        const size_t n = 512 * 424;
        std::vector<float> depth(n), undist(n, 0.0f);
        if (!read_exact(depth.data(), n * sizeof(float)))
          return 1;
        Frame depth_frame(512, 424, 4, reinterpret_cast<unsigned char *>(depth.data()));
        Frame undist_frame(512, 424, 4, reinterpret_cast<unsigned char *>(undist.data()));
        active_reg->undistortDepth(&depth_frame, &undist_frame);
        write_exact(undist.data(), n * sizeof(float));
        break;
      }
      case OP_REG_APPLY_FRAME:
      {
        if (!active_reg)
          return 2;
        const size_t depth_n = 512 * 424;
        const size_t color_bytes = 1920 * 1080 * 4;
        const size_t bigdepth_n = 1920 * 1082;
        std::vector<uint8_t> rgb(color_bytes);
        std::vector<float> depth(depth_n);
        uint8_t enable_filter = 0, want_bigdepth = 0, want_cdm = 0;
        if (!read_exact(rgb.data(), color_bytes) ||
            !read_exact(depth.data(), depth_n * sizeof(float)) ||
            !read_exact(&enable_filter, 1) ||
            !read_exact(&want_bigdepth, 1) ||
            !read_exact(&want_cdm, 1))
          return 1;

        std::vector<float> undist(depth_n, 0.0f);
        std::vector<uint8_t> reg_bgrx(depth_n * 4, 0);
        std::vector<float> bigdepth(bigdepth_n, -777.0f);
        std::vector<int> cdm(depth_n, -999);

        Frame rgb_frame(1920, 1080, 4, rgb.data());
        Frame depth_frame(512, 424, 4, reinterpret_cast<unsigned char *>(depth.data()));
        Frame undist_frame(512, 424, 4, reinterpret_cast<unsigned char *>(undist.data()));
        Frame reg_frame(512, 424, 4, reg_bgrx.data());
        Frame bigdepth_frame(1920, 1082, 4, reinterpret_cast<unsigned char *>(bigdepth.data()));

        active_reg->apply(
            &rgb_frame,
            &depth_frame,
            &undist_frame,
            &reg_frame,
            enable_filter != 0,
            want_bigdepth ? &bigdepth_frame : NULL,
            want_cdm ? cdm.data() : NULL);

        write_exact(undist.data(), depth_n * sizeof(float));
        write_exact(reg_bgrx.data(), depth_n * 4);
        if (want_bigdepth)
          write_exact(bigdepth.data(), bigdepth_n * sizeof(float));
        if (want_cdm)
          write_exact(cdm.data(), depth_n * sizeof(int));
        break;
      }
      case OP_REG_POINT_XYZ:
      {
        if (!active_reg)
          return 2;
        const size_t n = 512 * 424;
        std::vector<float> undist(n);
        uint32_t count = 0;
        if (!read_exact(undist.data(), n * sizeof(float)) || !read_exact(&count, 4))
          return 1;
        Frame undist_frame(512, 424, 4, reinterpret_cast<unsigned char *>(undist.data()));
        for (uint32_t i = 0; i < count; ++i)
        {
          int32_t r = 0, c = 0;
          if (!read_exact(&r, 4) || !read_exact(&c, 4))
            return 1;
          float x = 0.0f, y = 0.0f, z = 0.0f;
          active_reg->getPointXYZ(&undist_frame, r, c, x, y, z);
          write_f32(x);
          write_f32(y);
          write_f32(z);
        }
        break;
      }
      case OP_REG_POINT_XYZRGB:
      {
        if (!active_reg)
          return 2;
        const size_t n = 512 * 424;
        std::vector<float> undist(n);
        std::vector<uint8_t> reg_bgrx(n * 4);
        uint32_t count = 0;
        if (!read_exact(undist.data(), n * sizeof(float)) ||
            !read_exact(reg_bgrx.data(), n * 4) ||
            !read_exact(&count, 4))
          return 1;
        Frame undist_frame(512, 424, 4, reinterpret_cast<unsigned char *>(undist.data()));
        Frame reg_frame(512, 424, 4, reg_bgrx.data());
        for (uint32_t i = 0; i < count; ++i)
        {
          int32_t r = 0, c = 0;
          if (!read_exact(&r, 4) || !read_exact(&c, 4))
            return 1;
          float x = 0.0f, y = 0.0f, z = 0.0f, rgb_f = 0.0f;
          active_reg->getPointXYZRGB(&undist_frame, &reg_frame, r, c, x, y, z, rgb_f);
          write_f32(x);
          write_f32(y);
          write_f32(z);
          write_exact(&rgb_f, 4);
        }
        break;
      }
      default:
        return 3;
    }
    std::fflush(stdout);
  }
  return 0;
#else
  uint32_t op = 0;
  while (read_exact(&op, sizeof(op)))
  {
    switch (op)
    {
      case OP_STRUCT_SIZES:
      {
        write_u32(static_cast<uint32_t>(sizeof(CommandData<0>)));
        write_u32(static_cast<uint32_t>(sizeof(CommandData<1>)));
        write_u32(static_cast<uint32_t>(sizeof(CommandData<4>)));
        write_u32(static_cast<uint32_t>(CommandTransaction::ResponseCompleteLength));
        write_u32(CommandTransaction::ResponseCompleteMagic);
        write_u32(static_cast<uint32_t>(sizeof(DepthCameraParamsResponse)));
        write_u32(static_cast<uint32_t>(sizeof(RgbCameraParamsResponse)));
        write_u32(static_cast<uint32_t>(sizeof(P0TablesResponse)));
        write_u32(static_cast<uint32_t>(sizeof(ColorSettingResponse)));
        break;
      }
      case OP_ENCODE_COMMAND:
      {
        uint32_t kind = 0, seq = 0, arg0 = 0, arg1 = 0;
        uint8_t is_float = 0;
        LedSettings led;
        if (!read_exact(&kind, 4) || !read_exact(&seq, 4) ||
            !read_exact(&arg0, 4) || !read_exact(&arg1, 4) ||
            !read_exact(&led.LedId, 2) || !read_exact(&led.Mode, 2) ||
            !read_exact(&led.StartLevel, 2) || !read_exact(&led.StopLevel, 2) ||
            !read_exact(&led.IntervalInMs, 4) || !read_exact(&led.Reserved, 4) ||
            !read_exact(&is_float, 1))
          return 1;

        switch (kind)
        {
          case 0: emit_command(ReadFirmwareVersionsCommand(seq)); break;
          case 1: emit_command(ReadHardwareInfoCommand(seq)); break;
          case 2: emit_command(InitStreamsCommand(seq)); break;
          case 3: emit_command(ReadSerialNumberCommand(seq)); break;
          case 4: emit_command(ReadP0TablesCommand(seq)); break;
          case 5: emit_command(ReadDepthCameraParametersCommand(seq)); break;
          case 6: emit_command(ReadRgbCameraParametersCommand(seq)); break;
          case 7: emit_command(ReadStatus0x090000Command(seq)); break;
          case 8: emit_command(ReadStatus0x100007Command(seq)); break;
          case 9: emit_command(ReadStatus0x02006FCommand(seq)); break;
          case 10: emit_command(ReadStatus0x020070Command(seq)); break;
          case 11: emit_command(ReadData0x26Command(seq)); break;
          case 12: emit_command(SetStreamDisabledCommand(seq)); break;
          case 13: emit_command(SetStreamEnabledCommand(seq)); break;
          case 14: emit_command(Unknown0x46Command(seq)); break;
          case 15: emit_command(Unknown0x47Command(seq)); break;
          case 16: emit_command(StopCommand(seq)); break;
          case 17: emit_command(ShutdownCommand(seq)); break;
          case 18: emit_command(SetModeDisabledCommand(seq)); break;
          case 19: emit_command(SetModeEnabledCommand(seq)); break;
          case 20: emit_command(SetModeEnabledWith0x00640064Command(seq)); break;
          case 21: emit_command(SetModeEnabledWith0x00500050Command(seq)); break;
          case 22:
          {
            ColorSettingCommandType ctype = static_cast<ColorSettingCommandType>(arg0);
            if (is_float)
            {
              float fv = 0.0f;
              std::memcpy(&fv, &arg1, sizeof(fv));
              emit_command(ColorSettingCommand(ctype, fv));
            }
            else
            {
              emit_command(ColorSettingCommand(ctype, arg1));
            }
            break;
          }
          case 23: emit_command(LedSettingCommand(led)); break;
          default: return 3;
        }
        break;
      }
      case OP_SERIAL_NUMBER:
      {
        uint32_t len = 0;
        if (!read_exact(&len, 4))
          return 1;
        std::vector<unsigned char> data(len);
        if (len > 0 && !read_exact(data.data(), len))
          return 1;
        std::string s = SerialNumberResponse(data).toString();
        write_u32(static_cast<uint32_t>(s.size()));
        if (!s.empty())
          write_exact(s.data(), s.size());
        break;
      }
      case OP_FIRMWARE_VERSION:
      {
        uint32_t len = 0;
        if (!read_exact(&len, 4))
          return 1;
        std::vector<unsigned char> data(len);
        if (len > 0 && !read_exact(data.data(), len))
          return 1;
        std::string s = FirmwareVersionResponse(data).toString();
        write_u32(static_cast<uint32_t>(s.size()));
        if (!s.empty())
          write_exact(s.data(), s.size());
        break;
      }
      case OP_STATUS_0X090000:
      {
        std::vector<unsigned char> data(4);
        if (!read_exact(data.data(), 4))
          return 1;
        write_u32(Status0x090000Response(data).toNumber());
        break;
      }
      case OP_COLOR_SETTING_RESP:
      {
        std::vector<unsigned char> data(sizeof(ColorSettingResponse));
        if (!read_exact(data.data(), data.size()))
          return 1;
        const ColorSettingResponse *resp =
            reinterpret_cast<const ColorSettingResponse *>(data.data());
        float fv = 0.0f;
        uint32_t raw_data = resp->Data;
        std::memcpy(&fv, &raw_data, sizeof(fv));
        write_u32(resp->NumStatus);
        write_u32(resp->CommandListStatus);
        write_u32(resp->Status);
        write_u32(resp->Data);
        write_f32(fv);
        break;
      }
      case OP_DEPTH_CAMERA_PARAMS:
      {
        uint32_t len = 0;
        if (!read_exact(&len, 4))
          return 1;
        if (len < sizeof(DepthCameraParamsResponse))
          return 1;
        std::vector<unsigned char> data(len);
        if (!read_exact(data.data(), len))
          return 1;
        DepthCameraParamsResponse resp(data);
        Freenect2Device::IrCameraParams ir = resp.toIrCameraParams();

        write_f32(resp.fx);
        write_f32(resp.fy);
        write_f32(resp.unknown0);
        write_f32(resp.cx);
        write_f32(resp.cy);
        write_f32(resp.k1);
        write_f32(resp.k2);
        write_f32(resp.p1);
        write_f32(resp.p2);
        write_f32(resp.k3);
        for (int i = 0; i < 13; ++i)
          write_f32(resp.unknown1[i]);

        write_f32(ir.fx);
        write_f32(ir.fy);
        write_f32(ir.cx);
        write_f32(ir.cy);
        write_f32(ir.k1);
        write_f32(ir.k2);
        write_f32(ir.k3);
        write_f32(ir.p1);
        write_f32(ir.p2);
        break;
      }
      case OP_RGB_CAMERA_PARAMS:
      {
        uint32_t len = 0;
        if (!read_exact(&len, 4))
          return 1;
        if (len < sizeof(RgbCameraParamsResponse))
          return 1;
        std::vector<unsigned char> data(len);
        if (!read_exact(data.data(), len))
          return 1;
        RgbCameraParamsResponse resp(data);
        Freenect2Device::ColorCameraParams cc = resp.toColorCameraParams();

        write_exact(&resp.table_id, 1);
        write_f32(cc.fx);
        write_f32(cc.fy);
        write_f32(cc.cx);
        write_f32(cc.cy);
        write_f32(cc.shift_d);
        write_f32(cc.shift_m);
        write_f32(cc.mx_x3y0);
        write_f32(cc.mx_x0y3);
        write_f32(cc.mx_x2y1);
        write_f32(cc.mx_x1y2);
        write_f32(cc.mx_x2y0);
        write_f32(cc.mx_x0y2);
        write_f32(cc.mx_x1y1);
        write_f32(cc.mx_x1y0);
        write_f32(cc.mx_x0y1);
        write_f32(cc.mx_x0y0);
        write_f32(cc.my_x3y0);
        write_f32(cc.my_x0y3);
        write_f32(cc.my_x2y1);
        write_f32(cc.my_x1y2);
        write_f32(cc.my_x2y0);
        write_f32(cc.my_x0y2);
        write_f32(cc.my_x1y1);
        write_f32(cc.my_x1y0);
        write_f32(cc.my_x0y1);
        write_f32(cc.my_x0y0);

        for (size_t i = 0; i < 28 * 23 * 4; ++i)
          write_f32(resp.table1[i]);
        for (size_t i = 0; i < 28 * 23; ++i)
          write_f32(resp.table2[i]);
        break;
      }
      case OP_P0_TABLES:
      {
        uint32_t len = 0;
        if (!read_exact(&len, 4))
          return 1;
        if (len < sizeof(P0TablesResponse))
          return 1;
        std::vector<unsigned char> data(len);
        if (!read_exact(data.data(), len))
          return 1;

        CpuDepthPacketProcessor proc;
        proc.loadP0TablesFromCommandResponse(data.data(), data.size());

        P0TablesResponse *p0 = reinterpret_cast<P0TablesResponse *>(data.data());
        write_u32(p0->headersize);
        write_u32(p0->unknown1);
        write_u32(p0->unknown2);
        write_u32(p0->tablesize);
        write_u32(p0->unknown3);
        write_u32(p0->unknown4);
        write_u32(p0->unknown5);
        write_u32(p0->unknown6);
        write_u16(p0->unknown7);
        write_u16(p0->unknown8);
        write_u16(p0->unknown9);
        write_u16(p0->unknownA);
        write_u16(p0->unknownB);
        write_u16(p0->unknownC);

        const size_t n = 512 * 424;
        std::vector<uint16_t> raw0(n), raw1(n), raw2(n);
        for (size_t i = 0; i < n; ++i)
        {
          raw0[i] = p0->p0table0[i];
          raw1[i] = p0->p0table1[i];
          raw2[i] = p0->p0table2[i];
        }
        write_exact(raw0.data(), n * sizeof(uint16_t));
        write_exact(raw1.data(), n * sizeof(uint16_t));
        write_exact(raw2.data(), n * sizeof(uint16_t));

        Mat<uint16_t> out0, out1, out2;
        flipHorizontal(Mat<uint16_t>(424, 512, reinterpret_cast<unsigned char *>(raw0.data())), out0);
        flipHorizontal(Mat<uint16_t>(424, 512, reinterpret_cast<unsigned char *>(raw1.data())), out1);
        flipHorizontal(Mat<uint16_t>(424, 512, reinterpret_cast<unsigned char *>(raw2.data())), out2);
        write_exact(out0.buffer(), n * sizeof(uint16_t));
        write_exact(out1.buffer(), n * sizeof(uint16_t));
        write_exact(out2.buffer(), n * sizeof(uint16_t));
        break;
      }
      case OP_TRIG_TABLES:
      {
        uint32_t len = 0;
        if (!read_exact(&len, 4))
          return 1;
        if (len < sizeof(P0TablesResponse))
          return 1;
        std::vector<unsigned char> data(len);
        if (!read_exact(data.data(), len))
          return 1;
        float phases[3] = {0.0f, 0.0f, 0.0f};
        if (!read_exact(phases, sizeof(phases)))
          return 1;

        P0TablesResponse *p0 = reinterpret_cast<P0TablesResponse *>(data.data());
        std::unique_ptr<CpuDepthPacketProcessorImpl> impl(new CpuDepthPacketProcessorImpl());
        impl->params.phase_in_rad[0] = phases[0];
        impl->params.phase_in_rad[1] = phases[1];
        impl->params.phase_in_rad[2] = phases[2];

        flipHorizontal(Mat<uint16_t>(424, 512, p0->p0table0), impl->p0_table0);
        flipHorizontal(Mat<uint16_t>(424, 512, p0->p0table1), impl->p0_table1);
        flipHorizontal(Mat<uint16_t>(424, 512, p0->p0table2), impl->p0_table2);

        impl->fillTrigTable(impl->p0_table0, impl->trig_table0);
        impl->fillTrigTable(impl->p0_table1, impl->trig_table1);
        impl->fillTrigTable(impl->p0_table2, impl->trig_table2);

        const size_t n = 512 * 424;
        write_exact(impl->trig_table0, n * 6 * sizeof(float));
        write_exact(impl->trig_table1, n * 6 * sizeof(float));
        write_exact(impl->trig_table2, n * 6 * sizeof(float));
        break;
      }
      case OP_DECODE_PIXEL:
      {
        uint32_t pkt_len = 0;
        if (!read_exact(&pkt_len, 4))
          return 1;
        std::vector<unsigned char> packet(pkt_len);
        if (pkt_len > 0 && !read_exact(packet.data(), pkt_len))
          return 1;
        std::vector<int16_t> lut(2048);
        if (!read_exact(lut.data(), 2048 * sizeof(int16_t)))
          return 1;
        uint32_t count = 0;
        if (!read_exact(&count, 4))
          return 1;

        std::unique_ptr<CpuDepthPacketProcessorImpl> impl(new CpuDepthPacketProcessorImpl());
        std::copy(lut.begin(), lut.end(), impl->lut11to16);
        for (uint32_t i = 0; i < count; ++i)
        {
          uint32_t sub = 0, x = 0, y = 0;
          if (!read_exact(&sub, 4) || !read_exact(&x, 4) || !read_exact(&y, 4))
            return 1;
          int32_t val = impl->decodePixelMeasurement(
              packet.data(), static_cast<int>(sub), static_cast<int>(x), static_cast<int>(y));
          write_exact(&val, sizeof(val));
        }
        break;
      }
      case OP_TOF_PROCESS:
      {
        uint32_t p0_len = 0, pkt_len = 0;
        if (!read_exact(&p0_len, 4) || p0_len < sizeof(P0TablesResponse))
          return 1;
        std::vector<unsigned char> p0_buf(p0_len);
        if (!read_exact(p0_buf.data(), p0_len))
          return 1;

        const size_t n = 512 * 424;
        std::vector<float> xtable(n), ztable(n);
        std::vector<int16_t> lut(2048);
        if (!read_exact(xtable.data(), n * sizeof(float)) ||
            !read_exact(ztable.data(), n * sizeof(float)) ||
            !read_exact(lut.data(), 2048 * sizeof(int16_t)))
          return 1;

        Freenect2Device::Config cfg;
        uint8_t bilat = 0, edge = 0, ub_safe_edge_mode = 0;
        if (!read_exact(&cfg.MinDepth, 4) || !read_exact(&cfg.MaxDepth, 4) ||
            !read_exact(&bilat, 1) || !read_exact(&edge, 1) ||
            !read_exact(&ub_safe_edge_mode, 1))
          return 1;
        cfg.EnableBilateralFilter = bilat != 0;
        cfg.EnableEdgeAwareFilter = edge != 0;

        if (!read_exact(&pkt_len, 4))
          return 1;
        std::vector<unsigned char> pkt_buf(pkt_len);
        if (pkt_len > 0 && !read_exact(pkt_buf.data(), pkt_len))
          return 1;

        if (ub_safe_edge_mode == 0)
        {
          CpuDepthPacketProcessor proc;
          OracleFrameListener listener;
          proc.setFrameListener(&listener);
          proc.setConfiguration(cfg);
          proc.loadP0TablesFromCommandResponse(p0_buf.data(), p0_buf.size());
          proc.loadXZTables(xtable.data(), ztable.data());
          proc.loadLookupTable(lut.data());

          DepthPacket pkt;
          pkt.sequence = 1;
          pkt.timestamp = 1;
          pkt.buffer = pkt_buf.data();
          pkt.buffer_length = pkt_buf.size();
          pkt.memory = NULL;
          proc.process(pkt);

          if (listener.ir.size() != n || listener.depth.size() != n)
            return 2;
          write_exact(listener.ir.data(), n * sizeof(float));
          write_exact(listener.depth.data(), n * sizeof(float));
        }
        else
        {
          /* UB-free Stage1 -> Stage2 -> Filter2 check for (bilateral=false, edge=true)
           * with m_max_edge_test explicitly initialized to 1. */
          std::unique_ptr<CpuDepthPacketProcessorImpl> impl(new CpuDepthPacketProcessorImpl());
          impl->params.min_depth = cfg.MinDepth * 1000.0f;
          impl->params.max_depth = cfg.MaxDepth * 1000.0f;
          impl->enable_bilateral_filter = cfg.EnableBilateralFilter;
          impl->enable_edge_filter = cfg.EnableEdgeAwareFilter;

          P0TablesResponse *p0 = reinterpret_cast<P0TablesResponse *>(p0_buf.data());
          flipHorizontal(Mat<uint16_t>(424, 512, p0->p0table0), impl->p0_table0);
          flipHorizontal(Mat<uint16_t>(424, 512, p0->p0table1), impl->p0_table1);
          flipHorizontal(Mat<uint16_t>(424, 512, p0->p0table2), impl->p0_table2);
          impl->fillTrigTable(impl->p0_table0, impl->trig_table0);
          impl->fillTrigTable(impl->p0_table1, impl->trig_table1);
          impl->fillTrigTable(impl->p0_table2, impl->trig_table2);

          impl->x_table.create(424, 512);
          std::copy(xtable.begin(), xtable.end(), impl->x_table.ptr(0, 0));
          impl->z_table.create(424, 512);
          std::copy(ztable.begin(), ztable.end(), impl->z_table.ptr(0, 0));
          std::copy(lut.begin(), lut.end(), impl->lut11to16);

          Mat<Vec<float, 9> > m(424, 512), m_filtered(424, 512);
          Mat<unsigned char> m_max_edge_test(424, 512);
          float *m_ptr = m.ptr(0, 0)->val;
          for (int y = 0; y < 424; ++y)
            for (int x = 0; x < 512; ++x, m_ptr += 9)
              impl->processPixelStage1(x, y, pkt_buf.data(), m_ptr + 0, m_ptr + 3, m_ptr + 6);

          if (impl->enable_bilateral_filter)
          {
            float *m_filtered_ptr = m_filtered.ptr(0, 0)->val;
            unsigned char *edge_ptr = m_max_edge_test.ptr(0, 0);
            for (int y = 0; y < 424; ++y)
              for (int x = 0; x < 512; ++x, m_filtered_ptr += 9, ++edge_ptr)
              {
                bool ok = true;
                impl->filterPixelStage1(x, y, m, m_filtered_ptr, ok);
                *edge_ptr = ok ? 1 : 0;
              }
            m_ptr = m_filtered.ptr(0, 0)->val;
          }
          else
          {
            std::memset(m_max_edge_test.ptr(0, 0), 1, n);
            m_ptr = m.ptr(0, 0)->val;
          }

          std::vector<float> out_ir_buf(n, 0.0f), out_depth_buf(n, 0.0f);
          Mat<float> out_ir(424, 512, out_ir_buf.data()), out_depth(424, 512, out_depth_buf.data());
          if (impl->enable_edge_filter)
          {
            Mat<Vec<float, 3> > depth_ir_sum(424, 512);
            Vec<float, 3> *dis_ptr = depth_ir_sum.ptr(0, 0);
            unsigned char *edge_ptr = m_max_edge_test.ptr(0, 0);
            for (int y = 0; y < 424; ++y)
              for (int x = 0; x < 512; ++x, m_ptr += 9, ++edge_ptr, ++dis_ptr)
              {
                float raw_depth = 0.0f, ir_sum = 0.0f;
                impl->processPixelStage2(x, y, m_ptr + 0, m_ptr + 3, m_ptr + 6,
                                        out_ir.ptr(423 - y, x), &raw_depth, &ir_sum);
                dis_ptr->val[0] = raw_depth;
                dis_ptr->val[1] = *edge_ptr == 1 ? raw_depth : 0;
                dis_ptr->val[2] = ir_sum;
              }
            edge_ptr = m_max_edge_test.ptr(0, 0);
            for (int y = 0; y < 424; ++y)
              for (int x = 0; x < 512; ++x, ++edge_ptr)
                impl->filterPixelStage2(x, y, depth_ir_sum, *edge_ptr == 1, out_depth.ptr(423 - y, x));
          }
          else
          {
            for (int y = 0; y < 424; ++y)
              for (int x = 0; x < 512; ++x, m_ptr += 9)
                impl->processPixelStage2(x, y, m_ptr + 0, m_ptr + 3, m_ptr + 6,
                                        out_ir.ptr(423 - y, x), out_depth.ptr(423 - y, x), 0);
          }

          write_exact(out_ir_buf.data(), n * sizeof(float));
          write_exact(out_depth_buf.data(), n * sizeof(float));
        }
        break;
      }
      case OP_JPEG_COMPRESS_AND_PROCESS:
      {
        uint32_t width = 0, height = 0;
        int32_t subsamp = 0, quality = 0;
        if (!read_exact(&width, 4) || !read_exact(&height, 4) ||
            !read_exact(&subsamp, 4) || !read_exact(&quality, 4))
          return 1;
        const size_t src_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
        std::vector<uint8_t> src(src_bytes);
        if (!read_exact(src.data(), src_bytes))
          return 1;

        tjhandle comp = tjInitCompress();
        if (!comp)
          return 2;
        unsigned char *jpeg_buf = NULL;
        unsigned long jpeg_size = 0;
        int cr = tjCompress2(
            comp,
            src.data(),
            static_cast<int>(width),
            static_cast<int>(width) * 4,
            static_cast<int>(height),
            TJPF_BGRX,
            &jpeg_buf,
            &jpeg_size,
            subsamp,
            quality,
            0);
        tjDestroy(comp);
        if (cr != 0 || !jpeg_buf)
        {
          if (jpeg_buf)
            tjFree(jpeg_buf);
          return 2;
        }

        write_u32(static_cast<uint32_t>(jpeg_size));
        write_exact(jpeg_buf, jpeg_size);

        if (width == 1920 && height == 1080)
        {
          TurboJpegRgbPacketProcessor proc;
          OracleFrameListener listener;
          proc.setFrameListener(&listener);
          RgbPacket pkt;
          pkt.sequence = 1;
          pkt.timestamp = 1;
          pkt.jpeg_buffer = jpeg_buf;
          pkt.jpeg_buffer_length = jpeg_size;
          pkt.exposure = 1.0f;
          pkt.gain = 1.0f;
          pkt.gamma = 1.0f;
          pkt.memory = NULL;
          proc.process(pkt);
          if (listener.color.size() != 1920 * 1080 * 4)
          {
            tjFree(jpeg_buf);
            return 2;
          }
          write_exact(listener.color.data(), listener.color.size());
        }
        tjFree(jpeg_buf);
        break;
      }
      case OP_DEPTH_STREAM_PARSE:
      {
        uint32_t num_chunks = 0;
        if (!read_exact(&num_chunks, 4))
          return 1;
        OracleDepthStreamSink sink;
        DepthPacketStreamParser parser;
        parser.setPacketProcessor(&sink);
        for (uint32_t i = 0; i < num_chunks; ++i)
        {
          uint8_t rdy = 0;
          uint32_t len = 0;
          if (!read_exact(&rdy, 1) || !read_exact(&len, 4))
            return 1;
          std::vector<unsigned char> buf(len);
          if (len > 0 && !read_exact(buf.data(), len))
            return 1;
          sink.ready_flag = (rdy != 0);
          parser.onDataReceived(buf.data(), buf.size());
        }
        parser.setPacketProcessor(NULL);
        write_u32(static_cast<uint32_t>(sink.emitted.size()));
        for (size_t i = 0; i < sink.emitted.size(); ++i)
        {
          const EmittedDepthPacket &pkt = sink.emitted[i];
          write_u32(pkt.sequence);
          write_u32(pkt.timestamp);
          write_u32(static_cast<uint32_t>(pkt.data.size()));
          if (!pkt.data.empty())
            write_exact(pkt.data.data(), pkt.data.size());
        }
        break;
      }
      case OP_RGB_STREAM_PARSE:
      {
        uint32_t num_chunks = 0;
        if (!read_exact(&num_chunks, 4))
          return 1;
        OracleRgbStreamSink sink;
        RgbPacketStreamParser parser;
        parser.setPacketProcessor(&sink);
        for (uint32_t i = 0; i < num_chunks; ++i)
        {
          uint8_t rdy = 0;
          uint32_t len = 0;
          if (!read_exact(&rdy, 1) || !read_exact(&len, 4))
            return 1;
          std::vector<unsigned char> buf(len);
          if (len > 0 && !read_exact(buf.data(), len))
            return 1;
          sink.ready_flag = (rdy != 0);
          parser.onDataReceived(buf.data(), buf.size());
        }
        parser.setPacketProcessor(NULL);
        write_u32(static_cast<uint32_t>(sink.emitted.size()));
        for (size_t i = 0; i < sink.emitted.size(); ++i)
        {
          const EmittedRgbPacket &pkt = sink.emitted[i];
          write_u32(pkt.sequence);
          write_u32(pkt.timestamp);
          write_f32(pkt.exposure);
          write_f32(pkt.gain);
          write_f32(pkt.gamma);
          write_u32(static_cast<uint32_t>(pkt.jpeg.size()));
          if (!pkt.jpeg.empty())
            write_exact(pkt.jpeg.data(), pkt.jpeg.size());
        }
        break;
      }
      default:
        return 3;
    }
    std::fflush(stdout);
  }
  return 0;
#endif
}
