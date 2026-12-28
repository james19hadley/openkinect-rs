use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;

use freenect2::calibration::{
    DEPTH_CAMERA_PARAMS_RESPONSE_SIZE, DepthCameraParamsResponse, P0_TABLES_HEADER_SIZE,
    P0_TABLES_RESPONSE_SIZE, P0Tables, P0TablesHeader, RGB_CAMERA_PARAMS_RESPONSE_SIZE,
    RgbCameraParamsResponse, parse_color_camera_params, parse_ir_camera_params,
    parse_p0_tables_into,
};
use freenect2::depth_packet_stream_parser::{
    DEPTH_SUBPACKET_FULL_SIZE, DepthPacketStreamParser, DepthSubPacketFooter,
};
use freenect2::error::{Freenect2Error, MissingCalibration, ProtocolError};
use freenect2::protocol::{
    COLOR_SETTING_RESPONSE_SIZE, COMMAND_HEADER_SIZE, COMMAND_MAGIC, COMMAND_MAX_SIZE,
    ColorSettingResponse, FIRMWARE_VERSION_MIN_RESPONSE_SIZE, FirmwareCommand,
    FirmwareVersionResponse, RESPONSE_COMPLETE_LENGTH, RESPONSE_COMPLETE_MAGIC, RawCommand,
    ResponseComplete, STATUS_RESPONSE_SIZE, SerialNumberResponse, is_response_complete,
    parse_serial_number, parse_status_0x090000,
};
use freenect2::registration::{BIGDEPTH_PIXELS, REGISTERED_FRAME_BYTES, Registration};
use freenect2::rgb::{RgbPacketProcessor, decode_rgb_jpeg_into};
use freenect2::rgb_packet_stream_parser::{
    RGB_PACKET_FOOTER_SIZE, RGB_PACKET_MAGIC_9999, RGB_PACKET_MAGIC_BBBB,
    RGB_RAW_PACKET_HEADER_SIZE, RGB_STREAM_BUFFER_CAPACITY, RawRgbPacketHeader, RgbPacketFooter,
    RgbPacketStreamParser,
};
use freenect2::tof_cpu::{
    CpuDepthPacketProcessor, DEPTH_LUT_SIZE, DEPTH_MIN_PACKET_BYTES, DEPTH_PACKET_BYTES,
    DEPTH_PACKET_SUBFRAMES, DEPTH_SUBFRAME_BYTES, DEPTH_SUBFRAME_ROW_BYTES, DepthProcessorConfig,
    IrCameraTables, decode_pixel_measurement,
};
use freenect2::types::{
    COLOR_FRAME_BYTES, COLOR_HEIGHT, COLOR_WIDTH, ColorCameraParams, ColorSettingCommandType,
    DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams, LedSettings, RGB_COEFF_TABLE1_LEN,
    RGB_COEFF_TABLE2_LEN,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const OP_STRUCT_SIZES: u32 = 1;
const OP_ENCODE_COMMAND: u32 = 2;
const OP_SERIAL_NUMBER: u32 = 3;
const OP_FIRMWARE_VERSION: u32 = 4;
const OP_STATUS_0X090000: u32 = 5;
const OP_COLOR_SETTING_RESP: u32 = 6;
const OP_DEPTH_CAMERA_PARAMS: u32 = 7;
const OP_RGB_CAMERA_PARAMS: u32 = 8;
const OP_P0_TABLES: u32 = 9;
const OP_IR_CAMERA_TABLES: u32 = 10;
const OP_TRIG_TABLES: u32 = 11;
const OP_DECODE_PIXEL: u32 = 12;
const OP_TOF_PROCESS: u32 = 13;
const OP_JPEG_COMPRESS_AND_PROCESS: u32 = 14;
const OP_REG_INIT: u32 = 15;
const OP_REG_APPLY_POINT: u32 = 16;
const OP_REG_UNDISTORT: u32 = 17;
const OP_REG_APPLY_FRAME: u32 = 18;
const OP_REG_POINT_XYZ: u32 = 19;
const OP_REG_POINT_XYZRGB: u32 = 20;
const OP_DEPTH_STREAM_PARSE: u32 = 21;
const OP_RGB_STREAM_PARSE: u32 = 22;

type OracleCommandOut = (u32, u32, u32, u32, Vec<u8>);
type OracleRgbParamsOut = (u8, ColorCameraParams, Vec<f32>, Vec<f32>);
type OracleP0TablesOut = (P0TablesHeader, [Vec<u16>; 3], [Vec<u16>; 3]);
type OracleIrTablesOut = (Vec<f32>, Vec<f32>, Vec<i16>);
type OracleJpegOut = (Vec<u8>, Option<Vec<u8>>);
type OracleRegFrameOut = (Vec<f32>, Vec<u8>, Option<Vec<f32>>, Option<Vec<i32>>);
type OraclePointXyzRgb = ([f32; 3], [u8; 4]);
type StreamChunkList = Vec<(bool, Vec<u8>)>;
type OracleDepthStreamOut = Vec<(u32, u32, Vec<u8>)>;
type OracleRgbStreamOut = Vec<(u32, u32, f32, f32, f32, Vec<u8>)>;

struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        let b = self.next_u64().to_le_bytes();
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    fn next_finite_f32(&mut self) -> f32 {
        loop {
            let bits = self.next_u32();
            let v = f32::from_bits(bits);
            if v.is_finite() {
                return v;
            }
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&bytes[..n]);
        }
    }
}

struct CppOracle {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

#[derive(Clone)]
enum OracleBinaryState {
    Ready(PathBuf),
    MissingPrereq(String),
    Error(String),
}

fn require_oracles() -> bool {
    std::env::var("OPENKINECT_REQUIRE_ORACLES").as_deref() == Ok("1")
}

fn compile_oracle(lib_mode: bool) -> OracleBinaryState {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let Some(root) = manifest_dir.parent().and_then(Path::parent) else {
        return OracleBinaryState::Error("failed to locate workspace root".to_owned());
    };
    let ref_dir = root.join("reference/libfreenect2");
    let build_dir = root.join("reference/build-libfreenect2");
    if !ref_dir
        .join("include/libfreenect2/libfreenect2.hpp")
        .exists()
    {
        return OracleBinaryState::MissingPrereq(format!(
            "reference/libfreenect2 is not present at {}",
            ref_dir.display()
        ));
    }
    if !build_dir.exists()
        || !build_dir.join("libfreenect2/config.h").exists()
        || !build_dir.join("libfreenect2/export.h").exists()
        || (lib_mode && !build_dir.join("lib").exists())
    {
        return OracleBinaryState::MissingPrereq(format!(
            "reference/build-libfreenect2 is not present or incomplete at {} \
             (expected generated libfreenect2/config.h, libfreenect2/export.h, and lib/)",
            build_dir.display()
        ));
    }

    let oracle_src = manifest_dir.join("tests/cpp_oracle.cpp");
    let bin_name = if lib_mode {
        "freenect2_cpp_lib_oracle"
    } else {
        "freenect2_cpp_oracle"
    };
    let bin_path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(bin_name);

    let mut cmd = Command::new("c++");
    cmd.arg("-O2")
        .arg("-ffp-contract=off")
        .arg("-Wno-address-of-packed-member")
        .arg("-I")
        .arg(ref_dir.join("include"))
        .arg("-I")
        .arg(ref_dir.join("include/internal"))
        .arg("-I")
        .arg(ref_dir.join("src"))
        .arg("-I")
        .arg(ref_dir.join("src/tinythread"))
        .arg("-I")
        .arg(&build_dir)
        .arg("-I/usr/include/libusb-1.0");

    if lib_mode {
        let lib_dir = build_dir.join("lib");
        cmd.arg("-DORACLE_LIB_MODE")
            .arg(&oracle_src)
            .arg("-L")
            .arg(&lib_dir)
            .arg("-lfreenect2")
            .arg(format!("-Wl,-rpath,{}", lib_dir.display()));
    } else {
        cmd.arg(&oracle_src).arg("-lturbojpeg");
    }

    let status = match cmd.arg("-o").arg(&bin_path).status() {
        Ok(s) => s,
        Err(e) => return OracleBinaryState::Error(format!("failed to invoke c++: {e}")),
    };

    if !status.success() {
        return OracleBinaryState::Error(format!(
            "failed to compile cpp_oracle.cpp (lib_mode={lib_mode}, status {status})"
        ));
    }
    OracleBinaryState::Ready(bin_path)
}

fn oracle_binary_state() -> &'static OracleBinaryState {
    static BIN_STATE: OnceLock<OracleBinaryState> = OnceLock::new();
    BIN_STATE.get_or_init(|| compile_oracle(false))
}

fn lib_oracle_binary_state() -> &'static OracleBinaryState {
    static LIB_BIN_STATE: OnceLock<OracleBinaryState> = OnceLock::new();
    LIB_BIN_STATE.get_or_init(|| compile_oracle(true))
}

impl CppOracle {
    fn try_spawn(test_name: &str) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        match oracle_binary_state() {
            OracleBinaryState::Ready(path) => Ok(Some(Self::spawn_bin(path)?)),
            OracleBinaryState::MissingPrereq(reason) => {
                if require_oracles() {
                    return Err(format!(
                        "C++ parity oracle required (OPENKINECT_REQUIRE_ORACLES=1) for {test_name}: {reason}. \
                         Clone OpenKinect/libfreenect2 (v0.2.1) into reference/libfreenect2 and build into \
                         reference/build-libfreenect2, or unset OPENKINECT_REQUIRE_ORACLES."
                    )
                    .into());
                }
                eprintln!("SKIP {test_name}: {reason}");
                Ok(None)
            }
            OracleBinaryState::Error(err) => Err(err.clone().into()),
        }
    }

    fn try_spawn_lib(test_name: &str) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        match lib_oracle_binary_state() {
            OracleBinaryState::Ready(path) => Ok(Some(Self::spawn_bin(path)?)),
            OracleBinaryState::MissingPrereq(reason) => {
                if require_oracles() {
                    return Err(format!(
                        "C++ libfreenect2 parity oracle required (OPENKINECT_REQUIRE_ORACLES=1) for {test_name}: {reason}. \
                         Clone OpenKinect/libfreenect2 (v0.2.1) into reference/libfreenect2 and build into \
                         reference/build-libfreenect2, or unset OPENKINECT_REQUIRE_ORACLES."
                    )
                    .into());
                }
                eprintln!("SKIP {test_name}: {reason}");
                Ok(None)
            }
            OracleBinaryState::Error(err) => Err(err.clone().into()),
        }
    }

    fn spawn_bin(bin_path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let mut child = Command::new(bin_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;

        let stdin = child
            .stdin
            .take()
            .ok_or("failed to capture cpp_oracle stdin")?;
        let stdout = child
            .stdout
            .take()
            .ok_or("failed to capture cpp_oracle stdout")?;

        Ok(Self {
            child,
            stdin: BufWriter::new(stdin),
            stdout: BufReader::new(stdout),
        })
    }

    fn read_u8(&mut self) -> Result<u8, Box<dyn std::error::Error>> {
        let mut b = [0_u8; 1];
        self.stdout.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, Box<dyn std::error::Error>> {
        let mut b = [0_u8; 2];
        self.stdout.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, Box<dyn std::error::Error>> {
        let mut b = [0_u8; 4];
        self.stdout.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, Box<dyn std::error::Error>> {
        let mut b = [0_u8; 4];
        self.stdout.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    fn read_u16_vec(&mut self, count: usize) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let mut raw = vec![0_u8; count * 2];
        self.stdout.read_exact(&mut raw)?;
        let (chunks, _) = raw.as_chunks::<2>();
        Ok(chunks.iter().map(|b| u16::from_le_bytes(*b)).collect())
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut raw = vec![0_u8; count * 4];
        self.stdout.read_exact(&mut raw)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    fn read_i16_vec(&mut self, count: usize) -> Result<Vec<i16>, Box<dyn std::error::Error>> {
        let mut raw = vec![0_u8; count * 2];
        self.stdout.read_exact(&mut raw)?;
        let (chunks, _) = raw.as_chunks::<2>();
        Ok(chunks.iter().map(|b| i16::from_le_bytes(*b)).collect())
    }

    fn read_i32_vec(&mut self, count: usize) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
        let mut raw = vec![0_u8; count * 4];
        self.stdout.read_exact(&mut raw)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().map(|b| i32::from_le_bytes(*b)).collect())
    }

    fn struct_sizes(&mut self) -> Result<[u32; 9], Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_STRUCT_SIZES.to_le_bytes())?;
        self.stdin.flush()?;
        let mut out = [0_u32; 9];
        for slot in &mut out {
            *slot = self.read_u32()?;
        }
        Ok(out)
    }

    fn encode_command(
        &mut self,
        kind: u32,
        seq: u32,
        arg0: u32,
        arg1: u32,
        led: LedSettings,
        is_float: bool,
    ) -> Result<OracleCommandOut, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_ENCODE_COMMAND.to_le_bytes())?;
        self.stdin.write_all(&kind.to_le_bytes())?;
        self.stdin.write_all(&seq.to_le_bytes())?;
        self.stdin.write_all(&arg0.to_le_bytes())?;
        self.stdin.write_all(&arg1.to_le_bytes())?;
        self.stdin.write_all(&led.led_id.to_le_bytes())?;
        self.stdin.write_all(&led.mode.to_le_bytes())?;
        self.stdin.write_all(&led.start_level.to_le_bytes())?;
        self.stdin.write_all(&led.stop_level.to_le_bytes())?;
        self.stdin.write_all(&led.interval_in_ms.to_le_bytes())?;
        self.stdin.write_all(&led.reserved.to_le_bytes())?;
        self.stdin.write_all(&[u8::from(is_float)])?;
        self.stdin.flush()?;

        let size = self.read_u32()?;
        let max_resp = self.read_u32()?;
        let min_resp = self.read_u32()?;
        let got_seq = self.read_u32()?;
        let mut bytes = vec![0_u8; size as usize];
        self.stdout.read_exact(&mut bytes)?;
        Ok((size, max_resp, min_resp, got_seq, bytes))
    }

    fn serial_number(&mut self, data: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_SERIAL_NUMBER.to_le_bytes())?;
        let len = u32::try_from(data.len())?;
        self.stdin.write_all(&len.to_le_bytes())?;
        self.stdin.write_all(data)?;
        self.stdin.flush()?;
        let out_len = self.read_u32()? as usize;
        let mut raw = vec![0_u8; out_len];
        if out_len > 0 {
            self.stdout.read_exact(&mut raw)?;
        }
        Ok(String::from_utf8(raw)?)
    }

    fn firmware_version(&mut self, data: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_FIRMWARE_VERSION.to_le_bytes())?;
        let len = u32::try_from(data.len())?;
        self.stdin.write_all(&len.to_le_bytes())?;
        self.stdin.write_all(data)?;
        self.stdin.flush()?;
        let out_len = self.read_u32()? as usize;
        let mut raw = vec![0_u8; out_len];
        if out_len > 0 {
            self.stdout.read_exact(&mut raw)?;
        }
        Ok(String::from_utf8(raw)?)
    }

    fn status_0x090000(&mut self, data: [u8; 4]) -> Result<u32, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_STATUS_0X090000.to_le_bytes())?;
        self.stdin.write_all(&data)?;
        self.stdin.flush()?;
        self.read_u32()
    }

    fn color_setting_resp(
        &mut self,
        data: &[u8; 16],
    ) -> Result<(ColorSettingResponse, f32), Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_COLOR_SETTING_RESP.to_le_bytes())?;
        self.stdin.write_all(data)?;
        self.stdin.flush()?;
        let resp = ColorSettingResponse {
            num_status: self.read_u32()?,
            command_list_status: self.read_u32()?,
            status: self.read_u32()?,
            data: self.read_u32()?,
        };
        let fv = self.read_f32()?;
        Ok((resp, fv))
    }

    fn depth_camera_params(
        &mut self,
        data: &[u8],
    ) -> Result<(DepthCameraParamsResponse, IrCameraParams), Box<dyn std::error::Error>> {
        self.stdin
            .write_all(&OP_DEPTH_CAMERA_PARAMS.to_le_bytes())?;
        let len = u32::try_from(data.len())?;
        self.stdin.write_all(&len.to_le_bytes())?;
        self.stdin.write_all(data)?;
        self.stdin.flush()?;

        let raw = self.read_f32_vec(23)?;
        let ir = self.read_f32_vec(9)?;
        let mut unknown1 = [0.0_f32; 13];
        unknown1.copy_from_slice(&raw[10..23]);

        let resp = DepthCameraParamsResponse {
            fx: raw[0],
            fy: raw[1],
            unknown0: raw[2],
            cx: raw[3],
            cy: raw[4],
            k1: raw[5],
            k2: raw[6],
            p1: raw[7],
            p2: raw[8],
            k3: raw[9],
            unknown1,
        };
        let ir_params = IrCameraParams {
            fx: ir[0],
            fy: ir[1],
            cx: ir[2],
            cy: ir[3],
            k1: ir[4],
            k2: ir[5],
            k3: ir[6],
            p1: ir[7],
            p2: ir[8],
        };
        Ok((resp, ir_params))
    }

    fn rgb_camera_params(
        &mut self,
        data: &[u8],
    ) -> Result<OracleRgbParamsOut, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_RGB_CAMERA_PARAMS.to_le_bytes())?;
        let len = u32::try_from(data.len())?;
        self.stdin.write_all(&len.to_le_bytes())?;
        self.stdin.write_all(data)?;
        self.stdin.flush()?;

        let table_id = self.read_u8()?;
        let cc = self.read_f32_vec(26)?;
        let table1 = self.read_f32_vec(RGB_COEFF_TABLE1_LEN)?;
        let table2 = self.read_f32_vec(RGB_COEFF_TABLE2_LEN)?;

        let params = ColorCameraParams {
            fx: cc[0],
            fy: cc[1],
            cx: cc[2],
            cy: cc[3],
            shift_d: cc[4],
            shift_m: cc[5],
            mx_x3y0: cc[6],
            mx_x0y3: cc[7],
            mx_x2y1: cc[8],
            mx_x1y2: cc[9],
            mx_x2y0: cc[10],
            mx_x0y2: cc[11],
            mx_x1y1: cc[12],
            mx_x1y0: cc[13],
            mx_x0y1: cc[14],
            mx_x0y0: cc[15],
            my_x3y0: cc[16],
            my_x0y3: cc[17],
            my_x2y1: cc[18],
            my_x1y2: cc[19],
            my_x2y0: cc[20],
            my_x0y2: cc[21],
            my_x1y1: cc[22],
            my_x1y0: cc[23],
            my_x0y1: cc[24],
            my_x0y0: cc[25],
        };
        Ok((table_id, params, table1, table2))
    }

    fn p0_tables(&mut self, data: &[u8]) -> Result<OracleP0TablesOut, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_P0_TABLES.to_le_bytes())?;
        let len = u32::try_from(data.len())?;
        self.stdin.write_all(&len.to_le_bytes())?;
        self.stdin.write_all(data)?;
        self.stdin.flush()?;

        let header = P0TablesHeader {
            header_size: self.read_u32()?,
            unknown1: self.read_u32()?,
            unknown2: self.read_u32()?,
            table_size: self.read_u32()?,
            unknown3: self.read_u32()?,
            unknown4: self.read_u32()?,
            unknown5: self.read_u32()?,
            unknown6: self.read_u32()?,
            unknown7: self.read_u16()?,
            unknown8: self.read_u16()?,
            unknown9: self.read_u16()?,
            unknown_a: self.read_u16()?,
            unknown_b: self.read_u16()?,
            unknown_c: self.read_u16()?,
            trailing_bytes: data.len() - P0_TABLES_RESPONSE_SIZE,
        };
        let raw = [
            self.read_u16_vec(DEPTH_PIXELS)?,
            self.read_u16_vec(DEPTH_PIXELS)?,
            self.read_u16_vec(DEPTH_PIXELS)?,
        ];
        let flipped = [
            self.read_u16_vec(DEPTH_PIXELS)?,
            self.read_u16_vec(DEPTH_PIXELS)?,
            self.read_u16_vec(DEPTH_PIXELS)?,
        ];
        Ok((header, raw, flipped))
    }

    fn ir_camera_tables(
        &mut self,
        ir: &IrCameraParams,
    ) -> Result<OracleIrTablesOut, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_IR_CAMERA_TABLES.to_le_bytes())?;
        for &val in &[
            ir.fx, ir.fy, ir.cx, ir.cy, ir.k1, ir.k2, ir.k3, ir.p1, ir.p2,
        ] {
            self.stdin.write_all(&val.to_bits().to_le_bytes())?;
        }
        self.stdin.flush()?;

        let xtable = self.read_f32_vec(DEPTH_PIXELS)?;
        let ztable = self.read_f32_vec(DEPTH_PIXELS)?;
        let lut = self.read_i16_vec(DEPTH_LUT_SIZE)?;
        Ok((xtable, ztable, lut))
    }

    fn trig_tables(
        &mut self,
        p0_buf: &[u8],
        phases: [f32; 3],
    ) -> Result<[Vec<f32>; 3], Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_TRIG_TABLES.to_le_bytes())?;
        let len = u32::try_from(p0_buf.len())?;
        self.stdin.write_all(&len.to_le_bytes())?;
        self.stdin.write_all(p0_buf)?;
        for &p in &phases {
            self.stdin.write_all(&p.to_bits().to_le_bytes())?;
        }
        self.stdin.flush()?;

        Ok([
            self.read_f32_vec(DEPTH_PIXELS * 6)?,
            self.read_f32_vec(DEPTH_PIXELS * 6)?,
            self.read_f32_vec(DEPTH_PIXELS * 6)?,
        ])
    }

    fn decode_pixels(
        &mut self,
        packet: &[u8],
        lut: &[i16; DEPTH_LUT_SIZE],
        queries: &[(u32, u32, u32)],
    ) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_DECODE_PIXEL.to_le_bytes())?;
        let pkt_len = u32::try_from(packet.len())?;
        self.stdin.write_all(&pkt_len.to_le_bytes())?;
        self.stdin.write_all(packet)?;
        for &v in lut {
            self.stdin.write_all(&v.to_le_bytes())?;
        }
        let count = u32::try_from(queries.len())?;
        self.stdin.write_all(&count.to_le_bytes())?;
        for &(sub, x, y) in queries {
            self.stdin.write_all(&sub.to_le_bytes())?;
            self.stdin.write_all(&x.to_le_bytes())?;
            self.stdin.write_all(&y.to_le_bytes())?;
        }
        self.stdin.flush()?;
        self.read_i32_vec(queries.len())
    }

    #[allow(clippy::too_many_arguments)]
    fn tof_process(
        &mut self,
        p0_buf: &[u8],
        xtable: &[f32],
        ztable: &[f32],
        lut: &[i16; DEPTH_LUT_SIZE],
        config: DepthProcessorConfig,
        packet: &[u8],
        ub_safe_edge_mode: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_TOF_PROCESS.to_le_bytes())?;
        let p0_len = u32::try_from(p0_buf.len())?;
        self.stdin.write_all(&p0_len.to_le_bytes())?;
        self.stdin.write_all(p0_buf)?;
        for &v in xtable {
            self.stdin.write_all(&v.to_bits().to_le_bytes())?;
        }
        for &v in ztable {
            self.stdin.write_all(&v.to_bits().to_le_bytes())?;
        }
        for &v in lut {
            self.stdin.write_all(&v.to_le_bytes())?;
        }
        self.stdin
            .write_all(&config.min_depth.to_bits().to_le_bytes())?;
        self.stdin
            .write_all(&config.max_depth.to_bits().to_le_bytes())?;
        self.stdin.write_all(&[
            u8::from(config.enable_bilateral_filter),
            u8::from(config.enable_edge_aware_filter),
            u8::from(ub_safe_edge_mode),
        ])?;
        let pkt_len = u32::try_from(packet.len())?;
        self.stdin.write_all(&pkt_len.to_le_bytes())?;
        self.stdin.write_all(packet)?;
        self.stdin.flush()?;

        let ir = self.read_f32_vec(DEPTH_PIXELS)?;
        let depth = self.read_f32_vec(DEPTH_PIXELS)?;
        Ok((ir, depth))
    }

    fn jpeg_compress_and_process(
        &mut self,
        width: u32,
        height: u32,
        subsamp: i32,
        quality: i32,
        src_bgrx: &[u8],
    ) -> Result<OracleJpegOut, Box<dyn std::error::Error>> {
        self.stdin
            .write_all(&OP_JPEG_COMPRESS_AND_PROCESS.to_le_bytes())?;
        self.stdin.write_all(&width.to_le_bytes())?;
        self.stdin.write_all(&height.to_le_bytes())?;
        self.stdin.write_all(&subsamp.to_le_bytes())?;
        self.stdin.write_all(&quality.to_le_bytes())?;
        self.stdin.write_all(src_bgrx)?;
        self.stdin.flush()?;

        let jpeg_len = self.read_u32()? as usize;
        let mut jpeg_bytes = vec![0_u8; jpeg_len];
        if jpeg_len > 0 {
            self.stdout.read_exact(&mut jpeg_bytes)?;
        }
        let decoded = if width == 1920 && height == 1080 {
            let mut bgrx = vec![0_u8; COLOR_FRAME_BYTES];
            self.stdout.read_exact(&mut bgrx)?;
            Some(bgrx)
        } else {
            None
        };
        Ok((jpeg_bytes, decoded))
    }

    fn reg_init(
        &mut self,
        ir: &IrCameraParams,
        color: &ColorCameraParams,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_REG_INIT.to_le_bytes())?;
        for &val in &[
            ir.fx, ir.fy, ir.cx, ir.cy, ir.k1, ir.k2, ir.k3, ir.p1, ir.p2,
        ] {
            self.stdin.write_all(&val.to_bits().to_le_bytes())?;
        }
        for &(_, val) in &color_params_fields(color) {
            self.stdin.write_all(&val.to_bits().to_le_bytes())?;
        }
        self.stdin.flush()?;
        let ack = self.read_u8()?;
        assert_eq!(ack, 1);
        Ok(())
    }

    fn reg_apply_point(
        &mut self,
        queries: &[(i32, i32, f32)],
    ) -> Result<Vec<(f32, f32)>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_REG_APPLY_POINT.to_le_bytes())?;
        let count = u32::try_from(queries.len())?;
        self.stdin.write_all(&count.to_le_bytes())?;
        for &(dx, dy, dz) in queries {
            self.stdin.write_all(&dx.to_le_bytes())?;
            self.stdin.write_all(&dy.to_le_bytes())?;
            self.stdin.write_all(&dz.to_bits().to_le_bytes())?;
        }
        self.stdin.flush()?;
        let mut out = Vec::with_capacity(queries.len());
        for _ in 0..queries.len() {
            out.push((self.read_f32()?, self.read_f32()?));
        }
        Ok(out)
    }

    fn reg_undistort(&mut self, depth: &[f32]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_REG_UNDISTORT.to_le_bytes())?;
        for &v in depth {
            self.stdin.write_all(&v.to_bits().to_le_bytes())?;
        }
        self.stdin.flush()?;
        self.read_f32_vec(DEPTH_PIXELS)
    }

    fn reg_apply_frame(
        &mut self,
        rgb_bgrx: &[u8],
        depth: &[f32],
        enable_filter: bool,
        want_bigdepth: bool,
        want_cdm: bool,
    ) -> Result<OracleRegFrameOut, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_REG_APPLY_FRAME.to_le_bytes())?;
        self.stdin.write_all(rgb_bgrx)?;
        for &v in depth {
            self.stdin.write_all(&v.to_bits().to_le_bytes())?;
        }
        self.stdin.write_all(&[
            u8::from(enable_filter),
            u8::from(want_bigdepth),
            u8::from(want_cdm),
        ])?;
        self.stdin.flush()?;

        let undistorted = self.read_f32_vec(DEPTH_PIXELS)?;
        let mut registered = vec![0_u8; REGISTERED_FRAME_BYTES];
        self.stdout.read_exact(&mut registered)?;
        let bigdepth = if want_bigdepth {
            Some(self.read_f32_vec(BIGDEPTH_PIXELS)?)
        } else {
            None
        };
        let color_depth_map = if want_cdm {
            Some(self.read_i32_vec(DEPTH_PIXELS)?)
        } else {
            None
        };
        Ok((undistorted, registered, bigdepth, color_depth_map))
    }

    fn reg_point_xyz(
        &mut self,
        undistorted: &[f32],
        coords: &[(i32, i32)],
    ) -> Result<Vec<[f32; 3]>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_REG_POINT_XYZ.to_le_bytes())?;
        for &v in undistorted {
            self.stdin.write_all(&v.to_bits().to_le_bytes())?;
        }
        let count = u32::try_from(coords.len())?;
        self.stdin.write_all(&count.to_le_bytes())?;
        for &(r, c) in coords {
            self.stdin.write_all(&r.to_le_bytes())?;
            self.stdin.write_all(&c.to_le_bytes())?;
        }
        self.stdin.flush()?;
        let mut out = Vec::with_capacity(coords.len());
        for _ in 0..coords.len() {
            out.push([self.read_f32()?, self.read_f32()?, self.read_f32()?]);
        }
        Ok(out)
    }

    fn reg_point_xyz_rgb(
        &mut self,
        undistorted: &[f32],
        registered_bgrx: &[u8],
        coords: &[(i32, i32)],
    ) -> Result<Vec<OraclePointXyzRgb>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_REG_POINT_XYZRGB.to_le_bytes())?;
        for &v in undistorted {
            self.stdin.write_all(&v.to_bits().to_le_bytes())?;
        }
        self.stdin.write_all(registered_bgrx)?;
        let count = u32::try_from(coords.len())?;
        self.stdin.write_all(&count.to_le_bytes())?;
        for &(r, c) in coords {
            self.stdin.write_all(&r.to_le_bytes())?;
            self.stdin.write_all(&c.to_le_bytes())?;
        }
        self.stdin.flush()?;
        let mut out = Vec::with_capacity(coords.len());
        for _ in 0..coords.len() {
            let xyz = [self.read_f32()?, self.read_f32()?, self.read_f32()?];
            let mut bgrx = [0_u8; 4];
            self.stdout.read_exact(&mut bgrx)?;
            out.push((xyz, bgrx));
        }
        Ok(out)
    }

    fn depth_stream_parse(
        &mut self,
        chunks: &[(bool, Vec<u8>)],
    ) -> Result<OracleDepthStreamOut, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_DEPTH_STREAM_PARSE.to_le_bytes())?;
        let count = u32::try_from(chunks.len())?;
        self.stdin.write_all(&count.to_le_bytes())?;
        for (ready, bytes) in chunks {
            self.stdin.write_all(&[u8::from(*ready)])?;
            let len = u32::try_from(bytes.len())?;
            self.stdin.write_all(&len.to_le_bytes())?;
            if !bytes.is_empty() {
                self.stdin.write_all(bytes)?;
            }
        }
        self.stdin.flush()?;

        let emitted = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(emitted);
        for _ in 0..emitted {
            let seq = self.read_u32()?;
            let ts = self.read_u32()?;
            let len = self.read_u32()? as usize;
            let mut data = vec![0_u8; len];
            if len > 0 {
                self.stdout.read_exact(&mut data)?;
            }
            out.push((seq, ts, data));
        }
        Ok(out)
    }

    fn rgb_stream_parse(
        &mut self,
        chunks: &[(bool, Vec<u8>)],
    ) -> Result<OracleRgbStreamOut, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_RGB_STREAM_PARSE.to_le_bytes())?;
        let count = u32::try_from(chunks.len())?;
        self.stdin.write_all(&count.to_le_bytes())?;
        for (ready, bytes) in chunks {
            self.stdin.write_all(&[u8::from(*ready)])?;
            let len = u32::try_from(bytes.len())?;
            self.stdin.write_all(&len.to_le_bytes())?;
            if !bytes.is_empty() {
                self.stdin.write_all(bytes)?;
            }
        }
        self.stdin.flush()?;

        let emitted = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(emitted);
        for _ in 0..emitted {
            let seq = self.read_u32()?;
            let ts = self.read_u32()?;
            let exposure = self.read_f32()?;
            let gain = self.read_f32()?;
            let gamma = self.read_f32()?;
            let len = self.read_u32()? as usize;
            let mut jpeg = vec![0_u8; len];
            if len > 0 {
                self.stdout.read_exact(&mut jpeg)?;
            }
            out.push((seq, ts, exposure, gain, gamma, jpeg));
        }
        Ok(out)
    }
}

impl Drop for CppOracle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn assert_ir_params_bits_eq(actual: &IrCameraParams, expected: &IrCameraParams, ctx: &str) {
    let pairs = [
        ("fx", actual.fx, expected.fx),
        ("fy", actual.fy, expected.fy),
        ("cx", actual.cx, expected.cx),
        ("cy", actual.cy, expected.cy),
        ("k1", actual.k1, expected.k1),
        ("k2", actual.k2, expected.k2),
        ("k3", actual.k3, expected.k3),
        ("p1", actual.p1, expected.p1),
        ("p2", actual.p2, expected.p2),
    ];
    for (name, a, e) in pairs {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{ctx} field {name} mismatch: rust=0x{:08x} ({a}), cpp=0x{:08x} ({e})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

fn color_params_fields(c: &ColorCameraParams) -> [(&'static str, f32); 26] {
    [
        ("fx", c.fx),
        ("fy", c.fy),
        ("cx", c.cx),
        ("cy", c.cy),
        ("shift_d", c.shift_d),
        ("shift_m", c.shift_m),
        ("mx_x3y0", c.mx_x3y0),
        ("mx_x0y3", c.mx_x0y3),
        ("mx_x2y1", c.mx_x2y1),
        ("mx_x1y2", c.mx_x1y2),
        ("mx_x2y0", c.mx_x2y0),
        ("mx_x0y2", c.mx_x0y2),
        ("mx_x1y1", c.mx_x1y1),
        ("mx_x1y0", c.mx_x1y0),
        ("mx_x0y1", c.mx_x0y1),
        ("mx_x0y0", c.mx_x0y0),
        ("my_x3y0", c.my_x3y0),
        ("my_x0y3", c.my_x0y3),
        ("my_x2y1", c.my_x2y1),
        ("my_x1y2", c.my_x1y2),
        ("my_x2y0", c.my_x2y0),
        ("my_x0y2", c.my_x0y2),
        ("my_x1y1", c.my_x1y1),
        ("my_x1y0", c.my_x1y0),
        ("my_x0y1", c.my_x0y1),
        ("my_x0y0", c.my_x0y0),
    ]
}

fn assert_color_params_bits_eq(
    actual: &ColorCameraParams,
    expected: &ColorCameraParams,
    ctx: &str,
) {
    for ((name, a), (_, e)) in color_params_fields(actual)
        .iter()
        .zip(color_params_fields(expected).iter())
    {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{ctx} field {name} mismatch: rust=0x{:08x} ({a}), cpp=0x{:08x} ({e})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

fn assert_f32_slice_bits_eq(actual: &[f32], expected: &[f32], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx} slice len mismatch");
    for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{ctx}[{idx}] bit mismatch: rust=0x{:08x}, cpp=0x{:08x}",
            a.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
fn parity_struct_sizes_and_constants() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_struct_sizes_and_constants")? else {
        return Ok(());
    };
    let sizes = oracle.struct_sizes()?;

    assert_eq!(sizes[0] as usize, COMMAND_HEADER_SIZE);
    assert_eq!(sizes[1] as usize, COMMAND_HEADER_SIZE + 4);
    assert_eq!(sizes[2] as usize, COMMAND_MAX_SIZE);
    assert_eq!(sizes[3] as usize, RESPONSE_COMPLETE_LENGTH);
    assert_eq!(sizes[4], RESPONSE_COMPLETE_MAGIC);
    assert_eq!(sizes[5] as usize, DEPTH_CAMERA_PARAMS_RESPONSE_SIZE);
    assert_eq!(sizes[6] as usize, RGB_CAMERA_PARAMS_RESPONSE_SIZE);
    assert_eq!(sizes[7] as usize, P0_TABLES_RESPONSE_SIZE);
    assert_eq!(sizes[8] as usize, COLOR_SETTING_RESPONSE_SIZE);
    Ok(())
}

#[test]
fn parity_all_firmware_commands_byte_exact() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_all_firmware_commands_byte_exact")? else {
        return Ok(());
    };
    let sequences = [0_u32, 1, 77, 0x1234_5678, u32::MAX];

    for &seq in &sequences {
        let commands: [(u32, FirmwareCommand); 22] = [
            (0, FirmwareCommand::ReadFirmwareVersions { sequence: seq }),
            (1, FirmwareCommand::ReadHardwareInfo { sequence: seq }),
            (2, FirmwareCommand::InitStreams { sequence: seq }),
            (3, FirmwareCommand::ReadSerialNumber { sequence: seq }),
            (4, FirmwareCommand::ReadP0Tables { sequence: seq }),
            (
                5,
                FirmwareCommand::ReadDepthCameraParameters { sequence: seq },
            ),
            (
                6,
                FirmwareCommand::ReadRgbCameraParameters { sequence: seq },
            ),
            (7, FirmwareCommand::ReadStatus0x090000 { sequence: seq }),
            (8, FirmwareCommand::ReadStatus0x100007 { sequence: seq }),
            (9, FirmwareCommand::ReadStatus0x02006F { sequence: seq }),
            (10, FirmwareCommand::ReadStatus0x020070 { sequence: seq }),
            (11, FirmwareCommand::ReadData0x26 { sequence: seq }),
            (12, FirmwareCommand::SetStreamDisabled { sequence: seq }),
            (13, FirmwareCommand::SetStreamEnabled { sequence: seq }),
            (14, FirmwareCommand::Unknown0x46 { sequence: seq }),
            (15, FirmwareCommand::Unknown0x47 { sequence: seq }),
            (16, FirmwareCommand::Stop { sequence: seq }),
            (17, FirmwareCommand::Shutdown { sequence: seq }),
            (18, FirmwareCommand::SetModeDisabled { sequence: seq }),
            (19, FirmwareCommand::SetModeEnabled { sequence: seq }),
            (
                20,
                FirmwareCommand::SetModeEnabledWith0x00640064 { sequence: seq },
            ),
            (
                21,
                FirmwareCommand::SetModeEnabledWith0x00500050 { sequence: seq },
            ),
        ];

        for (kind, cmd) in commands {
            let (c_size, c_max, c_min, c_seq, c_bytes) =
                oracle.encode_command(kind, seq, 0, 0, LedSettings::default(), false)?;
            verify_command_matches(&cmd, c_size, c_max, c_min, c_seq, &c_bytes)?;
        }
    }

    for raw_code in (0_u32..=2).chain(10..=83) {
        let ctype = ColorSettingCommandType::try_from(raw_code)?;
        for &uval in &[0_u32, 1, 3, 4, u32::MAX] {
            let cmd = FirmwareCommand::color_setting_u32(ctype, uval);
            let (c_size, c_max, c_min, c_seq, c_bytes) =
                oracle.encode_command(22, 999, raw_code, uval, LedSettings::default(), false)?;
            verify_command_matches(&cmd, c_size, c_max, c_min, c_seq, &c_bytes)?;
        }
        for &fval in &[-0.0_f32, 0.0, -2.0, 2.0, 16.667, 1e-40, f32::MAX] {
            let cmd = FirmwareCommand::color_setting_f32(ctype, fval);
            let (c_size, c_max, c_min, c_seq, c_bytes) = oracle.encode_command(
                22,
                999,
                raw_code,
                fval.to_bits(),
                LedSettings::default(),
                true,
            )?;
            verify_command_matches(&cmd, c_size, c_max, c_min, c_seq, &c_bytes)?;
        }
    }

    let led_cases = [
        LedSettings::default(),
        LedSettings {
            led_id: 1,
            mode: 1,
            start_level: 1000,
            stop_level: 250,
            interval_in_ms: 500,
            reserved: 0,
        },
        LedSettings {
            led_id: u16::MAX,
            mode: u16::MAX,
            start_level: u16::MAX,
            stop_level: u16::MAX,
            interval_in_ms: u32::MAX,
            reserved: u32::MAX,
        },
    ];
    for led in led_cases {
        let cmd = FirmwareCommand::LedSetting(led);
        let (c_size, c_max, c_min, c_seq, c_bytes) =
            oracle.encode_command(23, 123, 0, 0, led, false)?;
        verify_command_matches(&cmd, c_size, c_max, c_min, c_seq, &c_bytes)?;
    }

    Ok(())
}

fn verify_command_matches(
    cmd: &FirmwareCommand,
    c_size: u32,
    c_max: u32,
    c_min: u32,
    c_seq: u32,
    c_bytes: &[u8],
) -> TestResult {
    let spec = cmd.wire_spec();
    let (buf, r_len) = cmd.encode_fixed();
    assert_eq!(r_len, c_size as usize);
    assert_eq!(spec.wire_size(), c_size as usize);
    assert_eq!(spec.max_response_length, c_max);
    assert_eq!(spec.min_response_length, c_min);
    assert_eq!(spec.sequence, c_seq);
    assert_eq!(&buf[..r_len], c_bytes);

    let parsed = RawCommand::parse(c_bytes)?;
    assert_eq!(parsed.magic, COMMAND_MAGIC);
    assert_eq!(parsed.sequence, c_seq);
    assert_eq!(parsed.max_response_length, c_max);
    assert_eq!(parsed.command, spec.command);
    assert_eq!(parsed.reserved0, 0);
    assert_eq!(parsed.param_count, spec.param_count);
    assert_eq!(parsed.params, spec.params);
    Ok(())
}

#[test]
fn parity_serial_firmware_status_color_responses() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_serial_firmware_status_color_responses")?
    else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);

    // SerialNumberResponse
    let mut full_serial = vec![0_u8; 128];
    for (i, ch) in b"051864434747".iter().enumerate() {
        full_serial[i * 2] = *ch;
        full_serial[i * 2 + 1] = 0xAA; // non-zero UTF-16LE high byte ignored by C++
    }
    let no_nul = vec![b'A', 0x00, b'9', 0xFF, b'Z', 0x01];
    let serial_cases = [
        vec![],
        vec![0, 0],
        vec![0, 0xFF, b'X', 0],
        no_nul,
        full_serial,
    ];
    for case in &serial_cases {
        let c_s = oracle.serial_number(case)?;
        let r_s = parse_serial_number(case)?;
        let wrapped = SerialNumberResponse::parse(case)?;
        assert_eq!(r_s, c_s);
        assert_eq!(wrapped.as_str(), c_s);
    }
    for _ in 0..10 {
        let mut buf = vec![0_u8; 128];
        for pair in buf.as_chunks_mut::<2>().0 {
            pair[0] = b'0' + u8::try_from(rng.next_u32() % 10)?;
            pair[1] = u8::try_from(rng.next_u32() & 0xff)?;
        }
        buf[24] = 0;
        let c_s = oracle.serial_number(&buf)?;
        assert_eq!(parse_serial_number(&buf)?, c_s);
    }

    // FirmwareVersionResponse (64, 112, 512 bytes)
    for &len in &[64_usize, 112, 512] {
        let mut buf = vec![0_u8; len];
        rng.fill_bytes(&mut buf);
        let c_fw = oracle.firmware_version(&buf)?;
        let r_fw = FirmwareVersionResponse::parse(&buf)?;
        assert_eq!(r_fw.to_version_string(), c_fw);
        assert_eq!(r_fw.to_string(), c_fw);
    }
    let mut boundary_fw = vec![0_u8; 64];
    boundary_fw[48..52].copy_from_slice(&0xFFFF_FFFF_u32.to_le_bytes());
    boundary_fw[52..56].copy_from_slice(&0xFFFF_FFFF_u32.to_le_bytes());
    boundary_fw[56..60].copy_from_slice(&0xFFFF_FFFF_u32.to_le_bytes());
    assert_eq!(
        FirmwareVersionResponse::parse(&boundary_fw)?.to_version_string(),
        oracle.firmware_version(&boundary_fw)?
    );

    // Status0x090000Response
    for &val in &[0_u32, 1, 0x1234_5678, u32::MAX] {
        let raw = val.to_le_bytes();
        assert_eq!(parse_status_0x090000(&raw)?, oracle.status_0x090000(raw)?);
    }

    // ColorSettingResponse
    let cs_floats = [
        (-0.0_f32).to_bits(),
        0.0_f32.to_bits(),
        1.0_f32.to_bits(),
        f32::MIN.to_bits(),
        f32::MAX.to_bits(),
        1_u32,           // subnormal
        0x7FC0_0001_u32, // quiet NaN
    ];
    for &bits in &cs_floats {
        let mut raw = [0_u8; 16];
        raw[0..4].copy_from_slice(&rng.next_u32().to_le_bytes());
        raw[4..8].copy_from_slice(&rng.next_u32().to_le_bytes());
        raw[8..12].copy_from_slice(&rng.next_u32().to_le_bytes());
        raw[12..16].copy_from_slice(&bits.to_le_bytes());
        let (c_resp, c_f32) = oracle.color_setting_resp(&raw)?;
        let r_resp = ColorSettingResponse::parse(&raw)?;
        assert_eq!(r_resp, c_resp);
        assert_eq!(r_resp.data_f32().to_bits(), c_f32.to_bits());
    }

    Ok(())
}

#[test]
fn parity_depth_camera_params_bitwise() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_depth_camera_params_bitwise")? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0xCAFE_BABE_1234_5678);

    // Boundary values including -0.0, subnormals, qNaN, extremes, and trailing bytes
    let boundary_vals: [f32; 23] = [
        365.7293,
        365.7293,
        -0.0,
        257.6038,
        206.867,
        0.086_768_14,
        -0.267_656_4,
        f32::from_bits(1),
        f32::MIN,
        f32::MAX,
        f32::from_bits(0x7FC0_0042),
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        1e-20,
        1e20,
        0.5,
        -0.5,
        42.0,
        -42.0,
        f32::from_bits(0x8000_0001),
    ];
    let mut boundary_buf = vec![0xA5_u8; DEPTH_CAMERA_PARAMS_RESPONSE_SIZE + 17];
    for (i, v) in boundary_vals.iter().enumerate() {
        boundary_buf[i * 4..(i + 1) * 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    check_depth_params_against_oracle(&mut oracle, &boundary_buf, "boundary")?;

    for idx in 0..20_usize {
        let mut buf = vec![0_u8; DEPTH_CAMERA_PARAMS_RESPONSE_SIZE + (idx % 5) * 4];
        for i in 0..23 {
            let v = rng.next_finite_f32();
            buf[i * 4..(i + 1) * 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        check_depth_params_against_oracle(&mut oracle, &buf, &format!("rng-{idx}"))?;
    }

    Ok(())
}

fn check_depth_params_against_oracle(oracle: &mut CppOracle, buf: &[u8], ctx: &str) -> TestResult {
    let (c_resp, c_ir) = oracle.depth_camera_params(buf)?;
    let r_resp = DepthCameraParamsResponse::parse(buf)?;
    let r_ir = parse_ir_camera_params(buf)?;

    assert_eq!(r_resp.fx.to_bits(), c_resp.fx.to_bits(), "{ctx} fx");
    assert_eq!(r_resp.fy.to_bits(), c_resp.fy.to_bits(), "{ctx} fy");
    assert_eq!(
        r_resp.unknown0.to_bits(),
        c_resp.unknown0.to_bits(),
        "{ctx} unknown0"
    );
    assert_eq!(r_resp.cx.to_bits(), c_resp.cx.to_bits(), "{ctx} cx");
    assert_eq!(r_resp.cy.to_bits(), c_resp.cy.to_bits(), "{ctx} cy");
    assert_eq!(r_resp.k1.to_bits(), c_resp.k1.to_bits(), "{ctx} k1");
    assert_eq!(r_resp.k2.to_bits(), c_resp.k2.to_bits(), "{ctx} k2");
    assert_eq!(r_resp.p1.to_bits(), c_resp.p1.to_bits(), "{ctx} p1");
    assert_eq!(r_resp.p2.to_bits(), c_resp.p2.to_bits(), "{ctx} p2");
    assert_eq!(r_resp.k3.to_bits(), c_resp.k3.to_bits(), "{ctx} k3");
    assert_f32_slice_bits_eq(&r_resp.unknown1, &c_resp.unknown1, ctx);
    assert_ir_params_bits_eq(&r_ir, &c_ir, ctx);
    assert_ir_params_bits_eq(&r_resp.to_ir_camera_params(), &c_ir, ctx);
    Ok(())
}

#[test]
fn parity_rgb_camera_params_unaligned_bitwise() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_rgb_camera_params_unaligned_bitwise")?
    else {
        return Ok(());
    };
    let mut rng = Xorshift64(0xDEAD_C0DE_8765_4321);
    let mut t1_scratch = vec![0.0_f32; RGB_COEFF_TABLE1_LEN];
    let mut t2_scratch = vec![0.0_f32; RGB_COEFF_TABLE2_LEN];

    let special_floats = [
        (-0.0_f32).to_bits(),
        0.0_f32.to_bits(),
        f32::MIN.to_bits(),
        f32::MAX.to_bits(),
        f32::MIN_POSITIVE.to_bits(),
        1_u32,
        0x8000_0001_u32,
        0x7FC0_0001_u32,
    ];
    let mut boundary_buf = vec![0x5A_u8; RGB_CAMERA_PARAMS_RESPONSE_SIZE + 31];
    boundary_buf[0] = 1;
    let total_floats = 25 + RGB_COEFF_TABLE1_LEN + RGB_COEFF_TABLE2_LEN;
    for i in 0..total_floats {
        let bits = if i < special_floats.len() {
            special_floats[i]
        } else {
            f32::from(u16::try_from(i)?).to_bits()
        };
        let off = 1 + i * 4;
        boundary_buf[off..off + 4].copy_from_slice(&bits.to_le_bytes());
    }
    check_rgb_params_against_oracle(
        &mut oracle,
        &boundary_buf,
        &mut t1_scratch,
        &mut t2_scratch,
        "boundary",
    )?;

    for idx in 0..10_usize {
        let mut buf = vec![0_u8; RGB_CAMERA_PARAMS_RESPONSE_SIZE + idx * 7];
        buf[0] = u8::try_from(idx)?;
        for i in 0..total_floats {
            let bits = rng.next_finite_f32().to_bits();
            let off = 1 + i * 4;
            buf[off..off + 4].copy_from_slice(&bits.to_le_bytes());
        }
        check_rgb_params_against_oracle(
            &mut oracle,
            &buf,
            &mut t1_scratch,
            &mut t2_scratch,
            &format!("rng-{idx}"),
        )?;
    }

    Ok(())
}

fn check_rgb_params_against_oracle(
    oracle: &mut CppOracle,
    buf: &[u8],
    t1_scratch: &mut [f32],
    t2_scratch: &mut [f32],
    ctx: &str,
) -> TestResult {
    let (c_id, c_params, c_t1, c_t2) = oracle.rgb_camera_params(buf)?;

    let r_zero_alloc = parse_color_camera_params(buf)?;
    assert_color_params_bits_eq(&r_zero_alloc, &c_params, ctx);

    let r_full = RgbCameraParamsResponse::parse(buf)?;
    assert_eq!(r_full.table_id, c_id, "{ctx} table_id");
    assert_color_params_bits_eq(&r_full.to_color_camera_params(), &c_params, ctx);
    assert_f32_slice_bits_eq(r_full.table1(), &c_t1, &format!("{ctx}.table1"));
    assert_f32_slice_bits_eq(r_full.table2(), &c_t2, &format!("{ctx}.table2"));

    let (into_id, into_params) = RgbCameraParamsResponse::parse_into(buf, t1_scratch, t2_scratch)?;
    assert_eq!(into_id, c_id);
    assert_color_params_bits_eq(&into_params, &c_params, ctx);
    assert_f32_slice_bits_eq(t1_scratch, &c_t1, &format!("{ctx}.into_t1"));
    assert_f32_slice_bits_eq(t2_scratch, &c_t2, &format!("{ctx}.into_t2"));
    Ok(())
}

#[test]
fn parity_p0_tables_raw_and_flipped_exact() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_p0_tables_raw_and_flipped_exact")? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x1122_3344_5566_7788);
    let mut reusable = P0Tables::allocated();

    // Structured asymmetric gradient + distinct table signatures (catches any X/Y flip bugs)
    let mut structured = vec![0xAA_u8; P0_TABLES_RESPONSE_SIZE + 128];
    let header_words = [
        32_u32,
        0x1111_2222,
        0x3333_4444,
        u32::try_from(DEPTH_PIXELS * 2)?,
        0x5555_6666,
        0x7777_8888,
        0x9999_AAAA,
        0xBBBB_CCCC,
    ];
    for (i, w) in header_words.iter().enumerate() {
        structured[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    let table_stride = 2 + DEPTH_PIXELS * 2 + 2;
    let guards: [(u16, u16); 3] = [(0x2C9A, 0x1001), (0x08EC, 0x2002), (0x42E8, 0x3003)];
    for (t_idx, &(pre, post)) in guards.iter().enumerate() {
        let base = P0_TABLES_HEADER_SIZE + t_idx * table_stride;
        structured[base..base + 2].copy_from_slice(&pre.to_le_bytes());
        for y in 0..DEPTH_HEIGHT {
            for x in 0..DEPTH_WIDTH {
                let val = u16::try_from((t_idx * 10_000 + y * 13 + x) & 0xFFFF)?;
                let off = base + 2 + (y * DEPTH_WIDTH + x) * 2;
                structured[off..off + 2].copy_from_slice(&val.to_le_bytes());
            }
        }
        let end_off = base + 2 + DEPTH_PIXELS * 2;
        structured[end_off..end_off + 2].copy_from_slice(&post.to_le_bytes());
    }
    check_p0_against_oracle(&mut oracle, &structured, &mut reusable, "structured")?;

    // Constant fill boundary cases + PRNG corpora
    for &fill in &[0x00_u8, 0xFF, 0x55] {
        let buf = vec![fill; P0_TABLES_RESPONSE_SIZE];
        check_p0_against_oracle(
            &mut oracle,
            &buf,
            &mut reusable,
            &format!("fill-0x{fill:02x}"),
        )?;
    }

    for idx in 0..3_usize {
        let mut buf = vec![0_u8; P0_TABLES_RESPONSE_SIZE + idx * 19];
        rng.fill_bytes(&mut buf);
        check_p0_against_oracle(&mut oracle, &buf, &mut reusable, &format!("rng-{idx}"))?;
    }

    Ok(())
}

fn check_p0_against_oracle(
    oracle: &mut CppOracle,
    buf: &[u8],
    reusable: &mut P0Tables,
    ctx: &str,
) -> TestResult {
    let (c_hdr, c_raw, c_flipped) = oracle.p0_tables(buf)?;

    let r_raw = P0Tables::from_command_response_raw(buf)?;
    assert_eq!(r_raw.header(), &c_hdr, "{ctx} raw header");
    assert_eq!(r_raw.p0table0(), c_raw[0].as_slice(), "{ctx} raw t0");
    assert_eq!(r_raw.p0table1(), c_raw[1].as_slice(), "{ctx} raw t1");
    assert_eq!(r_raw.p0table2(), c_raw[2].as_slice(), "{ctx} raw t2");

    let r_flipped = P0Tables::from_command_response(buf)?;
    assert_eq!(r_flipped.header(), &c_hdr, "{ctx} flipped header");
    assert_eq!(
        r_flipped.p0table0(),
        c_flipped[0].as_slice(),
        "{ctx} flipped t0"
    );
    assert_eq!(
        r_flipped.p0table1(),
        c_flipped[1].as_slice(),
        "{ctx} flipped t1"
    );
    assert_eq!(
        r_flipped.p0table2(),
        c_flipped[2].as_slice(),
        "{ctx} flipped t2"
    );

    reusable.load_from_command_response(buf)?;
    assert_eq!(reusable, &r_flipped, "{ctx} in-place reload");
    Ok(())
}

#[test]
fn negative_protocol_rejections() {
    // Truncated & malformed commands
    let valid_cmd = FirmwareCommand::ReadP0Tables { sequence: 1 }
        .encode_fixed()
        .0;
    for short_len in [0_usize, 1, 19] {
        assert_eq!(
            RawCommand::parse(&valid_cmd[..short_len]),
            Err(ProtocolError::PacketTooShort {
                min: COMMAND_HEADER_SIZE,
                actual: short_len
            })
        );
    }
    for bad_len in [21_usize, 23, 25, 35] {
        let buf = vec![0_u8; bad_len];
        assert_eq!(
            RawCommand::parse(&buf),
            Err(ProtocolError::UnsupportedCommandLength(bad_len))
        );
    }

    let mut bad_magic = [0_u8; 24];
    bad_magic[0..4].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
    assert_eq!(
        RawCommand::parse(&bad_magic),
        Err(ProtocolError::BadCommandMagic {
            expected: COMMAND_MAGIC,
            actual: 0xDEAD_BEEF
        })
    );

    // ResponseComplete checks
    assert!(!is_response_complete(&[]));
    assert!(!is_response_complete(&[0_u8; 15]));
    assert!(!is_response_complete(&[0_u8; 17]));
    let mut rc_bad_magic = [0_u8; RESPONSE_COMPLETE_LENGTH];
    rc_bad_magic[0..4].copy_from_slice(&0x0000_0001_u32.to_le_bytes());
    assert!(!is_response_complete(&rc_bad_magic));
    assert_eq!(
        ResponseComplete::parse(&rc_bad_magic),
        Err(ProtocolError::BadResponseCompleteMagic {
            expected: RESPONSE_COMPLETE_MAGIC,
            actual: 1
        })
    );

    // Unknown ColorSettingCommandType codes
    for unknown in (3_u32..=9).chain([84, u32::MAX]) {
        assert_eq!(
            ColorSettingCommandType::try_from(unknown),
            Err(ProtocolError::UnknownColorSettingCommand(unknown))
        );
    }

    // Scalar & string response negative cases
    assert_eq!(
        parse_serial_number(&[b'A', 0, b'B']),
        Err(ProtocolError::InvalidSerialLength(3))
    );
    assert_eq!(
        parse_serial_number(&[0x80, 0x00, 0x00, 0x00]),
        Err(ProtocolError::InvalidSerialEncoding)
    );
    assert_eq!(
        FirmwareVersionResponse::parse(&[0_u8; FIRMWARE_VERSION_MIN_RESPONSE_SIZE - 1]),
        Err(ProtocolError::PacketTooShort {
            min: FIRMWARE_VERSION_MIN_RESPONSE_SIZE,
            actual: FIRMWARE_VERSION_MIN_RESPONSE_SIZE - 1
        })
    );
    assert_eq!(
        parse_status_0x090000(&[0_u8; STATUS_RESPONSE_SIZE - 1]),
        Err(ProtocolError::PacketTooShort {
            min: STATUS_RESPONSE_SIZE,
            actual: STATUS_RESPONSE_SIZE - 1
        })
    );
    assert_eq!(
        ColorSettingResponse::parse(&[0_u8; COLOR_SETTING_RESPONSE_SIZE - 1]),
        Err(ProtocolError::PacketTooShort {
            min: COLOR_SETTING_RESPONSE_SIZE,
            actual: COLOR_SETTING_RESPONSE_SIZE - 1
        })
    );
}

#[test]
fn negative_calibration_rejections() {
    assert_eq!(
        parse_ir_camera_params(&[0_u8; DEPTH_CAMERA_PARAMS_RESPONSE_SIZE - 1]),
        Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
            min: DEPTH_CAMERA_PARAMS_RESPONSE_SIZE,
            actual: DEPTH_CAMERA_PARAMS_RESPONSE_SIZE - 1
        }))
    );
    let short_rgb = vec![0_u8; RGB_CAMERA_PARAMS_RESPONSE_SIZE - 1];
    assert_eq!(
        parse_color_camera_params(&short_rgb),
        Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
            min: RGB_CAMERA_PARAMS_RESPONSE_SIZE,
            actual: RGB_CAMERA_PARAMS_RESPONSE_SIZE - 1
        }))
    );
    let short_p0 = vec![0_u8; P0_TABLES_RESPONSE_SIZE - 1];
    assert_eq!(
        P0Tables::from_command_response(&short_p0),
        Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
            min: P0_TABLES_RESPONSE_SIZE,
            actual: P0_TABLES_RESPONSE_SIZE - 1
        }))
    );

    let p0_valid = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
    let mut bad_out = vec![0_u16; DEPTH_PIXELS - 1];
    let mut ok_out1 = vec![0_u16; DEPTH_PIXELS];
    let mut ok_out2 = vec![0_u16; DEPTH_PIXELS];
    assert_eq!(
        parse_p0_tables_into(&p0_valid, &mut bad_out, &mut ok_out1, &mut ok_out2, true),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_PIXELS,
            actual: DEPTH_PIXELS - 1
        })
    );
}

struct ParityStats {
    max_abs_err: f64,
    max_rel_err: f64,
    max_ulp_diff: u32,
    rmse: f64,
    gt_1e5_count: usize,
    gt_1e5_fraction: f64,
    total_finite: usize,
    nan_inf_mismatches: usize,
}

fn f32_ulp_diff(a: f32, b: f32) -> u32 {
    let ab = a.to_bits();
    let bb = b.to_bits();
    if ab == bb || (a.abs().to_bits() == 0 && b.abs().to_bits() == 0) {
        return 0;
    }
    let to_ordered = |bits: u32| -> u32 {
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    };
    to_ordered(ab).abs_diff(to_ordered(bb))
}

#[allow(clippy::cast_precision_loss)]
fn compare_f32_slices(label: &str, rust: &[f32], cpp: &[f32]) -> Result<ParityStats, String> {
    if rust.len() != cpp.len() {
        return Err(format!(
            "{label}: length mismatch rust={} cpp={}",
            rust.len(),
            cpp.len()
        ));
    }

    let mut max_abs_err = 0.0_f64;
    let mut max_rel_err = 0.0_f64;
    let mut max_ulp_diff = 0_u32;
    let mut sum_sq = 0.0_f64;
    let mut gt_1e5_count = 0_usize;
    let mut total_finite = 0_usize;
    let mut nan_inf_mismatches = 0_usize;

    for (&r, &c) in rust.iter().zip(cpp.iter()) {
        if r.is_nan() || c.is_nan() || r.is_infinite() || c.is_infinite() {
            let same_class = (r.is_nan() && c.is_nan())
                || (r.is_infinite()
                    && c.is_infinite()
                    && r.is_sign_positive() == c.is_sign_positive());
            if !same_class {
                nan_inf_mismatches += 1;
            }
            continue;
        }
        total_finite += 1;
        let err = (f64::from(r) - f64::from(c)).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }
        let denom = f64::from(c).abs().max(f64::from(r).abs()).max(1.0);
        let rel = err / denom;
        if rel > max_rel_err {
            max_rel_err = rel;
        }
        let ulp = f32_ulp_diff(r, c);
        if ulp > max_ulp_diff {
            max_ulp_diff = ulp;
        }
        sum_sq += err * err;
        if err > 1e-5 {
            gt_1e5_count += 1;
        }
    }

    let rmse = if total_finite > 0 {
        (sum_sq / (total_finite as f64)).sqrt()
    } else {
        0.0
    };
    let gt_1e5_fraction = if total_finite > 0 {
        (gt_1e5_count as f64) / (total_finite as f64)
    } else {
        0.0
    };

    println!(
        "[{label}] max_abs_err={max_abs_err:.3e}, max_rel_err={max_rel_err:.3e}, max_ulp={max_ulp_diff}, rmse={rmse:.3e}, frac(>1e-5)={gt_1e5_fraction:.6} ({gt_1e5_count}/{total_finite}), nan_inf_mismatches={nan_inf_mismatches}"
    );
    Ok(ParityStats {
        max_abs_err,
        max_rel_err,
        max_ulp_diff,
        rmse,
        gt_1e5_count,
        gt_1e5_fraction,
        total_finite,
        nan_inf_mismatches,
    })
}

fn json_field_str<'a>(json: &'a str, key: &str) -> Result<&'a str, Box<dyn std::error::Error>> {
    let needle = format!("\"{key}\":");
    let pos = json
        .find(&needle)
        .ok_or_else(|| format!("missing JSON key {key}"))?;
    let after = json[pos + needle.len()..].trim_start();
    let end = after
        .find([',', '\n', '}'])
        .ok_or_else(|| format!("unterminated JSON value for {key}"))?;
    Ok(after[..end].trim())
}

fn json_f32(json: &str, key: &str) -> Result<f32, Box<dyn std::error::Error>> {
    let val_f64: f64 = json_field_str(json, key)?.parse()?;
    #[allow(clippy::cast_possible_truncation)]
    Ok(val_f64 as f32)
}

fn synthetic_fallback_ir_intrinsics(meta_name: &str) -> IrCameraParams {
    // Representative Kinect v2 factory IR intrinsics used when private `testdata/` is absent
    // (for example, in the public OSS repository CI and crates.io tarballs).
    let (df, dcx, dcy, dk1, dk2, dk3) = match meta_name {
        "v2_charuco_rgb_5f.cdump.meta.json" => (1.25_f32, -1.4, 2.1, 0.004, -0.009, 0.005),
        "v2_flat_depth_5f.cdump.meta.json" => (-0.85_f32, 1.8, -1.2, -0.003, 0.007, -0.004),
        "v2_hands_moving_rgb_5f.cdump.meta.json" => (2.10_f32, 0.6, 1.5, 0.006, -0.012, 0.006),
        "v2_static_flat_rgb_5f.cdump.meta.json" => (-1.50_f32, -0.9, -2.0, -0.005, 0.011, -0.005),
        _ => (0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0),
    };
    IrCameraParams {
        fx: 365.729_3 + df,
        fy: 365.729_3 + df,
        cx: 257.603_8 + dcx,
        cy: 206.867 + dcy,
        k1: 0.086_768_14 + dk1,
        k2: -0.267_656_4 + dk2,
        k3: 0.101_132_5 + dk3,
        p1: 0.0,
        p2: 0.0,
    }
}

fn try_load_caldera_ir_intrinsics(
    test_name: &str,
    meta_name: &str,
) -> Result<Option<IrCameraParams>, Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or("failed to locate workspace root")?;
    let path = root.join("testdata/caldera_kint/clips").join(meta_name);
    if !path.exists() {
        eprintln!(
            "NOTE {test_name}: optional {} not present; using representative Kinect v2 IR intrinsics",
            path.display()
        );
        return Ok(Some(synthetic_fallback_ir_intrinsics(meta_name)));
    }
    let json = fs::read_to_string(path)?;
    let ir_start = json
        .find("\"ir_intrinsics\"")
        .ok_or("missing ir_intrinsics block")?;
    let ir_json = &json[ir_start..];
    Ok(Some(IrCameraParams {
        fx: json_f32(ir_json, "fx")?,
        fy: json_f32(ir_json, "fy")?,
        cx: json_f32(ir_json, "cx")?,
        cy: json_f32(ir_json, "cy")?,
        k1: json_f32(ir_json, "k1")?,
        k2: json_f32(ir_json, "k2")?,
        k3: json_f32(ir_json, "k3")?,
        p1: json_f32(ir_json, "p1")?,
        p2: json_f32(ir_json, "p2")?,
    }))
}

fn build_synthetic_p0_response(rng: &mut Xorshift64) -> Vec<u8> {
    let mut buf = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
    buf[0..4].copy_from_slice(&8_u32.to_le_bytes());
    let table_stride = 2 + DEPTH_PIXELS * 2 + 2;
    for t_idx in 0..3_usize {
        let base = P0_TABLES_HEADER_SIZE + t_idx * table_stride + 2;
        for y in 0..DEPTH_HEIGHT {
            for x in 0..DEPTH_WIDTH {
                let raw = match t_idx {
                    0 => u16::try_from((y * 37 + x * 13) % 64_000).unwrap_or(0),
                    1 => u16::try_from(((DEPTH_HEIGHT - 1 - y) * 29 + x * 7) % 64_000).unwrap_or(0),
                    _ => u16::try_from(rng.next_u32() & 0xFFFF).unwrap_or(0),
                };
                let off = base + (y * DEPTH_WIDTH + x) * 2;
                buf[off..off + 2].copy_from_slice(&raw.to_le_bytes());
            }
        }
    }
    buf
}

fn encode_11bit_pixel(packet: &mut [u8], sub: usize, x: usize, y: usize, code11: u16) {
    if !(1..=510).contains(&x) || y >= DEPTH_HEIGHT {
        return;
    }
    let src_row = if y < 212 { y + 212 } else { 423 - y };
    let col_perm = (x >> 2) + ((x & 0x3) << 7);
    let bit_pos = col_perm * 11;
    let word_idx = bit_pos >> 4;
    let shift = bit_pos & 15;
    let byte_off = sub * DEPTH_SUBFRAME_BYTES + src_row * DEPTH_SUBFRAME_ROW_BYTES + word_idx * 2;

    let mut raw = u32::from_le_bytes([
        packet[byte_off],
        packet[byte_off + 1],
        packet[byte_off + 2],
        packet[byte_off + 3],
    ]);
    let mask = 0x7FF_u32 << shift;
    raw = (raw & !mask) | (u32::from(code11 & 0x7FF) << shift);
    let bytes = raw.to_le_bytes();
    packet[byte_off..byte_off + 4].copy_from_slice(&bytes);
}

fn quantize_to_11bit_code(val: f64, lut: &[i16; DEPTH_LUT_SIZE]) -> u16 {
    let target = val.round().clamp(-16_320.0, 16_320.0);
    #[allow(clippy::cast_possible_truncation)]
    let target_i16 = target as i16;
    if target_i16 >= 0 {
        let pos = &lut[..1024];
        let idx = pos.partition_point(|&entry| entry < target_i16);
        let best = if idx == 0 {
            0
        } else if idx >= pos.len() {
            pos.len() - 1
        } else if (i32::from(target_i16) - i32::from(pos[idx - 1])).abs()
            <= (i32::from(pos[idx]) - i32::from(target_i16)).abs()
        {
            idx - 1
        } else {
            idx
        };
        u16::try_from(best).unwrap_or(0)
    } else {
        let neg = &lut[1025..];
        let idx = neg.partition_point(|&entry| entry > target_i16);
        let best = if idx == 0 {
            0
        } else if idx >= neg.len() {
            neg.len() - 1
        } else if (i32::from(neg[idx - 1]) - i32::from(target_i16)).abs()
            <= (i32::from(target_i16) - i32::from(neg[idx])).abs()
        {
            idx - 1
        } else {
            idx
        };
        u16::try_from(1025 + best).unwrap_or(1025)
    }
}

fn encode_tof_pixel(
    packet: &mut [u8],
    x: usize,
    y: usize,
    depth_mm: f64,
    amplitude: f64,
    p0_tables: &P0Tables,
    ir_tables: &IrCameraTables,
) {
    let idx = y * DEPTH_WIDTH + x;
    let zmult = f64::from(ir_tables.z_table()[idx]);
    let lut = ir_tables.lookup_table();
    // Inverse perspective fit: depth_fit ~ depth_linear = zmult * phase;
    // Kinect v2 modulation frequencies (80 MHz, 16 MHz, 120 MHz) correspond to (10, 2, 15) cycles
    // over 9 * unambiguous_dist (phase / 9.0 normalized).
    let base_phase_norm = if zmult > 0.0 {
        (depth_mm / zmult) / 9.0_f64
    } else {
        0.0
    };
    let freq_mults = [10.0_f64, 2.0_f64, 15.0_f64];
    let p0_slices = p0_tables.tables();
    let phase_in_rad = [0.0_f64, 2.094_395_f64, 4.188_79_f64];

    for (freq, (&fmult, p0_slice)) in freq_mults.iter().zip(p0_slices.iter()).enumerate() {
        let p0 = -f64::from(p0_slice[idx]) * 0.000_031_f64 * std::f64::consts::PI;
        let phi = 2.0_f64 * std::f64::consts::PI * fmult * base_phase_norm;
        for (s, &phase_shift) in phase_in_rad.iter().enumerate() {
            let tmp = p0 + phase_shift;
            let sample = amplitude * (tmp + phi).cos();
            let code = quantize_to_11bit_code(sample, lut);
            encode_11bit_pixel(packet, freq * 3 + s, x, y, code);
        }
    }
}

fn build_synthetic_tof_scene_step_and_boundaries(
    p0_tables: &P0Tables,
    ir_tables: &IrCameraTables,
) -> Vec<u8> {
    let mut packet = vec![0_u8; DEPTH_PACKET_BYTES];

    for y in 0..DEPTH_HEIGHT {
        for x in 1..=510 {
            // Saturated band
            if (40..60).contains(&y) && (120..160).contains(&x) {
                encode_11bit_pixel(&mut packet, 0, x, y, 1024);
                encode_11bit_pixel(&mut packet, 4, x, y, 1024);
                encode_11bit_pixel(&mut packet, 8, x, y, 1024);
                continue;
            }
            // Dark / zero-norm block
            if (70..90).contains(&y) && (120..160).contains(&x) {
                continue;
            }
            // Low-IR block below individual_ab_threshold / ab_threshold
            if (100..120).contains(&y) && (120..160).contains(&x) {
                encode_tof_pixel(&mut packet, x, y, 1200.0, 1.5, p0_tables, ir_tables);
                continue;
            }
            // Out-of-range near/far depth bands (< 500 mm, > 4500 mm)
            if (130..150).contains(&y) && (120..160).contains(&x) {
                encode_tof_pixel(&mut packet, x, y, 300.0, 220.0, p0_tables, ir_tables);
                continue;
            }
            if (160..180).contains(&y) && (120..160).contains(&x) {
                encode_tof_pixel(&mut packet, x, y, 5200.0, 220.0, p0_tables, ir_tables);
                continue;
            }

            // Left vs right step edge + vertical ramp across 700..4200 mm (multiple wraps)
            #[allow(clippy::cast_precision_loss)]
            let y_frac = (y as f64) / ((DEPTH_HEIGHT - 1) as f64);
            let (depth_mm, amp) = if x < 256 {
                (750.0 + 1800.0 * y_frac, 260.0)
            } else {
                (2300.0 + 1900.0 * y_frac, 110.0)
            };
            encode_tof_pixel(&mut packet, x, y, depth_mm, amp, p0_tables, ir_tables);
        }
    }
    packet
}

fn build_synthetic_tof_scene_ramp_and_spikes(
    p0_tables: &P0Tables,
    ir_tables: &IrCameraTables,
    rng: &mut Xorshift64,
) -> Vec<u8> {
    let mut packet = vec![0_u8; DEPTH_PACKET_BYTES];

    for y in 0..DEPTH_HEIGHT {
        for x in 1..=510 {
            #[allow(clippy::cast_precision_loss)]
            let diag = ((x + y) as f64) / ((DEPTH_WIDTH + DEPTH_HEIGHT) as f64);
            let mut depth_mm = 600.0 + 3600.0 * diag;
            let mut amp = 180.0 + 400.0 * (1.0 - diag);
            if (x * 17 + y * 31) % 97 == 0 {
                depth_mm += 900.0; // isolated flying-pixel spike
                amp = 45.0;
            }
            if (x * 11 + y * 19) % 211 == 0 {
                encode_11bit_pixel(&mut packet, 1, x, y, 1024);
                continue;
            }
            let jitter = (f64::from(u8::try_from(rng.next_u32() & 0x0F).unwrap_or(0)) - 8.0) * 1.5;
            encode_tof_pixel(
                &mut packet,
                x,
                y,
                depth_mm + jitter,
                amp,
                p0_tables,
                ir_tables,
            );
        }
    }
    packet
}

#[test]
fn parity_ir_camera_tables_against_caldera_kint_intrinsics() -> TestResult {
    let test_name = "parity_ir_camera_tables_against_caldera_kint_intrinsics";
    let Some(mut lib_oracle) = CppOracle::try_spawn_lib(test_name)? else {
        return Ok(());
    };
    let meta_files = [
        "v2_canyon_depth_5f.cdump.meta.json",
        "v2_charuco_rgb_5f.cdump.meta.json",
        "v2_flat_depth_5f.cdump.meta.json",
        "v2_hands_moving_rgb_5f.cdump.meta.json",
        "v2_static_flat_rgb_5f.cdump.meta.json",
    ];

    let mut cases: Vec<(String, IrCameraParams)> = Vec::new();
    for name in meta_files {
        let Some(params) = try_load_caldera_ir_intrinsics(test_name, name)? else {
            return Ok(());
        };
        cases.push((name.to_owned(), params));
    }
    cases.push((
        "synthetic_tangential".to_owned(),
        IrCameraParams {
            p1: 0.001_8,
            p2: -0.002_3,
            ..cases[0].1
        },
    ));
    cases.push((
        "synthetic_zero_distortion".to_owned(),
        IrCameraParams {
            fx: 360.0,
            fy: 362.5,
            cx: 255.25,
            cy: 211.75,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        },
    ));

    for (label, params) in &cases {
        let (cpp_x, cpp_z, c_lut) = lib_oracle.ir_camera_tables(params)?;
        let r_tables = IrCameraTables::new(*params)?;
        assert_eq!(r_tables.divergence_count(), 0, "{label} divergence");
        assert_eq!(
            r_tables.lookup_table().as_slice(),
            c_lut.as_slice(),
            "{label} lut11to16 exact"
        );

        let x_stats = compare_f32_slices(&format!("{label}.xtable"), r_tables.x_table(), &cpp_x)?;
        let z_stats = compare_f32_slices(&format!("{label}.ztable"), r_tables.z_table(), &cpp_z)?;
        assert_eq!(x_stats.nan_inf_mismatches, 0);
        assert_eq!(z_stats.nan_inf_mismatches, 0);
        assert_eq!(x_stats.total_finite, DEPTH_PIXELS);
        assert_eq!(z_stats.total_finite, DEPTH_PIXELS);
        assert!(
            x_stats.max_abs_err <= 1e-4,
            "{label} xtable max_abs_err={}",
            x_stats.max_abs_err
        );
        assert!(
            z_stats.max_abs_err <= 1e-4,
            "{label} ztable max_abs_err={}",
            z_stats.max_abs_err
        );
        assert!(x_stats.rmse <= 1e-5, "{label} xtable rmse={}", x_stats.rmse);
        assert!(z_stats.rmse <= 1e-5, "{label} ztable rmse={}", z_stats.rmse);
        assert_eq!(x_stats.gt_1e5_count, 0, "{label} xtable > 1e-5");
        assert_eq!(z_stats.gt_1e5_count, 0, "{label} ztable > 1e-5");
    }

    Ok(())
}

#[test]
fn parity_trig_tables_and_decode_pixel_measurement() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_trig_tables_and_decode_pixel_measurement")?
    else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x5A17_BEEF_9988_7766);
    let p0_buf = build_synthetic_p0_response(&mut rng);
    let phases = [0.0_f32, 2.094_395, 4.188_79];
    let c_trigs = oracle.trig_tables(&p0_buf, phases)?;

    let mut proc = CpuDepthPacketProcessor::uninitialized();
    proc.load_p0_tables_from_command_response(&p0_buf)?;
    let r_trigs = proc
        .trig_tables()
        .ok_or("expected trig_tables after P0 load")?;

    for (idx, (r_tbl, c_tbl)) in r_trigs.iter().zip(c_trigs.iter()).enumerate() {
        let r_flat: Vec<f32> = r_tbl.iter().flat_map(|row| row.iter().copied()).collect();
        let stats = compare_f32_slices(&format!("trig_table{idx}"), &r_flat, c_tbl)?;
        assert_eq!(stats.nan_inf_mismatches, 0);
        assert!(
            stats.max_abs_err <= 1e-5,
            "trig_table{idx} max_abs_err={}",
            stats.max_abs_err
        );
    }

    // Random raw packet bytes + boundary queries for 11-bit decoding across all alignments 0..15
    let mut raw_packet = vec![0_u8; DEPTH_PACKET_BYTES];
    rng.fill_bytes(&mut raw_packet);
    let lut = IrCameraTables::build_lookup_table();
    let mut queries = Vec::new();
    for sub in 0..9_u32 {
        for &y in &[0_u32, 1, 211, 212, 422, 423, 424] {
            for x in [0_u32, 1, 2, 3, 4, 63, 64, 65, 255, 507, 510, 511, 512] {
                queries.push((sub, x, y));
            }
        }
    }
    let c_decoded = oracle.decode_pixels(&raw_packet, &lut, &queries)?;
    for (&(sub, x, y), &c_val) in queries.iter().zip(c_decoded.iter()) {
        let r_val =
            decode_pixel_measurement(&raw_packet, &lut, sub as usize, x as usize, y as usize)?;
        assert_eq!(
            i32::from(r_val),
            c_val,
            "decode mismatch at sub={sub} x={x} y={y}"
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_tof_scene_against_oracle(
    oracle: &mut CppOracle,
    proc: &mut CpuDepthPacketProcessor,
    p0_buf: &[u8],
    ir_tables: &IrCameraTables,
    scene_name: &str,
    packet: &[u8],
    cfg_name: &str,
    cfg: DepthProcessorConfig,
    ub_safe_edge_mode: bool,
    r_ir: &mut [f32],
    r_depth: &mut [f32],
) -> TestResult {
    proc.set_configuration(cfg);
    proc.process(packet, r_ir, r_depth)?;

    // For (false, true), verify IR directly against public CpuDepthPacketProcessor::process
    // AND verify Depth against the UB-free m_max_edge_test=1 Stage1->Stage2->Filter2 oracle.
    let (c_ir, c_depth) = if ub_safe_edge_mode {
        let (c_ir_direct, _) = oracle.tof_process(
            p0_buf,
            ir_tables.x_table(),
            ir_tables.z_table(),
            ir_tables.lookup_table(),
            cfg,
            packet,
            false,
        )?;
        let (c_ir_safe, c_depth_safe) = oracle.tof_process(
            p0_buf,
            ir_tables.x_table(),
            ir_tables.z_table(),
            ir_tables.lookup_table(),
            cfg,
            packet,
            true,
        )?;
        assert_f32_slice_bits_eq(&c_ir_direct, &c_ir_safe, "ub_safe_ir");
        (c_ir_direct, c_depth_safe)
    } else {
        oracle.tof_process(
            p0_buf,
            ir_tables.x_table(),
            ir_tables.z_table(),
            ir_tables.lookup_table(),
            cfg,
            packet,
            false,
        )?
    };

    let ir_stats = compare_f32_slices(&format!("{scene_name}/{cfg_name}/ir"), r_ir, &c_ir)?;
    let depth_stats =
        compare_f32_slices(&format!("{scene_name}/{cfg_name}/depth"), r_depth, &c_depth)?;

    assert_eq!(ir_stats.nan_inf_mismatches, 0);
    assert_eq!(depth_stats.nan_inf_mismatches, 0);
    assert!(
        ir_stats.max_abs_err <= 1e-4,
        "{scene_name}/{cfg_name}/ir max_abs_err={}",
        ir_stats.max_abs_err
    );
    assert!(
        ir_stats.rmse <= 1e-5,
        "{scene_name}/{cfg_name}/ir rmse={}",
        ir_stats.rmse
    );
    assert!(
        ir_stats.gt_1e5_fraction <= 0.001,
        "{scene_name}/{cfg_name}/ir gt_1e5_fraction={}",
        ir_stats.gt_1e5_fraction
    );
    // Rust's `fast_atan2_wrap_x8` computes `atan2` in `f64` (< 2.3e-10 rad, ~0.0005 ULP of `f32`),
    // matching IEEE-754 / CORE-MATH `atan2f`, whereas older libm implementations (e.g. glibc 2.39
    // SunPro `atan2f` on Ubuntu 24.04) exhibit +/-1 ULP rounding differences on ~16% of angles.
    // At 2048..4500 mm (clipped) a single `f32` ULP is 2.44e-4..4.88e-4 mm, and at 13_000 mm
    // (unclipped PRNG) a single `f32` ULP is 9.77e-4 mm. Bound depth tightly by ULP, relative,
    // absolute, and RMSE tolerances so zero threshold flips or algorithmic drifts can pass.
    let (depth_abs_limit, depth_rel_limit) = if cfg.enable_edge_aware_filter {
        (1e-3, 1e-6)
    } else {
        // Unclipped `edge=false` permits sub-millimeter near-zero PRNG pixels (where a tiny
        // absolute diff has higher relative/ULP ratio) and 13+ m pixels (1 ULP = 9.77e-4 mm).
        (3.5e-3, 2e-5)
    };
    assert!(
        depth_stats.max_abs_err <= depth_abs_limit,
        "{scene_name}/{cfg_name}/depth max_abs_err={} > {depth_abs_limit}",
        depth_stats.max_abs_err
    );
    assert!(
        depth_stats.max_rel_err <= depth_rel_limit,
        "{scene_name}/{cfg_name}/depth max_rel_err={} > {depth_rel_limit}",
        depth_stats.max_rel_err
    );
    if cfg.enable_edge_aware_filter {
        assert!(
            depth_stats.max_ulp_diff <= 4,
            "{scene_name}/{cfg_name}/depth max_ulp_diff={}",
            depth_stats.max_ulp_diff
        );
    }
    assert!(
        depth_stats.rmse <= 5e-5,
        "{scene_name}/{cfg_name}/depth rmse={}",
        depth_stats.rmse
    );
    Ok(())
}

fn verify_step_scene_invariants(proc: &mut CpuDepthPacketProcessor, step_pkt: &[u8]) -> TestResult {
    proc.set_configuration(DepthProcessorConfig::default());
    let mut r_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut r_depth = vec![0.0_f32; DEPTH_PIXELS];
    let mut r_ir_9 = vec![0.0_f32; DEPTH_PIXELS];
    let mut r_depth_9 = vec![0.0_f32; DEPTH_PIXELS];
    proc.process(step_pkt, &mut r_ir, &mut r_depth)?;
    proc.process(
        &step_pkt[..DEPTH_MIN_PACKET_BYTES],
        &mut r_ir_9,
        &mut r_depth_9,
    )?;
    assert_f32_slice_bits_eq(&r_ir_9, &r_ir, "9_vs_10_subframes.ir");
    assert_f32_slice_bits_eq(&r_depth_9, &r_depth, "9_vs_10_subframes.depth");

    let nonzero_depths = r_depth.iter().filter(|&&d| d > 0.0).count();
    let saturated_ir = r_ir
        .iter()
        .filter(|&&v| (v - 65_535.0).abs() < 1e-3)
        .count();
    assert!(
        nonzero_depths > 150_000,
        "expected >150k valid depth pixels in step_and_boundaries, got {nonzero_depths}"
    );
    assert!(
        saturated_ir >= 800,
        "expected >=800 saturated IR pixels in step_and_boundaries, got {saturated_ir}"
    );

    proc.set_configuration(DepthProcessorConfig {
        min_depth: 0.5,
        max_depth: 4.5,
        enable_bilateral_filter: false,
        enable_edge_aware_filter: false,
    });
    let mut r_ir_unfiltered = vec![0.0_f32; DEPTH_PIXELS];
    let mut r_depth_unfiltered = vec![0.0_f32; DEPTH_PIXELS];
    proc.process(step_pkt, &mut r_ir_unfiltered, &mut r_depth_unfiltered)?;
    let filter_diff_count = r_depth
        .iter()
        .zip(r_depth_unfiltered.iter())
        .filter(|(a, b)| (*a - *b).abs() > 1e-3)
        .count();
    assert!(
        filter_diff_count > 1_000,
        "expected bilateral/edge filters to alter >1k pixels, got {filter_diff_count}"
    );
    Ok(())
}

fn cpu_tof_filter_configs() -> [(&'static str, DepthProcessorConfig, bool); 5] {
    [
        (
            "bilateral=true,edge=true",
            DepthProcessorConfig {
                min_depth: 0.5,
                max_depth: 4.5,
                enable_bilateral_filter: true,
                enable_edge_aware_filter: true,
            },
            false,
        ),
        (
            "bilateral=true,edge=false",
            DepthProcessorConfig {
                min_depth: 0.5,
                max_depth: 4.5,
                enable_bilateral_filter: true,
                enable_edge_aware_filter: false,
            },
            false,
        ),
        (
            "bilateral=false,edge=false",
            DepthProcessorConfig {
                min_depth: 0.5,
                max_depth: 4.5,
                enable_bilateral_filter: false,
                enable_edge_aware_filter: false,
            },
            false,
        ),
        (
            "bilateral=false,edge=true",
            DepthProcessorConfig {
                min_depth: 0.5,
                max_depth: 4.5,
                enable_bilateral_filter: false,
                enable_edge_aware_filter: true,
            },
            true,
        ),
        (
            "custom_clip_0.8_3.2",
            DepthProcessorConfig {
                min_depth: 0.8,
                max_depth: 3.2,
                enable_bilateral_filter: true,
                enable_edge_aware_filter: true,
            },
            false,
        ),
    ]
}

#[test]
fn parity_cpu_tof_all_filter_combinations_real_intrinsics() -> TestResult {
    let test_name = "parity_cpu_tof_all_filter_combinations_real_intrinsics";
    let Some(mut oracle) = CppOracle::try_spawn(test_name)? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x2026_1208_CAFE_F00D);

    let Some(ir_params) =
        try_load_caldera_ir_intrinsics(test_name, "v2_canyon_depth_5f.cdump.meta.json")?
    else {
        return Ok(());
    };
    let ir_tables = IrCameraTables::new(ir_params)?;
    let p0_buf = build_synthetic_p0_response(&mut rng);
    let p0_tables = P0Tables::from_command_response(&p0_buf)?;

    let step_pkt = build_synthetic_tof_scene_step_and_boundaries(&p0_tables, &ir_tables);
    let ramp_pkt = build_synthetic_tof_scene_ramp_and_spikes(&p0_tables, &ir_tables, &mut rng);
    let mut prng_pkt = vec![0_u8; DEPTH_PACKET_BYTES];
    rng.fill_bytes(&mut prng_pkt);
    let zeros_pkt = vec![0_u8; DEPTH_PACKET_BYTES];
    let ones_pkt = vec![0xFF_u8; DEPTH_PACKET_BYTES];

    let scenes: [(&str, &[u8]); 5] = [
        ("step_and_boundaries", &step_pkt),
        ("ramp_and_spikes", &ramp_pkt),
        ("prng_raw", &prng_pkt),
        ("all_zeros", &zeros_pkt),
        ("all_0xff", &ones_pkt),
    ];

    let mut proc =
        CpuDepthPacketProcessor::new(ir_params, &p0_tables, DepthProcessorConfig::default())?;
    let mut r_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut r_depth = vec![0.0_f32; DEPTH_PIXELS];

    for (scene_name, packet) in scenes {
        for (cfg_name, cfg, ub_safe_edge_mode) in cpu_tof_filter_configs() {
            check_tof_scene_against_oracle(
                &mut oracle,
                &mut proc,
                &p0_buf,
                &ir_tables,
                scene_name,
                packet,
                cfg_name,
                cfg,
                ub_safe_edge_mode,
                &mut r_ir,
                &mut r_depth,
            )?;
        }
    }

    verify_step_scene_invariants(&mut proc, &step_pkt)?;
    Ok(())
}

#[cfg(feature = "wgpu")]
fn assert_gpu_parity(
    label: &str,
    got: &[f32],
    expected: &[f32],
    max_abs_limit: f64,
    max_fullscale_rel_limit: f64,
    fullscale: f64,
) -> TestResult {
    let stats = compare_f32_slices(label, got, expected)?;
    assert_eq!(stats.nan_inf_mismatches, 0, "{label} NaN/Inf mismatch");
    assert!(
        stats.max_abs_err <= max_abs_limit,
        "{label} max_abs_err={} > {max_abs_limit}",
        stats.max_abs_err
    );
    let fullscale_rel = stats.max_abs_err / fullscale;
    assert!(
        fullscale_rel <= max_fullscale_rel_limit,
        "{label} fullscale_rel={fullscale_rel:.3e} > {max_fullscale_rel_limit:.3e}"
    );
    Ok(())
}

#[cfg(feature = "wgpu")]
#[allow(clippy::too_many_arguments)]
fn verify_wgpu_scene_config(
    oracle: &mut CppOracle,
    cpu_proc: &mut CpuDepthPacketProcessor,
    gpu_proc: &mut freenect2::WgpuDepthPacketProcessor,
    p0_buf: &[u8],
    ir_tables: &IrCameraTables,
    scene_name: &str,
    packet: &[u8],
    cfg_name: &str,
    cfg: DepthProcessorConfig,
    ub_safe_edge_mode: bool,
    c_ir: &mut [f32],
    c_depth: &mut [f32],
    g_ir: &mut [f32],
    g_depth: &mut [f32],
) -> TestResult {
    cpu_proc.set_configuration(cfg);
    gpu_proc.set_configuration(cfg);
    cpu_proc.process(packet, c_ir, c_depth)?;
    gpu_proc.process(packet, g_ir, g_depth)?;

    let (depth_limit, depth_rel_limit) = if cfg.enable_edge_aware_filter {
        (0.005, 1e-4)
    } else if scene_name == "prng_raw" && !cfg.enable_bilateral_filter {
        // Unclipped, unfiltered uniform random noise on software Vulkan (Mesa lavapipe ~12-ULP
        // `atan2`) can shift an isolated noise pixel near a phase-unwrap discontinuity while
        // keeping frame-wide RMSE ~2e-3 mm.
        (2.0, 5e-4)
    } else {
        (0.25, 1e-4)
    };
    assert_gpu_parity(
        &format!("wgpu_vs_cpu/{scene_name}/{cfg_name}/ir"),
        g_ir,
        c_ir,
        0.05,
        1e-6,
        65_535.0,
    )?;
    assert_gpu_parity(
        &format!("wgpu_vs_cpu/{scene_name}/{cfg_name}/depth"),
        g_depth,
        c_depth,
        depth_limit,
        depth_rel_limit,
        f64::from(cfg.max_depth) * 1000.0,
    )?;

    if !ub_safe_edge_mode {
        let (cpp_ir, cpp_depth) = oracle.tof_process(
            p0_buf,
            ir_tables.x_table(),
            ir_tables.z_table(),
            ir_tables.lookup_table(),
            cfg,
            packet,
            false,
        )?;
        assert_gpu_parity(
            &format!("wgpu_vs_cpp/{scene_name}/{cfg_name}/ir"),
            g_ir,
            &cpp_ir,
            0.05,
            1e-6,
            65_535.0,
        )?;
        assert_gpu_parity(
            &format!("wgpu_vs_cpp/{scene_name}/{cfg_name}/depth"),
            g_depth,
            &cpp_depth,
            depth_limit,
            depth_rel_limit,
            f64::from(cfg.max_depth) * 1000.0,
        )?;
    }
    Ok(())
}

#[cfg(feature = "wgpu")]
fn wgpu_filter_configs() -> [(&'static str, DepthProcessorConfig, bool); 5] {
    [
        (
            "bilateral=true,edge=true",
            DepthProcessorConfig::default(),
            false,
        ),
        (
            "bilateral=true,edge=false",
            DepthProcessorConfig {
                enable_edge_aware_filter: false,
                ..DepthProcessorConfig::default()
            },
            false,
        ),
        (
            "bilateral=false,edge=false",
            DepthProcessorConfig {
                enable_bilateral_filter: false,
                enable_edge_aware_filter: false,
                ..DepthProcessorConfig::default()
            },
            false,
        ),
        (
            "bilateral=false,edge=true",
            DepthProcessorConfig {
                enable_bilateral_filter: false,
                ..DepthProcessorConfig::default()
            },
            true,
        ),
        (
            "custom_clip_0.8_3.2",
            DepthProcessorConfig {
                min_depth: 0.8,
                max_depth: 3.2,
                ..DepthProcessorConfig::default()
            },
            false,
        ),
    ]
}

#[cfg(feature = "wgpu")]
#[test]
fn parity_wgpu_tof_all_filter_combinations_real_intrinsics() -> TestResult {
    let test_name = "parity_wgpu_tof_all_filter_combinations_real_intrinsics";
    let Some(mut oracle) = CppOracle::try_spawn(test_name)? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x2026_1208_CAFE_F00D);

    let Some(ir_params) =
        try_load_caldera_ir_intrinsics(test_name, "v2_canyon_depth_5f.cdump.meta.json")?
    else {
        return Ok(());
    };
    let ir_tables = IrCameraTables::new(ir_params)?;
    let p0_buf = build_synthetic_p0_response(&mut rng);
    let p0_tables = P0Tables::from_command_response(&p0_buf)?;

    let step_pkt = build_synthetic_tof_scene_step_and_boundaries(&p0_tables, &ir_tables);
    let ramp_pkt = build_synthetic_tof_scene_ramp_and_spikes(&p0_tables, &ir_tables, &mut rng);
    let mut prng_pkt = vec![0_u8; DEPTH_PACKET_BYTES];
    rng.fill_bytes(&mut prng_pkt);
    let zeros_pkt = vec![0_u8; DEPTH_PACKET_BYTES];
    let ones_pkt = vec![0xFF_u8; DEPTH_PACKET_BYTES];

    let scenes: [(&str, &[u8]); 5] = [
        ("step_and_boundaries", &step_pkt),
        ("ramp_and_spikes", &ramp_pkt),
        ("prng_raw", &prng_pkt),
        ("all_zeros", &zeros_pkt),
        ("all_0xff", &ones_pkt),
    ];

    let mut cpu_proc =
        CpuDepthPacketProcessor::new(ir_params, &p0_tables, DepthProcessorConfig::default())?;
    let mut gpu_proc = freenect2::WgpuDepthPacketProcessor::new(
        ir_params,
        &p0_tables,
        DepthProcessorConfig::default(),
    )?;

    let mut c_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut c_depth = vec![0.0_f32; DEPTH_PIXELS];
    let mut g_ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut g_depth = vec![0.0_f32; DEPTH_PIXELS];

    for (scene_name, packet) in scenes {
        for (cfg_name, cfg, ub_safe_edge_mode) in wgpu_filter_configs() {
            verify_wgpu_scene_config(
                &mut oracle,
                &mut cpu_proc,
                &mut gpu_proc,
                &p0_buf,
                &ir_tables,
                scene_name,
                packet,
                cfg_name,
                cfg,
                ub_safe_edge_mode,
                &mut c_ir,
                &mut c_depth,
                &mut g_ir,
                &mut g_depth,
            )?;
        }
    }

    verify_wgpu_subframes_and_custom_params(
        &mut cpu_proc,
        &mut gpu_proc,
        &step_pkt,
        &ramp_pkt,
        &mut c_ir,
        &mut c_depth,
        &mut g_ir,
        &mut g_depth,
    )
}

#[cfg(feature = "wgpu")]
#[allow(clippy::too_many_arguments)]
fn verify_wgpu_subframes_and_custom_params(
    cpu_proc: &mut CpuDepthPacketProcessor,
    gpu_proc: &mut freenect2::WgpuDepthPacketProcessor,
    step_pkt: &[u8],
    ramp_pkt: &[u8],
    c_ir: &mut [f32],
    c_depth: &mut [f32],
    g_ir: &mut [f32],
    g_depth: &mut [f32],
) -> TestResult {
    gpu_proc.set_configuration(DepthProcessorConfig::default());
    gpu_proc.process(step_pkt, g_ir, g_depth)?;
    let mut g_ir_9 = vec![0.0_f32; DEPTH_PIXELS];
    let mut g_depth_9 = vec![0.0_f32; DEPTH_PIXELS];
    gpu_proc.process(
        &step_pkt[..DEPTH_MIN_PACKET_BYTES],
        &mut g_ir_9,
        &mut g_depth_9,
    )?;
    assert_f32_slice_bits_eq(&g_ir_9, g_ir, "wgpu_9_vs_10_subframes.ir");
    assert_f32_slice_bits_eq(&g_depth_9, g_depth, "wgpu_9_vs_10_subframes.depth");

    let mut custom_params = *cpu_proc.parameters();
    custom_params.phase_offset = 0.05;
    custom_params.phase_in_rad = [0.05, 2.15, 4.25];
    custom_params.min_depth = 700.0;
    custom_params.max_depth = 3800.0;
    cpu_proc.set_parameters(custom_params);
    gpu_proc.set_parameters(custom_params);
    cpu_proc.process(ramp_pkt, c_ir, c_depth)?;
    gpu_proc.process(ramp_pkt, g_ir, g_depth)?;
    assert_gpu_parity("wgpu_custom_params/ir", g_ir, c_ir, 0.05, 1e-6, 65_535.0)?;
    assert_gpu_parity(
        "wgpu_custom_params/depth",
        g_depth,
        c_depth,
        0.005,
        1e-4,
        f64::from(custom_params.max_depth),
    )?;
    Ok(())
}

#[test]
fn negative_tof_cpu_rejections() -> TestResult {
    let mut proc = CpuDepthPacketProcessor::uninitialized();
    let pkt = vec![0_u8; DEPTH_MIN_PACKET_BYTES];
    let mut ir = vec![0.0_f32; DEPTH_PIXELS];
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];

    assert_eq!(
        proc.process(&pkt, &mut ir, &mut depth),
        Err(Freenect2Error::MissingCalibration(
            MissingCalibration::P0Tables
        ))
    );
    let bad_x = vec![0.0_f32; DEPTH_PIXELS - 1];
    let ok_z = vec![0.0_f32; DEPTH_PIXELS];
    assert_eq!(
        proc.load_xz_tables(&bad_x, &ok_z),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_PIXELS,
            actual: DEPTH_PIXELS - 1
        })
    );
    assert_eq!(
        proc.load_lookup_table(&[0_i16; DEPTH_LUT_SIZE - 1]),
        Err(Freenect2Error::InvalidBufferLength {
            expected: DEPTH_LUT_SIZE,
            actual: DEPTH_LUT_SIZE - 1
        })
    );
    assert_eq!(
        proc.load_ir_camera_params(IrCameraParams {
            fx: 0.0,
            fy: 365.0,
            ..IrCameraParams::default()
        }),
        Err(Freenect2Error::InvalidIrCameraParams {
            reason: "focal lengths fx and fy must be non-zero"
        })
    );

    let p0_buf = vec![0_u8; P0_TABLES_RESPONSE_SIZE];
    proc.load_p0_tables_from_command_response(&p0_buf)?;
    assert_eq!(
        proc.process(&pkt, &mut ir, &mut depth),
        Err(Freenect2Error::MissingCalibration(
            MissingCalibration::XzTables
        ))
    );

    let Some(valid_ir) = try_load_caldera_ir_intrinsics(
        "negative_tof_cpu_rejections",
        "v2_flat_depth_5f.cdump.meta.json",
    )?
    else {
        return Ok(());
    };
    proc.load_ir_camera_params(valid_ir)?;
    assert_eq!(
        proc.process(&pkt[..DEPTH_MIN_PACKET_BYTES - 1], &mut ir, &mut depth),
        Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
            min: DEPTH_MIN_PACKET_BYTES,
            actual: DEPTH_MIN_PACKET_BYTES - 1
        }))
    );
    assert_eq!(
        decode_pixel_measurement(&pkt, &IrCameraTables::build_lookup_table(), 9, 10, 10),
        Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
            min: 10 * DEPTH_SUBFRAME_BYTES,
            actual: DEPTH_MIN_PACKET_BYTES
        }))
    );
    Ok(())
}

fn realistic_color_params() -> ColorCameraParams {
    ColorCameraParams {
        fx: 1_081.372_1,
        fy: 1_081.372_1,
        cx: 959.5,
        cy: 539.5,
        shift_d: 863.0,
        shift_m: 52.0,
        mx_x3y0: 0.000_9,
        mx_x0y3: -0.000_4,
        mx_x2y1: 0.000_3,
        mx_x1y2: -0.000_2,
        mx_x2y0: -0.002_5,
        mx_x0y2: 0.001_5,
        mx_x1y1: 0.000_7,
        mx_x1y0: 0.650_4,
        mx_x0y1: -0.004_2,
        mx_x0y0: 0.012_5,
        my_x3y0: -0.000_3,
        my_x0y3: 0.000_8,
        my_x2y1: 0.000_2,
        my_x1y2: -0.000_3,
        my_x2y0: 0.001_2,
        my_x0y2: -0.002_1,
        my_x1y1: 0.000_5,
        my_x1y0: 0.003_8,
        my_x0y1: 0.650_4,
        my_x0y0: -0.018_0,
    }
}

fn try_load_caldera_sample_depth_f32(
    test_name: &str,
) -> Result<Option<Vec<f32>>, Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let Some(root) = manifest_dir.parent().and_then(Path::parent) else {
        return Err("failed to locate workspace root".into());
    };
    let path =
        root.join("testdata/caldera_kint/clips/sample_frames/v2_frame0_depth_512x424_u16le.bin");
    if !path.exists() {
        eprintln!(
            "NOTE {test_name}: optional {} not present; continuing with synthetic depth scene",
            path.display()
        );
        return Ok(None);
    }
    let raw = fs::read(path)?;
    let (chunks, rem) = raw.as_chunks::<2>();
    assert_eq!(rem, []);
    assert_eq!(chunks.len(), DEPTH_PIXELS);
    Ok(Some(
        chunks
            .iter()
            .map(|b| f32::from(u16::from_le_bytes(*b)))
            .collect(),
    ))
}

fn build_synthetic_1080p_bgrx(grayscale: bool) -> Vec<u8> {
    let mut bgrx = vec![0_u8; COLOR_FRAME_BYTES];
    for y in 0..COLOR_HEIGHT {
        for x in 0..COLOR_WIDTH {
            let off = (y * COLOR_WIDTH + x) * 4;
            if grayscale {
                let lum =
                    u8::try_from((x / 8 + y / 5 + ((x / 32) ^ (y / 32)) * 17) & 0xFF).unwrap_or(0);
                bgrx[off] = lum;
                bgrx[off + 1] = lum;
                bgrx[off + 2] = lum;
                bgrx[off + 3] = 0xFF;
            } else {
                let b = u8::try_from((x * 255) / (COLOR_WIDTH - 1)).unwrap_or(0);
                let g = u8::try_from((y * 255) / (COLOR_HEIGHT - 1)).unwrap_or(0);
                let r = if ((x / 64) + (y / 64)).is_multiple_of(2) {
                    220
                } else {
                    40
                };
                bgrx[off] = b;
                bgrx[off + 1] = g;
                bgrx[off + 2] = r;
                bgrx[off + 3] = 0xFF;
            }
        }
    }
    bgrx
}

fn build_occlusion_depth_and_color() -> (Vec<f32>, Vec<u8>) {
    let mut depth = vec![0.0_f32; DEPTH_PIXELS];
    let mut rgb = build_synthetic_1080p_bgrx(false);

    // Inject pixels with R >= 128 and X = 0xFF (forming IEEE-754 NaN bit patterns if punned to f32)
    for chunk in rgb.as_chunks_mut::<4>().0.iter_mut().take(100_000) {
        chunk[2] = 0xFA;
        chunk[3] = 0xFF;
    }

    for y in 0..DEPTH_HEIGHT {
        for x in 0..DEPTH_WIDTH {
            let idx = y * DEPTH_WIDTH + x;
            if !(12..DEPTH_HEIGHT - 12).contains(&y) || !(8..DEPTH_WIDTH - 8).contains(&x) {
                depth[idx] = 0.0;
            } else if (120..220).contains(&y) && (180..220).contains(&x) {
                // Close foreground strip creating parallax occlusion over adjacent background
                depth[idx] = 800.0;
            } else if (120..220).contains(&y) && (220..300).contains(&x) {
                // Background right behind the foreground edge (partially occluded in RGB)
                depth[idx] = 2800.0;
            } else if y == 300 && (100..150).contains(&x) {
                // Invalid negative/zero depths
                depth[idx] = -25.0;
            } else {
                #[allow(clippy::cast_precision_loss)]
                {
                    depth[idx] = 1000.0 + (x as f32) * 2.5 + (y as f32) * 1.5;
                }
            }
        }
    }
    (depth, rgb)
}

#[allow(clippy::cast_precision_loss)]
#[test]
fn parity_rgb_jpeg_against_turbojpeg() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_rgb_jpeg_against_turbojpeg")? else {
        return Ok(());
    };
    // TJSAMP_444 = 0, TJSAMP_422 = 1, TJSAMP_420 = 2, TJSAMP_GRAY = 3
    let cases = [
        ("yuv420_q90", 2_i32, 90_i32, false),
        ("yuv422_q95", 1_i32, 95_i32, false),
        ("yuv444_q95", 0_i32, 95_i32, false),
        ("gray_q95", 3_i32, 95_i32, true),
    ];

    let mut proc = RgbPacketProcessor::new();
    let mut out_direct = vec![0_u8; COLOR_FRAME_BYTES];

    for (label, subsamp, quality, grayscale) in cases {
        let src = build_synthetic_1080p_bgrx(grayscale);
        let (jpeg, cpp_opt) = oracle.jpeg_compress_and_process(
            u32::try_from(COLOR_WIDTH)?,
            u32::try_from(COLOR_HEIGHT)?,
            subsamp,
            quality,
            &src,
        )?;
        let cpp_bgrx = cpp_opt.ok_or("expected 1080p TurboJPEG output")?;

        decode_rgb_jpeg_into(&jpeg, &mut out_direct)?;
        let proc_slice = proc.process(&jpeg)?;
        assert_eq!(proc_slice, out_direct.as_slice(), "{label} proc vs direct");

        let mut max_abs_diff = 0_u8;
        let mut sum_sq = 0_u64;
        let mut gt_2_count = 0_usize;
        let total_channels = COLOR_WIDTH * COLOR_HEIGHT * 3;
        for (r_px, c_px) in out_direct
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpp_bgrx.as_chunks::<4>().0.iter())
        {
            assert_eq!(r_px[3], 0xFF, "{label} alpha/X byte must be 0xFF");
            for ch in 0..3 {
                let d = r_px[ch].abs_diff(c_px[ch]);
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                if d > 2 {
                    gt_2_count += 1;
                }
                sum_sq += u64::from(d) * u64::from(d);
            }
        }
        let rmse = ((sum_sq as f64) / (total_channels as f64)).sqrt();
        println!(
            "[rgb/{label}] jpeg_bytes={}, max_abs_diff={max_abs_diff}, rmse={rmse:.4}, gt_2_channels={gt_2_count}/{total_channels}",
            jpeg.len()
        );
        assert!(
            max_abs_diff <= 4,
            "rgb/{label} max_abs_diff={max_abs_diff} exceeded 4"
        );
        assert!(rmse <= 1.5, "rgb/{label} rmse={rmse} exceeded 1.5");
    }

    // Real 640x480 JPEG dimension mismatch test & truncated scan test
    let small_src = vec![96_u8; 640 * 480 * 4];
    let (small_jpeg, _) = oracle.jpeg_compress_and_process(640, 480, 2, 90, &small_src)?;
    let mut untouched = vec![0x5A_u8; COLOR_FRAME_BYTES];
    assert_eq!(
        decode_rgb_jpeg_into(&small_jpeg, &mut untouched),
        Err(Freenect2Error::UnexpectedColorDimensions {
            expected_width: COLOR_WIDTH,
            expected_height: COLOR_HEIGHT,
            actual_width: 640,
            actual_height: 480,
        })
    );
    assert!(untouched.iter().all(|&b| b == 0x5A));

    let src = build_synthetic_1080p_bgrx(false);
    let (full_jpeg, _) = oracle.jpeg_compress_and_process(1920, 1080, 2, 90, &src)?;
    let truncated = &full_jpeg[..full_jpeg.len() / 2];
    assert!(matches!(
        decode_rgb_jpeg_into(truncated, &mut out_direct),
        Err(Freenect2Error::JpegDecode { .. })
    ));
    Ok(())
}

#[test]
fn parity_registration_single_point_and_undistort() -> TestResult {
    let test_name = "parity_registration_single_point_and_undistort";
    let Some(mut lib_oracle) = CppOracle::try_spawn_lib(test_name)? else {
        return Ok(());
    };
    let meta_files = [
        "v2_canyon_depth_5f.cdump.meta.json",
        "v2_charuco_rgb_5f.cdump.meta.json",
        "v2_flat_depth_5f.cdump.meta.json",
        "v2_hands_moving_rgb_5f.cdump.meta.json",
        "v2_static_flat_rgb_5f.cdump.meta.json",
    ];
    let color = realistic_color_params();
    let sample_depth = try_load_caldera_sample_depth_f32(test_name)?;
    let synthetic_depth = build_occlusion_depth_and_color().0;
    let undistort_depth = sample_depth.as_deref().unwrap_or(&synthetic_depth);

    let mut point_queries = Vec::new();
    for dy in [0_i32, 1, 105, 211, 212, 320, 422, 423] {
        for dx in [0_i32, 1, 127, 256, 384, 510, 511] {
            for dz in [150.0_f32, 500.0, 1000.0, 2500.0, 4500.0, 8000.0, -50.0, 0.0] {
                point_queries.push((dx, dy, dz));
            }
        }
    }

    for (idx, name) in meta_files.iter().enumerate() {
        let Some(mut ir) = try_load_caldera_ir_intrinsics(test_name, name)? else {
            return Ok(());
        };
        if idx == 4 {
            ir.p1 = 0.001_5;
            ir.p2 = -0.001_9;
        }
        lib_oracle.reg_init(&ir, &color)?;
        let reg = Registration::new(ir, color)?;

        let c_pts = lib_oracle.reg_apply_point(&point_queries)?;
        let mut rust_cols = Vec::with_capacity(point_queries.len());
        let mut rust_rows = Vec::with_capacity(point_queries.len());
        let mut cpp_cols = Vec::with_capacity(point_queries.len());
        let mut cpp_rows = Vec::with_capacity(point_queries.len());
        for (&(dx, dy, dz), &(ccx, ccy)) in point_queries.iter().zip(c_pts.iter()) {
            let (rx, ry) = reg.apply_point(usize::try_from(dx)?, usize::try_from(dy)?, dz)?;
            rust_cols.push(rx);
            rust_rows.push(ry);
            cpp_cols.push(ccx);
            cpp_rows.push(ccy);
        }
        let x_stats = compare_f32_slices(&format!("{name}.apply_point.cx"), &rust_cols, &cpp_cols)?;
        let y_stats = compare_f32_slices(&format!("{name}.apply_point.cy"), &rust_rows, &cpp_rows)?;
        assert_eq!(x_stats.nan_inf_mismatches, 0);
        assert_eq!(y_stats.nan_inf_mismatches, 0);
        assert!(x_stats.max_abs_err <= 1e-5);
        assert!(y_stats.max_abs_err <= 1e-5);

        let c_undist = lib_oracle.reg_undistort(undistort_depth)?;
        let mut r_undist = vec![0.0_f32; DEPTH_PIXELS];
        reg.undistort_depth(undistort_depth, &mut r_undist)?;
        let u_stats = compare_f32_slices(&format!("{name}.undistort_depth"), &r_undist, &c_undist)?;
        assert_eq!(u_stats.nan_inf_mismatches, 0);
        assert!(u_stats.max_abs_err <= 1e-5);
    }

    Ok(())
}

fn verify_registration_frame_scene(
    lib_oracle: &mut CppOracle,
    ir: IrCameraParams,
    scene_name: &str,
    color: &ColorCameraParams,
    depth: &[f32],
    rgb: &[u8],
) -> TestResult {
    lib_oracle.reg_init(&ir, color)?;
    let mut reg = Registration::new(ir, *color)?;

    let mut prev_filtered_nonzero = None;
    let mut prev_unfiltered_nonzero = None;

    for enable_filter in [false, true] {
        for want_bigdepth in [false, true] {
            for want_cdm in [false, true] {
                let label = format!(
                    "{scene_name}/filter={enable_filter},bd={want_bigdepth},cdm={want_cdm}"
                );
                let (c_undist, c_reg, c_bd, c_cdm) = lib_oracle.reg_apply_frame(
                    rgb,
                    depth,
                    enable_filter,
                    want_bigdepth,
                    want_cdm,
                )?;

                let mut r_undist = vec![0.0_f32; DEPTH_PIXELS];
                let mut r_reg = vec![0_u8; REGISTERED_FRAME_BYTES];
                let mut r_bd = vec![-777.0_f32; BIGDEPTH_PIXELS];
                let mut r_cdm = vec![-999_i32; DEPTH_PIXELS];

                reg.apply(
                    rgb,
                    depth,
                    &mut r_undist,
                    &mut r_reg,
                    enable_filter,
                    want_bigdepth.then_some(r_bd.as_mut_slice()),
                    want_cdm.then_some(r_cdm.as_mut_slice()),
                )?;

                let u_stats =
                    compare_f32_slices(&format!("{label}.undistorted"), &r_undist, &c_undist)?;
                assert_eq!(u_stats.nan_inf_mismatches, 0);
                assert!(u_stats.max_abs_err <= 1e-5);
                assert_eq!(r_reg, c_reg, "{label}.registered_bgrx exact mismatch");

                if let Some(c_bd_vec) = c_bd {
                    let bd_stats =
                        compare_f32_slices(&format!("{label}.bigdepth"), &r_bd, &c_bd_vec)?;
                    assert_eq!(bd_stats.nan_inf_mismatches, 0);
                    assert!(bd_stats.max_abs_err <= 1e-5);
                    if !enable_filter {
                        assert!(
                            r_bd.iter().all(|&v| v.to_bits() == (-777.0_f32).to_bits()),
                            "{label} bigdepth must stay untouched when enable_filter=false"
                        );
                    }
                }
                if let Some(c_cdm_vec) = c_cdm {
                    assert_eq!(r_cdm, c_cdm_vec, "{label}.color_depth_map exact mismatch");
                }

                let nonzero = r_reg
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|&&px| px != [0, 0, 0, 0])
                    .count();
                if enable_filter {
                    prev_filtered_nonzero = Some(nonzero);
                } else {
                    prev_unfiltered_nonzero = Some(nonzero);
                }
            }
        }
    }

    if let (true, Some(filtered), Some(unfiltered)) = (
        scene_name == "occlusion_and_edge",
        prev_filtered_nonzero,
        prev_unfiltered_nonzero,
    ) {
        assert!(
            filtered < unfiltered,
            "expected occlusion filter to drop background pixels ({filtered} < {unfiltered})"
        );
    }

    Ok(())
}

#[test]
fn parity_registration_frame_apply_all_combinations() -> TestResult {
    let test_name = "parity_registration_frame_apply_all_combinations";
    let Some(mut lib_oracle) = CppOracle::try_spawn_lib(test_name)? else {
        return Ok(());
    };
    let Some(ir) = try_load_caldera_ir_intrinsics(test_name, "v2_canyon_depth_5f.cdump.meta.json")?
    else {
        return Ok(());
    };
    let color_realistic = realistic_color_params();
    let mut color_edge = color_realistic;
    color_edge.my_x0y0 = -0.38;
    color_edge.mx_x0y0 = 0.08;

    let sample_depth = try_load_caldera_sample_depth_f32(test_name)?;
    let (occlusion_depth, occlusion_rgb) = build_occlusion_depth_and_color();

    if let Some(ref depth) = sample_depth {
        let sample_rgb = build_synthetic_1080p_bgrx(false);
        verify_registration_frame_scene(
            &mut lib_oracle,
            ir,
            "caldera_sample",
            &color_realistic,
            depth,
            &sample_rgb,
        )?;
    }
    verify_registration_frame_scene(
        &mut lib_oracle,
        ir,
        "occlusion_and_edge",
        &color_edge,
        &occlusion_depth,
        &occlusion_rgb,
    )?;

    Ok(())
}

#[test]
fn parity_registration_point_xyz_and_xyzrgb() -> TestResult {
    let test_name = "parity_registration_point_xyz_and_xyzrgb";
    let Some(mut lib_oracle) = CppOracle::try_spawn_lib(test_name)? else {
        return Ok(());
    };
    let Some(ir) = try_load_caldera_ir_intrinsics(test_name, "v2_canyon_depth_5f.cdump.meta.json")?
    else {
        return Ok(());
    };
    let color = realistic_color_params();
    lib_oracle.reg_init(&ir, &color)?;
    let mut reg = Registration::new(ir, color)?;

    let (mut depth, rgb) = build_occlusion_depth_and_color();
    let mut undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut reg_bgrx = vec![0_u8; REGISTERED_FRAME_BYTES];
    // Put boundary values directly into distorted locations that map cleanly
    let boundary_cells = [
        (10_usize, 10_usize, 0.0_f32),
        (10, 11, 0.5),
        (10, 12, 1.0), // 1.0 / 1000.0 = 0.001_f32 > 0.001_f64!
        (10, 13, 1.001),
        (10, 14, -5.0),
        (10, 15, f32::NAN),
    ];
    for &(r, c, v) in &boundary_cells {
        depth[r * DEPTH_WIDTH + c] = v;
    }

    reg.apply(&rgb, &depth, &mut undist, &mut reg_bgrx, true, None, None)?;
    // Also force boundary values directly into `undist` at fixed coords so both getPointXYZ paths hit them
    for &(r, c, v) in &boundary_cells {
        undist[r * DEPTH_WIDTH + c] = v;
    }

    let mut coords = Vec::new();
    for r in [0_i32, 1, 10, 150, 206, 207, 300, 422, 423] {
        for c in [0_i32, 1, 10, 11, 12, 13, 14, 15, 200, 257, 350, 510, 511] {
            coords.push((r, c));
        }
    }

    let c_xyz = lib_oracle.reg_point_xyz(&undist, &coords)?;
    let c_xyzrgb = lib_oracle.reg_point_xyz_rgb(&undist, &reg_bgrx, &coords)?;

    let mut r_vals = Vec::with_capacity(coords.len() * 3);
    let mut c_vals = Vec::with_capacity(coords.len() * 3);
    for (idx, &(r, c)) in coords.iter().enumerate() {
        let ru = usize::try_from(r)?;
        let cu = usize::try_from(c)?;
        let xyz = reg.get_point_xyz(&undist, ru, cu)?;
        let (xyz2, bgrx) = reg.get_point_xyz_rgb(&undist, &reg_bgrx, ru, cu)?;
        assert_eq!(xyz[0].to_bits(), xyz2[0].to_bits());
        assert_eq!(xyz[1].to_bits(), xyz2[1].to_bits());
        assert_eq!(xyz[2].to_bits(), xyz2[2].to_bits());
        assert_eq!(bgrx, c_xyzrgb[idx].1, "BGRX mismatch at ({r}, {c})");
        assert_eq!(xyz[2].is_nan(), c_xyz[idx][2].is_nan());
        assert_eq!(xyz[2].is_nan(), c_xyzrgb[idx].0[2].is_nan());
        r_vals.extend_from_slice(&xyz);
        c_vals.extend_from_slice(&c_xyz[idx]);
    }
    let stats = compare_f32_slices("get_point_xyz", &r_vals, &c_vals)?;
    assert_eq!(stats.nan_inf_mismatches, 0);
    assert!(stats.max_abs_err <= 1e-5);
    Ok(())
}

fn check_negative_registration_params(ir: IrCameraParams, color: ColorCameraParams) {
    assert!(matches!(
        Registration::new(IrCameraParams { fx: 0.0, ..ir }, color),
        Err(Freenect2Error::InvalidIrCameraParams { .. })
    ));
    assert!(matches!(
        Registration::new(ir, ColorCameraParams { fx: 0.0, ..color }),
        Err(Freenect2Error::InvalidColorCameraParams { .. })
    ));
    assert!(matches!(
        Registration::new(
            ir,
            ColorCameraParams {
                shift_d: 0.0,
                ..color
            }
        ),
        Err(Freenect2Error::InvalidColorCameraParams { .. })
    ));
    assert!(matches!(
        Registration::new(
            ir,
            ColorCameraParams {
                my_x1y1: f32::INFINITY,
                ..color
            }
        ),
        Err(Freenect2Error::InvalidColorCameraParams { .. })
    ));
}

#[test]
fn negative_stage2_3_rejections() -> TestResult {
    let Some(ir) = try_load_caldera_ir_intrinsics(
        "negative_stage2_3_rejections",
        "v2_canyon_depth_5f.cdump.meta.json",
    )?
    else {
        return Ok(());
    };
    let color = realistic_color_params();
    check_negative_registration_params(ir, color);

    let mut reg = Registration::new(ir, color)?;
    let rgb = vec![0_u8; COLOR_FRAME_BYTES];
    let depth = vec![0.0_f32; DEPTH_PIXELS];
    let mut undist = vec![0.0_f32; DEPTH_PIXELS];
    let mut reg_bgrx = vec![0_u8; REGISTERED_FRAME_BYTES];
    let mut cdm = vec![0_i32; DEPTH_PIXELS - 1];

    let expected_err =
        |expected, actual| Err(Freenect2Error::InvalidBufferLength { expected, actual });
    assert_eq!(
        reg.apply(
            &rgb[..COLOR_FRAME_BYTES - 1],
            &depth,
            &mut undist,
            &mut reg_bgrx,
            true,
            None,
            None
        ),
        expected_err(COLOR_FRAME_BYTES, COLOR_FRAME_BYTES - 1)
    );
    assert_eq!(
        reg.apply(
            &rgb,
            &depth[..DEPTH_PIXELS - 1],
            &mut undist,
            &mut reg_bgrx,
            true,
            None,
            None
        ),
        expected_err(DEPTH_PIXELS, DEPTH_PIXELS - 1)
    );
    assert_eq!(
        reg.apply(
            &rgb,
            &depth,
            &mut undist[..DEPTH_PIXELS - 1],
            &mut reg_bgrx,
            true,
            None,
            None
        ),
        expected_err(DEPTH_PIXELS, DEPTH_PIXELS - 1)
    );
    assert_eq!(
        reg.apply(
            &rgb,
            &depth,
            &mut undist,
            &mut reg_bgrx[..REGISTERED_FRAME_BYTES - 1],
            true,
            None,
            None
        ),
        expected_err(REGISTERED_FRAME_BYTES, REGISTERED_FRAME_BYTES - 1)
    );
    assert_eq!(
        reg.apply(
            &rgb,
            &depth,
            &mut undist,
            &mut reg_bgrx,
            true,
            None,
            Some(&mut cdm)
        ),
        expected_err(DEPTH_PIXELS, DEPTH_PIXELS - 1)
    );
    assert_eq!(
        reg.undistort_depth(&depth[..DEPTH_PIXELS - 1], &mut undist),
        expected_err(DEPTH_PIXELS, DEPTH_PIXELS - 1)
    );
    assert!(matches!(
        reg.apply_point(0, DEPTH_HEIGHT, 1000.0),
        Err(Freenect2Error::InvalidPixelCoordinate { .. })
    ));
    assert!(matches!(
        reg.get_point_xyz(&undist, 0, DEPTH_WIDTH),
        Err(Freenect2Error::InvalidPixelCoordinate { .. })
    ));
    assert!(matches!(
        reg.get_point_xyz_rgb(&undist, &reg_bgrx, DEPTH_HEIGHT, 0),
        Err(Freenect2Error::InvalidPixelCoordinate { .. })
    ));
    Ok(())
}

fn make_depth_subpacket(
    rng: &mut Xorshift64,
    seq: u32,
    sub: u32,
    ts: u32,
    length_override: Option<u32>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut pkt = vec![0_u8; DEPTH_SUBPACKET_FULL_SIZE];
    rng.fill_bytes(&mut pkt[..DEPTH_SUBFRAME_BYTES]);
    // Tag start/end uniquely to catch subframe misplacement or truncation.
    pkt[0..4].copy_from_slice(&seq.to_le_bytes());
    pkt[4..8].copy_from_slice(&sub.to_le_bytes());
    pkt[DEPTH_SUBFRAME_BYTES - 4..DEPTH_SUBFRAME_BYTES].copy_from_slice(&ts.to_le_bytes());

    let footer = DepthSubPacketFooter {
        magic0: rng.next_u32(),
        magic1: rng.next_u32(),
        timestamp: ts,
        sequence: seq,
        subsequence: sub,
        length: length_override.unwrap_or(u32::try_from(DEPTH_SUBFRAME_BYTES)?),
        fields: [0; 32],
    };
    footer.encode(&mut pkt[DEPTH_SUBFRAME_BYTES..])?;
    Ok(pkt)
}

#[test]
fn parity_depth_stream_parser_against_cpp() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_depth_stream_parser_against_cpp")? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x2026_0240_55AA_1234);
    let mut chunks: Vec<(bool, Vec<u8>)> = Vec::new();

    // 1. Partial junk + zero-length sync packet before first valid frame (seq 0, in-order).
    chunks.push((true, vec![0xAB; 777]));
    chunks.push((true, Vec::new()));
    for sub in 0..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub)?;
        let pkt = make_depth_subpacket(&mut rng, 0, sub_u32, 1000 + sub_u32, None)?;
        // Split across multiple chunks including exact payload + isolated 152-byte footer on sub 3.
        if sub == 3 {
            chunks.push((true, pkt[..DEPTH_SUBFRAME_BYTES].to_vec()));
            chunks.push((true, pkt[DEPTH_SUBFRAME_BYTES..].to_vec()));
        } else {
            chunks.push((true, pkt[..12_345].to_vec()));
            chunks.push((true, pkt[12_345..150_000].to_vec()));
            chunks.push((true, pkt[150_000..].to_vec()));
        }
    }

    // 2. Seq 1 out-of-order subframes + overflow chunk + mismatched footer.length subpacket.
    let order = [9_u32, 2, 7, 0, 5, 1, 8, 3, 6, 4];
    for (idx, &sub) in order.iter().enumerate() {
        if idx == 2 {
            // Overflow work buffer (> 298_496 without matching 298_648) -> discarded.
            chunks.push((true, vec![0xCD; 200_000]));
            chunks.push((true, vec![0xEF; 100_000]));
        }
        if idx == 5 {
            // Wrong footer.length -> ignored without clearing already assembled subframes.
            let bad_len = make_depth_subpacket(&mut rng, 1, 9, 2099, Some(12_345))?;
            chunks.push((true, bad_len));
        }
        let pkt = make_depth_subpacket(&mut rng, 1, sub, 2000 + sub, None)?;
        chunks.push((true, pkt));
    }

    // 3. Seq 2 with a missing subframe (sub 6 dropped) -> dropped when seq 5 arrives!
    for sub in [0_u32, 1, 2, 3, 4, 5, 7, 8, 9] {
        chunks.push((
            true,
            make_depth_subpacket(&mut rng, 2, sub, 3000 + sub, None)?,
        ));
    }

    // 4. Seq 5 complete, triggered by seq 6 with ready=false (must skip seq 5!).
    for sub in 0..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub)?;
        chunks.push((
            true,
            make_depth_subpacket(&mut rng, 5, sub_u32, 5000 + sub_u32, None)?,
        ));
    }
    chunks.push((false, make_depth_subpacket(&mut rng, 6, 0, 6000, None)?));

    // 5. Finish seq 6 and jump across sequence 30 boundary (seq 30 complete, triggered by seq 31).
    for sub in 1..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub)?;
        chunks.push((
            true,
            make_depth_subpacket(&mut rng, 6, sub_u32, 6000 + sub_u32, None)?,
        ));
    }
    for sub in 0..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub)?;
        chunks.push((
            true,
            make_depth_subpacket(&mut rng, 30, sub_u32, 30_000 + sub_u32, None)?,
        ));
    }
    for sub in 0..DEPTH_PACKET_SUBFRAMES {
        let sub_u32 = u32::try_from(sub)?;
        chunks.push((
            true,
            make_depth_subpacket(&mut rng, 31, sub_u32, 31_000 + sub_u32, None)?,
        ));
    }
    // Final trigger (seq 32) so seq 31 emits too.
    chunks.push((true, make_depth_subpacket(&mut rng, 32, 0, 32_999, None)?));

    let cpp_out = oracle.depth_stream_parse(&chunks)?;
    let mut rust_parser = DepthPacketStreamParser::new();
    let mut rust_out: OracleDepthStreamOut = Vec::new();
    for (ready, chunk) in &chunks {
        rust_parser.feed_with_ready(chunk, *ready, |pkt| {
            rust_out.push((pkt.sequence, pkt.timestamp, pkt.data.to_vec()));
        });
    }

    assert_eq!(rust_out.len(), cpp_out.len());
    assert_eq!(rust_out.len(), 5, "expected seqs [0, 1, 6, 30, 31]");
    for (idx, (r, c)) in rust_out.iter().zip(cpp_out.iter()).enumerate() {
        assert_eq!(r.0, c.0, "frame {idx} sequence mismatch");
        assert_eq!(r.1, c.1, "frame {idx} timestamp mismatch");
        assert_eq!(r.2.len(), DEPTH_PACKET_BYTES);
        assert_eq!(r.2, c.2, "frame {idx} payload byte mismatch");
    }
    assert_eq!(rust_parser.stats().completed_frames, 5);
    assert_eq!(rust_parser.stats().skipped_not_ready, 1);
    assert_eq!(rust_parser.stats().incomplete_frames_dropped, 1);
    assert_eq!(rust_parser.stats().overflow_subpackets, 1);
    assert_eq!(rust_parser.stats().length_mismatch_subpackets, 1);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_rgb_wire_packet(
    hdr_seq: u32,
    hdr_magic: u32,
    jpeg_payload: &[u8],
    align_bytes: usize,
    filler_bytes: usize,
    ftr_magic_hdr: u32,
    ftr_seq: u32,
    ftr_magic_ftr: u32,
    packet_size_override: Option<u32>,
    filler_len_override: Option<u32>,
    ts: u32,
    exposure: f32,
    gain: f32,
    gamma: f32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let total = RGB_RAW_PACKET_HEADER_SIZE
        + jpeg_payload.len()
        + align_bytes
        + filler_bytes
        + RGB_PACKET_FOOTER_SIZE;
    let mut wire = Vec::with_capacity(total);
    let mut hdr = [0_u8; RGB_RAW_PACKET_HEADER_SIZE];
    RawRgbPacketHeader {
        sequence: hdr_seq,
        magic_header: hdr_magic,
    }
    .encode(&mut hdr)?;
    wire.extend_from_slice(&hdr);
    wire.extend_from_slice(jpeg_payload);
    wire.resize(wire.len() + align_bytes, 0xA5);
    wire.resize(wire.len() + filler_bytes, b'Z');

    let mut ftr = [0_u8; RGB_PACKET_FOOTER_SIZE];
    RgbPacketFooter {
        magic_header: ftr_magic_hdr,
        sequence: ftr_seq,
        filler_length: filler_len_override.unwrap_or(u32::try_from(filler_bytes)?),
        unknown1: 0,
        unknown2: 0,
        timestamp: ts,
        exposure,
        gain,
        magic_footer: ftr_magic_ftr,
        packet_size: packet_size_override.unwrap_or(u32::try_from(total)?),
        gamma,
        unknown4: [0; 3],
    }
    .encode(&mut ftr)?;
    wire.extend_from_slice(&ftr);
    Ok(wire)
}

fn build_rgb_valid_corpus_chunks(
    rng: &mut Xorshift64,
    real_jpeg: &[u8],
) -> Result<StreamChunkList, Box<dyn std::error::Error>> {
    let mut chunks: Vec<(bool, Vec<u8>)> = Vec::new();
    for align in 0..=3_usize {
        let mut payload = vec![0_u8; 400 + align];
        rng.fill_bytes(&mut payload);
        payload[0..2].copy_from_slice(&[0xFF, 0xD8]);
        let end = payload.len();
        payload[end - 2..end].copy_from_slice(&[0xFF, 0xD9]);
        let seq = 1 + u32::try_from(align)?;
        let wire = build_rgb_wire_packet(
            seq,
            RGB_PACKET_MAGIC_BBBB,
            &payload,
            align,
            17 + align * 5,
            RGB_PACKET_MAGIC_9999,
            seq,
            RGB_PACKET_MAGIC_BBBB,
            None,
            None,
            10_000 + u32::try_from(align)?,
            15.5,
            1.25,
            2.2,
        )?;
        chunks.push((true, wire[..12].to_vec()));
        chunks.push((true, Vec::new()));
        chunks.push((true, wire[12..60].to_vec()));
        chunks.push((true, wire[60..wire.len() - 20].to_vec()));
        chunks.push((true, wire[wire.len() - 20..].to_vec()));
    }

    let real_wire = build_rgb_wire_packet(
        5,
        0xDEAD_BEEF,
        real_jpeg,
        2,
        128,
        RGB_PACKET_MAGIC_9999,
        5,
        RGB_PACKET_MAGIC_BBBB,
        None,
        None,
        20_000,
        -0.0,
        1.75,
        3.5,
    )?;
    for slice in real_wire.chunks(16_384) {
        chunks.push((true, slice.to_vec()));
    }

    let double_eoi = [0xFF_u8, 0xD8, 0x01, 0x02, 0xFF, 0xD9, 0xFF, 0xD9];
    chunks.push((
        true,
        build_rgb_wire_packet(
            6,
            RGB_PACKET_MAGIC_BBBB,
            &double_eoi,
            0,
            8,
            RGB_PACKET_MAGIC_9999,
            6,
            RGB_PACKET_MAGIC_BBBB,
            None,
            None,
            30_000,
            1.0,
            1.0,
            1.0,
        )?,
    ));
    Ok(chunks)
}

fn build_rgb_error_and_recovery_chunks() -> Result<StreamChunkList, Box<dyn std::error::Error>> {
    let tiny_jpeg = [0xFF_u8, 0xD8, 0x11, 0x22, 0xFF, 0xD9];
    let cases = [
        (true, tiny_jpeg.as_slice(), 1, 4, 99, None, None, 40_000),
        (true, &tiny_jpeg, 1, 4, 7, Some(999), None, 40_001),
        (true, &tiny_jpeg, 1, 4, 7, None, Some(500), 40_002),
        (
            true,
            &[0xFF, 0xD8, 0x11, 0x22, 0x33, 0x44],
            0,
            4,
            7,
            None,
            None,
            40_003,
        ),
        (false, &tiny_jpeg, 0, 0, 8, None, None, 40_004),
    ];

    let mut chunks = Vec::new();
    for (ready, payload, align, filler, ftr_seq, pkt_sz, ftr_filler, ts) in cases {
        let hdr_seq = if ftr_seq == 8 { 8 } else { 7 };
        chunks.push((
            ready,
            build_rgb_wire_packet(
                hdr_seq,
                RGB_PACKET_MAGIC_BBBB,
                payload,
                align,
                filler,
                RGB_PACKET_MAGIC_9999,
                ftr_seq,
                RGB_PACKET_MAGIC_BBBB,
                pkt_sz,
                ftr_filler,
                ts,
                1.0,
                1.0,
                1.0,
            )?,
        ));
    }

    chunks.push((true, vec![0x55; 1024]));
    chunks.push((true, vec![0x66; RGB_STREAM_BUFFER_CAPACITY]));
    chunks.push((
        true,
        build_rgb_wire_packet(
            10,
            RGB_PACKET_MAGIC_BBBB,
            &tiny_jpeg,
            3,
            24,
            RGB_PACKET_MAGIC_9999,
            10,
            RGB_PACKET_MAGIC_BBBB,
            None,
            None,
            50_000,
            8.0,
            1.5,
            2.5,
        )?,
    ));
    Ok(chunks)
}

#[test]
fn parity_rgb_stream_parser_against_cpp() -> TestResult {
    let Some(mut oracle) = CppOracle::try_spawn("parity_rgb_stream_parser_against_cpp")? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x9999_4242_BEEF_CAFE);

    let src_bgrx = build_synthetic_1080p_bgrx(false);
    let (real_jpeg, _) = oracle.jpeg_compress_and_process(1920, 1080, 2, 85, &src_bgrx)?;

    let mut chunks = build_rgb_valid_corpus_chunks(&mut rng, &real_jpeg)?;
    chunks.extend(build_rgb_error_and_recovery_chunks()?);

    let cpp_out = oracle.rgb_stream_parse(&chunks)?;
    let mut rust_parser = RgbPacketStreamParser::new();
    let mut rust_out: OracleRgbStreamOut = Vec::new();
    for (ready, chunk) in &chunks {
        rust_parser.feed_with_ready(chunk, *ready, |pkt| {
            rust_out.push((
                pkt.sequence,
                pkt.timestamp,
                pkt.exposure,
                pkt.gain,
                pkt.gamma,
                pkt.jpeg.to_vec(),
            ));
        });
    }

    assert_eq!(rust_out.len(), cpp_out.len());
    assert_eq!(rust_out.len(), 7, "expected seqs [1, 2, 3, 4, 5, 6, 10]");
    for (idx, (r, c)) in rust_out.iter().zip(cpp_out.iter()).enumerate() {
        assert_eq!(r.0, c.0, "rgb frame {idx} sequence mismatch");
        assert_eq!(r.1, c.1, "rgb frame {idx} timestamp mismatch");
        assert_eq!(r.2.to_bits(), c.2.to_bits(), "rgb frame {idx} exposure");
        assert_eq!(r.3.to_bits(), c.3.to_bits(), "rgb frame {idx} gain");
        assert_eq!(r.4.to_bits(), c.4.to_bits(), "rgb frame {idx} gamma");
        assert_eq!(r.5, c.5, "rgb frame {idx} jpeg bytes mismatch");
    }
    assert_eq!(rust_parser.stats().completed_frames, 7);
    assert_eq!(rust_parser.stats().skipped_not_ready, 1);
    assert_eq!(rust_parser.stats().header_mismatch_resets, 2);
    assert_eq!(rust_parser.stats().filler_error_resets, 1);
    assert_eq!(rust_parser.stats().missing_eoi_resets, 1);
    assert_eq!(rust_parser.stats().overflow_resets, 1);
    Ok(())
}
