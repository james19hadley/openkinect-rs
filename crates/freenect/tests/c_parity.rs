#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;

use freenect::bayer::bayer_grbg_to_rgb24;
use freenect::lut::{DepthLut, ZeroPlaneInfo, build_depth_to_rgb_shift};
use freenect::protocol::PacketAssembler;
use freenect::registration::{RegInfo, RegPadInfo, Registration};
use freenect::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_RAW_MAX_VALUE, DEPTH_WIDTH};
use freenect::unpack::{unpack_10bit_ir_to_8bit, unpack_10bit_to_16bit, unpack_11bit_to_16bit};
use freenect::video::uyvy_to_rgb24;

type RegTablesTuple = (Vec<u16>, Vec<i32>, Vec<[i32; 2]>);
type StreamSteps = Vec<(i32, bool, i32, u32, u32, u32)>;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const OP_UNPACK_11: u32 = 1;
const OP_UNPACK_16: u32 = 2;
const OP_UNPACK_8: u32 = 3;
const OP_BAYER_RGB: u32 = 4;
const OP_UYVY_RGB: u32 = 5;
const OP_REG_TABLES: u32 = 6;
const OP_APPLY_DEPTH_MM_PACKED: u32 = 7;
const OP_APPLY_DEPTH_MM_UNPACKED: u32 = 8;
const OP_APPLY_REG_PACKED: u32 = 9;
const OP_APPLY_REG_UNPACKED: u32 = 10;
const OP_MAP_RGB_TO_DEPTH: u32 = 11;
const OP_CAMERA_TO_WORLD: u32 = 12;
const OP_STREAM_PROCESS: u32 = 13;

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

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&bytes[..n]);
        }
    }
}

struct COracle {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

fn require_oracles() -> bool {
    std::env::var("OPENKINECT_REQUIRE_ORACLES").as_deref() == Ok("1")
}

fn oracle_binary_path() -> Result<Option<&'static PathBuf>, Box<dyn std::error::Error>> {
    static BIN_PATH: OnceLock<Result<Option<PathBuf>, String>> = OnceLock::new();
    let res = BIN_PATH.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let Some(root) = manifest_dir.parent().and_then(Path::parent) else {
            return Err("failed to locate workspace root".to_owned());
        };
        let ref_dir = root.join("reference/libfreenect");
        let cameras_c = ref_dir.join("src/cameras.c");
        let reg_c = ref_dir.join("src/registration.c");
        let header_h = ref_dir.join("include/libfreenect.h");
        if !cameras_c.exists() || !reg_c.exists() || !header_h.exists() {
            let msg = format!(
                "reference/libfreenect sources not found at {} (expected src/cameras.c, src/registration.c, include/libfreenect.h)",
                ref_dir.display()
            );
            if require_oracles() {
                return Err(format!(
                    "C parity oracle required (OPENKINECT_REQUIRE_ORACLES=1), but {msg}. \
                     Clone OpenKinect/libfreenect (v0.7.5) into reference/libfreenect or unset OPENKINECT_REQUIRE_ORACLES."
                ));
            }
            eprintln!("SKIP freenect C parity tests: {msg}");
            return Ok(None);
        }
        let oracle_src = manifest_dir.join("tests/c_oracle.c");
        let bin_path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("freenect_c_oracle");

        let status = Command::new("cc")
            .arg("-O2")
            .arg("-I")
            .arg(ref_dir.join("include"))
            .arg("-I")
            .arg(ref_dir.join("src"))
            .arg("-I/usr/include/libusb-1.0")
            .arg(&oracle_src)
            .arg("-lm")
            .arg("-o")
            .arg(&bin_path)
            .status()
            .map_err(|e| format!("failed to invoke cc: {e}"))?;

        if !status.success() {
            return Err(format!("failed to compile c_oracle.c (status {status})"));
        }
        Ok(Some(bin_path))
    });
    match res {
        Ok(Some(path)) => Ok(Some(path)),
        Ok(None) => Ok(None),
        Err(msg) => Err(msg.clone().into()),
    }
}

impl COracle {
    fn try_spawn() -> Result<Option<Self>, Box<dyn std::error::Error>> {
        let Some(bin_path) = oracle_binary_path()? else {
            return Ok(None);
        };
        let mut child = Command::new(bin_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;

        let stdin = child
            .stdin
            .take()
            .ok_or("failed to capture c_oracle stdin")?;
        let stdout = child
            .stdout
            .take()
            .ok_or("failed to capture c_oracle stdout")?;

        Ok(Some(Self {
            child,
            stdin: BufWriter::new(stdin),
            stdout: BufReader::new(stdout),
        }))
    }

    fn write_reg_setup(
        &mut self,
        reg_info: &RegInfo,
        pad_info: RegPadInfo,
        zpi: &ZeroPlaneInfo,
        const_shift: f64,
    ) -> TestResult {
        let fields = [
            reg_info.dx_center,
            reg_info.ax,
            reg_info.bx,
            reg_info.cx,
            reg_info.dx,
            reg_info.dx_start,
            reg_info.ay,
            reg_info.by,
            reg_info.cy,
            reg_info.dy,
            reg_info.dy_start,
            reg_info.dx_beta_start,
            reg_info.dy_beta_start,
            reg_info.rollout_blank,
            reg_info.rollout_size,
            reg_info.dx_beta_inc,
            reg_info.dy_beta_inc,
            reg_info.dxdx_start,
            reg_info.dxdy_start,
            reg_info.dydx_start,
            reg_info.dydy_start,
            reg_info.dxdxdx_start,
            reg_info.dydxdx_start,
            reg_info.dxdxdy_start,
            reg_info.dydxdy_start,
            reg_info.back_comp1,
            reg_info.dydydx_start,
            reg_info.back_comp2,
            reg_info.dydydy_start,
        ];
        for v in fields {
            self.stdin.write_all(&v.to_le_bytes())?;
        }
        self.stdin.write_all(&pad_info.start_lines.to_le_bytes())?;
        self.stdin.write_all(&pad_info.end_lines.to_le_bytes())?;
        self.stdin
            .write_all(&pad_info.cropping_lines.to_le_bytes())?;
        self.stdin
            .write_all(&zpi.dcmos_emitter_dist.to_le_bytes())?;
        self.stdin.write_all(&zpi.dcmos_rcmos_dist.to_le_bytes())?;
        self.stdin
            .write_all(&zpi.reference_distance.to_le_bytes())?;
        self.stdin
            .write_all(&zpi.reference_pixel_size.to_le_bytes())?;
        self.stdin.write_all(&const_shift.to_le_bytes())?;
        Ok(())
    }

    fn read_u16_vec(&mut self, count: usize) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let mut raw = vec![0_u8; count * 2];
        self.stdout.read_exact(&mut raw)?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect())
    }

    fn read_i32_vec(&mut self, count: usize) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
        let mut raw = vec![0_u8; count * 4];
        self.stdout.read_exact(&mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect())
    }

    fn unpack_11(&mut self, n: usize, raw: &[u8]) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_UNPACK_11.to_le_bytes())?;
        self.stdin.write_all(&(n as u32).to_le_bytes())?;
        self.stdin.write_all(raw)?;
        self.stdin.flush()?;
        self.read_u16_vec(n)
    }

    fn unpack_16(
        &mut self,
        vw: u8,
        n: usize,
        raw: &[u8],
    ) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_UNPACK_16.to_le_bytes())?;
        self.stdin.write_all(&u32::from(vw).to_le_bytes())?;
        self.stdin.write_all(&(n as u32).to_le_bytes())?;
        self.stdin.write_all(raw)?;
        self.stdin.flush()?;
        self.read_u16_vec(n)
    }

    fn unpack_8(
        &mut self,
        vw: u8,
        n: usize,
        raw: &[u8],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_UNPACK_8.to_le_bytes())?;
        self.stdin.write_all(&u32::from(vw).to_le_bytes())?;
        self.stdin.write_all(&(n as u32).to_le_bytes())?;
        self.stdin.write_all(raw)?;
        self.stdin.flush()?;
        let mut out = vec![0_u8; n];
        self.stdout.read_exact(&mut out)?;
        Ok(out)
    }

    fn bayer_rgb(
        &mut self,
        w: usize,
        h: usize,
        raw: &[u8],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_BAYER_RGB.to_le_bytes())?;
        self.stdin.write_all(&(w as u32).to_le_bytes())?;
        self.stdin.write_all(&(h as u32).to_le_bytes())?;
        self.stdin.write_all(raw)?;
        self.stdin.flush()?;
        let mut out = vec![0_u8; w * h * 3];
        self.stdout.read_exact(&mut out)?;
        Ok(out)
    }

    fn uyvy_rgb(
        &mut self,
        w: usize,
        h: usize,
        raw: &[u8],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_UYVY_RGB.to_le_bytes())?;
        self.stdin.write_all(&(w as u32).to_le_bytes())?;
        self.stdin.write_all(&(h as u32).to_le_bytes())?;
        self.stdin.write_all(raw)?;
        self.stdin.flush()?;
        let mut out = vec![0_u8; w * h * 3];
        self.stdout.read_exact(&mut out)?;
        Ok(out)
    }

    fn reg_tables(
        &mut self,
        reg_info: &RegInfo,
        pad_info: RegPadInfo,
        zpi: &ZeroPlaneInfo,
        const_shift: f64,
    ) -> Result<RegTablesTuple, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_REG_TABLES.to_le_bytes())?;
        self.write_reg_setup(reg_info, pad_info, zpi, const_shift)?;
        self.stdin.flush()?;
        let raw_to_mm = self.read_u16_vec(DEPTH_RAW_MAX_VALUE)?;
        let depth_to_rgb = self.read_i32_vec(10_000)?;
        let flat_reg = self.read_i32_vec(DEPTH_PIXELS * 2)?;
        let reg_table = flat_reg.as_chunks::<2>().0.to_vec();
        Ok((raw_to_mm, depth_to_rgb, reg_table))
    }

    fn apply_depth_mm_packed(
        &mut self,
        reg_info: &RegInfo,
        pad_info: RegPadInfo,
        zpi: &ZeroPlaneInfo,
        const_shift: f64,
        packed: &[u8],
    ) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        self.stdin
            .write_all(&OP_APPLY_DEPTH_MM_PACKED.to_le_bytes())?;
        self.write_reg_setup(reg_info, pad_info, zpi, const_shift)?;
        self.stdin.write_all(packed)?;
        self.stdin.flush()?;
        self.read_u16_vec(DEPTH_PIXELS)
    }

    fn apply_depth_mm_unpacked(
        &mut self,
        reg_info: &RegInfo,
        pad_info: RegPadInfo,
        zpi: &ZeroPlaneInfo,
        const_shift: f64,
        unpacked: &[u16],
    ) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        self.stdin
            .write_all(&OP_APPLY_DEPTH_MM_UNPACKED.to_le_bytes())?;
        self.write_reg_setup(reg_info, pad_info, zpi, const_shift)?;
        for &px in unpacked {
            self.stdin.write_all(&px.to_le_bytes())?;
        }
        self.stdin.flush()?;
        self.read_u16_vec(DEPTH_PIXELS)
    }

    fn apply_reg_packed(
        &mut self,
        reg_info: &RegInfo,
        pad_info: RegPadInfo,
        zpi: &ZeroPlaneInfo,
        const_shift: f64,
        packed: &[u8],
    ) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_APPLY_REG_PACKED.to_le_bytes())?;
        self.write_reg_setup(reg_info, pad_info, zpi, const_shift)?;
        self.stdin.write_all(packed)?;
        self.stdin.flush()?;
        self.read_u16_vec(DEPTH_PIXELS)
    }

    fn apply_reg_unpacked(
        &mut self,
        reg_info: &RegInfo,
        pad_info: RegPadInfo,
        zpi: &ZeroPlaneInfo,
        const_shift: f64,
        unpacked: &[u16],
    ) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_APPLY_REG_UNPACKED.to_le_bytes())?;
        self.write_reg_setup(reg_info, pad_info, zpi, const_shift)?;
        for &px in unpacked {
            self.stdin.write_all(&px.to_le_bytes())?;
        }
        self.stdin.flush()?;
        self.read_u16_vec(DEPTH_PIXELS)
    }

    fn map_rgb_to_depth(
        &mut self,
        reg_info: &RegInfo,
        pad_info: RegPadInfo,
        zpi: &ZeroPlaneInfo,
        const_shift: f64,
        depth_mm: &[u16],
        rgb_raw: &[u8],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_MAP_RGB_TO_DEPTH.to_le_bytes())?;
        self.write_reg_setup(reg_info, pad_info, zpi, const_shift)?;
        for &d in depth_mm {
            self.stdin.write_all(&d.to_le_bytes())?;
        }
        self.stdin.write_all(rgb_raw)?;
        self.stdin.flush()?;
        let mut out = vec![0_u8; DEPTH_PIXELS * 3];
        self.stdout.read_exact(&mut out)?;
        Ok(out)
    }

    fn camera_to_world(
        &mut self,
        zpi: &ZeroPlaneInfo,
        cx: i32,
        cy: i32,
        wz: i32,
    ) -> Result<[f64; 2], Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_CAMERA_TO_WORLD.to_le_bytes())?;
        self.stdin
            .write_all(&zpi.dcmos_emitter_dist.to_le_bytes())?;
        self.stdin.write_all(&zpi.dcmos_rcmos_dist.to_le_bytes())?;
        self.stdin
            .write_all(&zpi.reference_distance.to_le_bytes())?;
        self.stdin
            .write_all(&zpi.reference_pixel_size.to_le_bytes())?;
        self.stdin.write_all(&cx.to_le_bytes())?;
        self.stdin.write_all(&cy.to_le_bytes())?;
        self.stdin.write_all(&wz.to_le_bytes())?;
        self.stdin.flush()?;
        let mut out = [0_u8; 16];
        self.stdout.read_exact(&mut out)?;
        Ok([
            f64::from_le_bytes(out[0..8].try_into()?),
            f64::from_le_bytes(out[8..16].try_into()?),
        ])
    }

    fn stream_process(
        &mut self,
        flag: u8,
        variable_length: bool,
        pkt_size: usize,
        frame_size: usize,
        pkts: &[Vec<u8>],
    ) -> Result<(StreamSteps, Vec<u8>), Box<dyn std::error::Error>> {
        self.stdin.write_all(&OP_STREAM_PROCESS.to_le_bytes())?;
        self.stdin.write_all(&[flag, u8::from(variable_length)])?;
        self.stdin.write_all(&(pkt_size as u32).to_le_bytes())?;
        self.stdin.write_all(&(frame_size as u32).to_le_bytes())?;
        self.stdin.write_all(&(pkts.len() as u32).to_le_bytes())?;
        for pkt in pkts {
            self.stdin.write_all(&(pkt.len() as u32).to_le_bytes())?;
            self.stdin.write_all(pkt)?;
        }
        self.stdin.flush()?;

        let mut steps = Vec::with_capacity(pkts.len());
        for _ in pkts {
            let mut rec = [0_u8; 21];
            self.stdout.read_exact(&mut rec)?;
            steps.push((
                i32::from_le_bytes(rec[0..4].try_into()?),
                rec[4] != 0,
                i32::from_le_bytes(rec[5..9].try_into()?),
                u32::from_le_bytes(rec[9..13].try_into()?),
                u32::from_le_bytes(rec[13..17].try_into()?),
                u32::from_le_bytes(rec[17..21].try_into()?),
            ));
        }
        let mut raw_buf = vec![0_u8; frame_size];
        self.stdout.read_exact(&mut raw_buf)?;
        Ok((steps, raw_buf))
    }
}

impl Drop for COracle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn realistic_reg_info() -> RegInfo {
    RegInfo {
        dx_center: 14,
        ax: -145,
        bx: 52,
        cx: -31,
        dx: 19,
        dx_start: 11200,
        ay: 180,
        by: -65,
        cy: 27,
        dy: -14,
        dy_start: -15800,
        dx_beta_start: 0,
        dy_beta_start: 0,
        rollout_blank: 0,
        rollout_size: 0,
        dx_beta_inc: 0,
        dy_beta_inc: 0,
        dxdx_start: -4200,
        dxdy_start: 650,
        dydx_start: -510,
        dydy_start: -3900,
        dxdxdx_start: 120,
        dydxdx_start: -90,
        dxdxdy_start: 75,
        dydxdy_start: -60,
        back_comp1: 0,
        dydydx_start: 45,
        back_comp2: 0,
        dydydy_start: -35,
    }
}

fn realistic_zero_plane() -> ZeroPlaneInfo {
    ZeroPlaneInfo {
        dcmos_emitter_dist: 7.5,
        dcmos_rcmos_dist: 2.4,
        reference_distance: 120.0,
        reference_pixel_size: 0.1042,
    }
}

#[test]
fn parity_unpack_11bit_10bit_8bit() -> TestResult {
    let Some(mut oracle) = COracle::try_spawn()? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0xDEAD_BEEF_CAFE_BABE);

    // 11-bit boundary and random full 640x480 buffers
    let packed_11_len = DEPTH_PIXELS * 11 / 8;
    let boundary_bytes: [u8; 4] = [0x00, 0xFF, 0x55, 0xAA];
    for &fill in &boundary_bytes {
        let raw = vec![fill; packed_11_len];
        let c_out = oracle.unpack_11(DEPTH_PIXELS, &raw)?;
        let mut r_out = vec![0_u16; DEPTH_PIXELS];
        unpack_11bit_to_16bit(&raw, &mut r_out)?;
        assert_eq!(r_out, c_out, "11-bit fill 0x{fill:02x} mismatch");
    }

    for seed_idx in 0..4_u64 {
        let mut raw = vec![0_u8; packed_11_len];
        rng.fill_bytes(&mut raw);
        let c_out = oracle.unpack_11(DEPTH_PIXELS, &raw)?;
        let mut r_out = vec![0_u16; DEPTH_PIXELS];
        unpack_11bit_to_16bit(&raw, &mut r_out)?;
        assert_eq!(r_out, c_out, "11-bit random {seed_idx} mismatch");
    }

    // 10-bit depth (640x480) & 10-bit IR (640x488) -> u16 & u8
    for &(pixels, fill) in &[
        (DEPTH_PIXELS, 0x00_u8),
        (DEPTH_PIXELS, 0xFF),
        (640 * 488, 0x5A),
        (640 * 488, 0xA5),
    ] {
        let raw_len = pixels * 10 / 8;
        let raw = vec![fill; raw_len];
        let c16 = oracle.unpack_16(10, pixels, &raw)?;
        let mut r16 = vec![0_u16; pixels];
        unpack_10bit_to_16bit(&raw, &mut r16)?;
        assert_eq!(r16, c16);

        let c8 = oracle.unpack_8(10, pixels, &raw)?;
        let mut r8 = vec![0_u8; pixels];
        unpack_10bit_ir_to_8bit(&raw, &mut r8)?;
        assert_eq!(r8, c8);
    }

    for pixels in [DEPTH_PIXELS, 640 * 488, 1280 * 1024] {
        let raw_len = pixels * 10 / 8;
        let mut raw = vec![0_u8; raw_len];
        rng.fill_bytes(&mut raw);

        let c16 = oracle.unpack_16(10, pixels, &raw)?;
        let mut r16 = vec![0_u16; pixels];
        unpack_10bit_to_16bit(&raw, &mut r16)?;
        assert_eq!(r16, c16);

        let c8 = oracle.unpack_8(10, pixels, &raw)?;
        let mut r8 = vec![0_u8; pixels];
        unpack_10bit_ir_to_8bit(&raw, &mut r8)?;
        assert_eq!(r8, c8);
    }

    Ok(())
}

#[test]
fn parity_bayer_and_uyvy_exact_bytes() -> TestResult {
    let Some(mut oracle) = COracle::try_spawn()? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0x1234_5678_9ABC_DEF0);

    // Boundary & odd/small sizes + VGA + SXGA
    for &(w, h) in &[(4_usize, 3_usize), (7, 5), (640, 480), (1280, 1024)] {
        let mut raw = vec![0_u8; w * h];
        rng.fill_bytes(&mut raw);
        let c_rgb = oracle.bayer_rgb(w, h, &raw)?;
        let mut r_rgb = vec![0_u8; w * h * 3];
        bayer_grbg_to_rgb24(&raw, &mut r_rgb, w, h)?;
        assert_eq!(r_rgb, c_rgb, "Bayer {w}x{h} random mismatch");
    }

    // Extreme boundary values (0x00 / 0xFF checkerboard) on 640x480
    let mut checker = vec![0_u8; DEPTH_PIXELS];
    for y in 0..DEPTH_HEIGHT {
        for x in 0..DEPTH_WIDTH {
            checker[y * DEPTH_WIDTH + x] = if (x + y) % 2 == 0 { 0xFF } else { 0x00 };
        }
    }
    let c_chk = oracle.bayer_rgb(DEPTH_WIDTH, DEPTH_HEIGHT, &checker)?;
    let mut r_chk = vec![0_u8; DEPTH_PIXELS * 3];
    bayer_grbg_to_rgb24(&checker, &mut r_chk, DEPTH_WIDTH, DEPTH_HEIGHT)?;
    assert_eq!(r_chk, c_chk);

    // UYVY -> RGB24
    let mut uyvy = vec![0_u8; DEPTH_PIXELS * 2];
    rng.fill_bytes(&mut uyvy);
    let c_yuv = oracle.uyvy_rgb(DEPTH_WIDTH, DEPTH_HEIGHT, &uyvy)?;
    let mut r_yuv = vec![0_u8; DEPTH_PIXELS * 3];
    uyvy_to_rgb24(&uyvy, &mut r_yuv, DEPTH_WIDTH, DEPTH_HEIGHT)?;
    assert_eq!(r_yuv, c_yuv);

    Ok(())
}

#[test]
fn parity_lut_registration_and_mapping_exact() -> TestResult {
    let Some(mut oracle) = COracle::try_spawn()? else {
        return Ok(());
    };
    let mut rng = Xorshift64(0xCAFE_F00D_1357_2468);
    let reg_info = realistic_reg_info();
    let pad_info = RegPadInfo {
        start_lines: 0,
        end_lines: 0,
        cropping_lines: 0,
    };
    let zpi = realistic_zero_plane();

    for &const_shift in &[272.0_f64, 1086.0_f64] {
        let (c_raw_to_mm, c_depth_to_rgb, c_reg_table) =
            oracle.reg_tables(&reg_info, pad_info, &zpi, const_shift)?;

        let lut = DepthLut::new(&zpi, const_shift);
        assert_eq!(lut.raw_to_mm_table().as_slice(), c_raw_to_mm.as_slice());

        let r_d2rgb = build_depth_to_rgb_shift(&zpi);
        assert_eq!(r_d2rgb.as_ref(), c_depth_to_rgb.as_slice());

        let mut reg = Registration::new(reg_info, pad_info, zpi, const_shift);
        assert_eq!(reg.raw_to_mm_table().as_slice(), c_raw_to_mm.as_slice());
        assert_eq!(reg.depth_to_rgb_shift_table(), c_depth_to_rgb.as_slice());
        assert_eq!(reg.registration_table(), c_reg_table.as_slice());

        // Packed 11-bit depth frame -> MM & Registered
        let mut packed = vec![0_u8; DEPTH_PIXELS * 11 / 8];
        rng.fill_bytes(&mut packed);

        let c_mm = oracle.apply_depth_mm_packed(&reg_info, pad_info, &zpi, const_shift, &packed)?;
        let mut r_mm = vec![0_u16; DEPTH_PIXELS];
        lut.apply_packed_to_mm(&packed, &mut r_mm)?;
        assert_eq!(r_mm, c_mm, "apply_depth_to_mm packed mismatch");

        let c_reg = oracle.apply_reg_packed(&reg_info, pad_info, &zpi, const_shift, &packed)?;
        let mut r_reg = vec![0_u16; DEPTH_PIXELS];
        reg.apply_packed(&packed, &mut r_reg)?;
        assert_eq!(r_reg, c_reg, "apply_registration packed mismatch");

        // Unpacked 11-bit depth frame (with 0, 2047 no-value, and random 0..2048)
        let mut unpacked = vec![0_u16; DEPTH_PIXELS];
        unpack_11bit_to_16bit(&packed, &mut unpacked)?;
        unpacked[0] = 0;
        unpacked[1] = 2047;
        unpacked[DEPTH_PIXELS - 1] = 2046;

        let c_mm_u =
            oracle.apply_depth_mm_unpacked(&reg_info, pad_info, &zpi, const_shift, &unpacked)?;
        let mut r_mm_u = vec![0_u16; DEPTH_PIXELS];
        reg.apply_depth_unpacked_to_mm(&unpacked, &mut r_mm_u)?;
        assert_eq!(r_mm_u, c_mm_u, "apply_depth_unpacked_to_mm mismatch");

        let c_reg_u =
            oracle.apply_reg_unpacked(&reg_info, pad_info, &zpi, const_shift, &unpacked)?;
        let mut r_reg_u = vec![0_u16; DEPTH_PIXELS];
        reg.apply_unpacked(&unpacked, &mut r_reg_u)?;
        assert_eq!(r_reg_u, c_reg_u, "apply_registration unpacked mismatch");

        // map_rgb_to_depth with valid depths in 0..10000 (including occlusions and 0)
        let mut depth_for_rgb = vec![0_u16; DEPTH_PIXELS];
        for (i, d) in depth_for_rgb.iter_mut().enumerate() {
            let v = r_mm_u[i];
            *d = if v >= 10_000 { 0 } else { v };
        }
        let mut rgb_raw = vec![0_u8; DEPTH_PIXELS * 3];
        rng.fill_bytes(&mut rgb_raw);

        let c_mapped_rgb = oracle.map_rgb_to_depth(
            &reg_info,
            pad_info,
            &zpi,
            const_shift,
            &depth_for_rgb,
            &rgb_raw,
        )?;
        let mut r_mapped_rgb = vec![0_u8; DEPTH_PIXELS * 3];
        reg.map_rgb_to_depth(&depth_for_rgb, &rgb_raw, &mut r_mapped_rgb)?;
        assert_eq!(r_mapped_rgb, c_mapped_rgb, "map_rgb_to_depth mismatch");

        // camera_to_world
        for &(cx, cy, wz) in &[(0, 0, 500), (320, 240, 1200), (639, 479, 4000)] {
            let c_world = oracle.camera_to_world(&zpi, cx, cy, wz)?;
            let r_world = reg.camera_to_world(cx, cy, wz);
            assert_eq!(r_world[0].to_bits(), c_world[0].to_bits());
            assert_eq!(r_world[1].to_bits(), c_world[1].to_bits());
        }
    }

    Ok(())
}

fn make_stream_pkt(magic: [u8; 2], flag: u8, seq: u8, ts: u32, payload: &[u8]) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(12 + payload.len());
    pkt.extend_from_slice(&magic);
    pkt.push(0);
    pkt.push(flag);
    pkt.push(0);
    pkt.push(seq);
    pkt.push(0);
    pkt.push(0);
    pkt.extend_from_slice(&ts.to_le_bytes());
    pkt.extend_from_slice(payload);
    pkt
}

#[test]
fn parity_packet_assembler_matches_c_stream_process() -> TestResult {
    let Some(mut oracle) = COracle::try_spawn()? else {
        return Ok(());
    };
    let flag = 0x70_u8;
    let pkt_size = 8_usize;
    let frame_size = 20_usize; // 3 packets: 8, 8, 4

    let pkts = vec![
        vec![0_u8; 5],                                     // too short
        make_stream_pkt(*b"XX", 0x71, 0, 10, &[1; 8]),     // bad magic
        make_stream_pkt(*b"RB", 0x72, 1, 10, &[2; 8]),     // MOF before sync
        make_stream_pkt(*b"RB", 0x71, 254, 100, &[10; 8]), // SOF sync (seq wraps!)
        make_stream_pkt(*b"RB", 0x72, 255, 100, &[11; 8]), // MOF
        make_stream_pkt(*b"RB", 0x75, 0, 100, &[12; 4]),   // EOF -> complete frame 1
        make_stream_pkt(*b"RB", 0x71, 1, 200, &[20; 8]),   // Frame 2 SOF
        make_stream_pkt(*b"RB", 0x71, 4, 300, &[30; 8]),   // Lost 2 pkts across boundary
        make_stream_pkt(*b"RB", 0x72, 5, 300, &[31; 8]),   // Frame 3 MOF
        make_stream_pkt(*b"RB", 0x75, 6, 300, &[32; 4]),   // Frame 3 EOF
        make_stream_pkt(*b"RB", 0x71, 13, 400, &[40; 8]),  // Lost 6 pkts -> resync (SOF dropped!)
        make_stream_pkt(*b"RB", 0x71, 14, 500, &[50; 8]),  // Resync SOF
    ];

    let (c_steps, c_raw_buf) = oracle.stream_process(flag, false, pkt_size, frame_size, &pkts)?;

    let mut asm = PacketAssembler::new(flag, pkt_size, frame_size, false);
    let mut r_raw_buf = vec![0_u8; frame_size];

    for (idx, pkt) in pkts.iter().enumerate() {
        let done = asm.process_packet(pkt, &mut r_raw_buf);
        let r_got = done.map_or(0_usize, |c| c.bytes);
        let (c_got, c_synced, _c_pkt_num, c_lost, c_frames, c_ts) = c_steps[idx];
        assert_eq!(r_got, c_got as usize, "step {idx} got_frame_size mismatch");
        assert_eq!(asm.is_synced(), c_synced, "step {idx} synced mismatch");
        assert_eq!(asm.lost_packets(), c_lost, "step {idx} lost_pkts mismatch");
        assert_eq!(
            asm.valid_frames(),
            c_frames,
            "step {idx} valid_frames mismatch"
        );
        assert_eq!(
            asm.last_completed_timestamp(),
            c_ts,
            "step {idx} timestamp mismatch"
        );
    }

    assert_eq!(r_raw_buf, c_raw_buf);
    Ok(())
}
