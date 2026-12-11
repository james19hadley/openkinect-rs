#![forbid(unsafe_code)]

use crate::error::{Freenect2Error, ProtocolError};
use crate::protocol::LeReader;
use crate::types::{
    ColorCameraParams, DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams,
    RGB_COEFF_TABLE1_LEN, RGB_COEFF_TABLE2_LEN,
};

/// Minimum wire byte length of `DepthCameraParamsResponse` (`23 * 4 = 92` bytes).
pub const DEPTH_CAMERA_PARAMS_RESPONSE_SIZE: usize = 92;

/// Minimum wire byte length of packed `RgbCameraParamsResponse` (`1 + (25 + 2576 + 644) * 4 = 12_981` bytes).
pub const RGB_CAMERA_PARAMS_RESPONSE_SIZE: usize =
    1 + (25 + RGB_COEFF_TABLE1_LEN + RGB_COEFF_TABLE2_LEN) * 4;

/// Fixed 32-byte header size at the start of `P0TablesResponse` (`8 * u32`).
pub const P0_TABLES_HEADER_SIZE: usize = 32;

/// Minimum wire byte length of `P0TablesResponse` (`32 + 3 * (2 + 512*424*2 + 2) = 1_302_572` bytes).
pub const P0_TABLES_RESPONSE_SIZE: usize = P0_TABLES_HEADER_SIZE + 3 * (2 + DEPTH_PIXELS * 2 + 2);

/// Parsed `DepthCameraParamsResponse` (`response.h:260-297`).
///
/// Preserves all wire fields including `unknown0` and `unknown1[13]` and handles the wire-order
/// difference where `p1, p2` precede `k3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthCameraParamsResponse {
    /// Focal length X (pixels).
    pub fx: f32,
    /// Focal length Y (pixels).
    pub fy: f32,
    /// Unknown float (`unknown0`, typically `0.0`).
    pub unknown0: f32,
    /// Principal point X (pixels).
    pub cx: f32,
    /// Principal point Y (pixels).
    pub cy: f32,
    /// Radial distortion 1st-order `k1`.
    pub k1: f32,
    /// Radial distortion 2nd-order `k2`.
    pub k2: f32,
    /// Tangential distortion `p1`.
    pub p1: f32,
    /// Tangential distortion `p2`.
    pub p2: f32,
    /// Radial distortion 3rd-order `k3`.
    pub k3: f32,
    /// Trailing 13 unknown floats (`unknown1[13]`).
    pub unknown1: [f32; 13],
}

impl DepthCameraParamsResponse {
    /// Minimum wire byte length (`92`).
    pub const SIZE: usize = DEPTH_CAMERA_PARAMS_RESPONSE_SIZE;

    /// Parse a little-endian `DepthCameraParamsResponse` from `buf` (`len >= 92`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    /// `buf.len() < 92`.
    pub fn parse(buf: &[u8]) -> Result<Self, Freenect2Error> {
        if buf.len() < Self::SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: Self::SIZE,
                actual: buf.len(),
            }
            .into());
        }

        let mut reader = LeReader::new(buf);
        Ok(Self {
            fx: reader.read_f32()?,
            fy: reader.read_f32()?,
            unknown0: reader.read_f32()?,
            cx: reader.read_f32()?,
            cy: reader.read_f32()?,
            k1: reader.read_f32()?,
            k2: reader.read_f32()?,
            p1: reader.read_f32()?,
            p2: reader.read_f32()?,
            k3: reader.read_f32()?,
            unknown1: reader.read_f32_array::<13>()?,
        })
    }

    /// Convert into [`IrCameraParams`] matching `DepthCameraParamsResponse::toIrCameraParams()`.
    #[must_use]
    pub const fn to_ir_camera_params(&self) -> IrCameraParams {
        IrCameraParams {
            fx: self.fx,
            fy: self.fy,
            cx: self.cx,
            cy: self.cy,
            k1: self.k1,
            k2: self.k2,
            k3: self.k3,
            p1: self.p1,
            p2: self.p2,
        }
    }
}

/// Parse [`IrCameraParams`] directly from a `DepthCameraParamsResponse` payload (`len >= 92`).
///
/// Performs zero heap allocations.
///
/// # Errors
///
/// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
/// `buf.len() < 92`.
pub fn parse_ir_camera_params(buf: &[u8]) -> Result<IrCameraParams, Freenect2Error> {
    Ok(DepthCameraParamsResponse::parse(buf)?.to_ir_camera_params())
}

fn parse_color_camera_params_from_reader(
    reader: &mut LeReader<'_>,
) -> Result<(u8, ColorCameraParams), ProtocolError> {
    let table_id = reader.read_u8()?;
    let color_f = reader.read_f32()?;
    let principal_x = reader.read_f32()?;
    let principal_y = reader.read_f32()?;
    let shift_d = reader.read_f32()?;
    let shift_m = reader.read_f32()?;

    let params = ColorCameraParams {
        fx: color_f,
        fy: color_f,
        cx: principal_x,
        cy: principal_y,
        shift_d,
        shift_m,
        mx_x3y0: reader.read_f32()?,
        mx_x0y3: reader.read_f32()?,
        mx_x2y1: reader.read_f32()?,
        mx_x1y2: reader.read_f32()?,
        mx_x2y0: reader.read_f32()?,
        mx_x0y2: reader.read_f32()?,
        mx_x1y1: reader.read_f32()?,
        mx_x1y0: reader.read_f32()?,
        mx_x0y1: reader.read_f32()?,
        mx_x0y0: reader.read_f32()?,
        my_x3y0: reader.read_f32()?,
        my_x0y3: reader.read_f32()?,
        my_x2y1: reader.read_f32()?,
        my_x1y2: reader.read_f32()?,
        my_x2y0: reader.read_f32()?,
        my_x0y2: reader.read_f32()?,
        my_x1y1: reader.read_f32()?,
        my_x1y0: reader.read_f32()?,
        my_x0y1: reader.read_f32()?,
        my_x0y0: reader.read_f32()?,
    };
    Ok((table_id, params))
}

/// Parse [`ColorCameraParams`] from a packed `RgbCameraParamsResponse` payload (`len >= 12_981`).
///
/// Performs zero heap allocations while validating the full packed `RgbCameraParamsResponse`
/// length required by `ReadRgbCameraParametersCommand`.
///
/// # Errors
///
/// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
/// `buf.len() < 12_981`.
pub fn parse_color_camera_params(buf: &[u8]) -> Result<ColorCameraParams, Freenect2Error> {
    if buf.len() < RGB_CAMERA_PARAMS_RESPONSE_SIZE {
        return Err(ProtocolError::PacketTooShort {
            min: RGB_CAMERA_PARAMS_RESPONSE_SIZE,
            actual: buf.len(),
        }
        .into());
    }
    let mut reader = LeReader::new(buf);
    let (_table_id, params) = parse_color_camera_params_from_reader(&mut reader)?;
    Ok(params)
}

/// Full parsed `RgbCameraParamsResponse` (`response.h:176-256`).
///
/// Decodes the 1-byte-aligned packed wire layout via explicit `from_le_bytes` reads without
/// `#[repr(C, packed)]` pointer casts.
#[derive(Debug, Clone, PartialEq)]
pub struct RgbCameraParamsResponse {
    /// Table identifier byte (`table_id`, typically `1`).
    pub table_id: u8,
    /// Color intrinsics and depth-to-color mapping polynomial coefficients.
    pub params: ColorCameraParams,
    table1: Box<[f32]>,
    table2: Box<[f32]>,
}

impl RgbCameraParamsResponse {
    /// Minimum wire byte length (`12_981`).
    pub const SIZE: usize = RGB_CAMERA_PARAMS_RESPONSE_SIZE;

    /// Parse all fields and auxiliary tables (`table1`, `table2`) from `buf` (`len >= 12_981`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    /// `buf.len() < 12_981`.
    pub fn parse(buf: &[u8]) -> Result<Self, Freenect2Error> {
        let mut table1 = vec![0.0_f32; RGB_COEFF_TABLE1_LEN].into_boxed_slice();
        let mut table2 = vec![0.0_f32; RGB_COEFF_TABLE2_LEN].into_boxed_slice();
        let (table_id, params) = Self::parse_into(buf, &mut table1, &mut table2)?;
        Ok(Self {
            table_id,
            params,
            table1,
            table2,
        })
    }

    /// Parse `RgbCameraParamsResponse` into caller-provided `table1_out` (`28 * 23 * 4`) and
    /// `table2_out` (`28 * 23`) slices without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if either output slice has the wrong
    /// length, or [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    /// `buf.len() < 12_981`.
    pub fn parse_into(
        buf: &[u8],
        table1_out: &mut [f32],
        table2_out: &mut [f32],
    ) -> Result<(u8, ColorCameraParams), Freenect2Error> {
        if table1_out.len() != RGB_COEFF_TABLE1_LEN {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: RGB_COEFF_TABLE1_LEN,
                actual: table1_out.len(),
            });
        }
        if table2_out.len() != RGB_COEFF_TABLE2_LEN {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: RGB_COEFF_TABLE2_LEN,
                actual: table2_out.len(),
            });
        }
        if buf.len() < Self::SIZE {
            return Err(ProtocolError::PacketTooShort {
                min: Self::SIZE,
                actual: buf.len(),
            }
            .into());
        }

        let mut reader = LeReader::new(buf);
        let (table_id, params) = parse_color_camera_params_from_reader(&mut reader)?;
        reader.read_f32_into(table1_out)?;
        reader.read_f32_into(table2_out)?;
        Ok((table_id, params))
    }

    /// Convert into [`ColorCameraParams`] matching `RgbCameraParamsResponse::toColorCameraParams()`.
    #[must_use]
    pub const fn to_color_camera_params(&self) -> ColorCameraParams {
        self.params
    }

    /// Auxiliary table 1 (`28 * 23 * 4 = 2_576` floats).
    #[must_use]
    pub fn table1(&self) -> &[f32] {
        &self.table1
    }

    /// Auxiliary table 2 (`28 * 23 = 644` floats).
    #[must_use]
    pub fn table2(&self) -> &[f32] {
        &self.table2
    }
}

/// Header and guard words from `P0TablesResponse` (`response.h:300-324`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct P0TablesHeader {
    /// Declared header size word (`headersize`).
    pub header_size: u32,
    /// Unknown header word 1 (`unknown1`).
    pub unknown1: u32,
    /// Unknown header word 2 (`unknown2`).
    pub unknown2: u32,
    /// Declared table size word (`tablesize`).
    pub table_size: u32,
    /// Unknown header word 3 (`unknown3`).
    pub unknown3: u32,
    /// Unknown header word 4 (`unknown4`).
    pub unknown4: u32,
    /// Unknown header word 5 (`unknown5`).
    pub unknown5: u32,
    /// Unknown header word 6 (`unknown6`).
    pub unknown6: u32,
    /// Leading guard word before `p0table0` (`unknown7`).
    pub unknown7: u16,
    /// Trailing guard word after `p0table0` (`unknown8`).
    pub unknown8: u16,
    /// Leading guard word before `p0table1` (`unknown9`).
    pub unknown9: u16,
    /// Trailing guard word after `p0table1` (`unknownA`).
    pub unknown_a: u16,
    /// Leading guard word before `p0table2` (`unknownB`).
    pub unknown_b: u16,
    /// Trailing guard word after `p0table2` (`unknownC`).
    pub unknown_c: u16,
    /// Number of trailing bytes (`unknownD[]`) past the fixed 1,302,572-byte structure.
    pub trailing_bytes: usize,
}

fn read_p0_table(
    reader: &mut LeReader<'_>,
    out: &mut [u16],
    flip_rows: bool,
) -> Result<(u16, u16), ProtocolError> {
    let pre = reader.read_u16()?;
    if flip_rows {
        let bytes = reader.take(DEPTH_PIXELS * 2)?;
        for src_y in 0..DEPTH_HEIGHT {
            let dst_y = DEPTH_HEIGHT - 1 - src_y;
            let src_row = &bytes[src_y * DEPTH_WIDTH * 2..(src_y + 1) * DEPTH_WIDTH * 2];
            let (src_chunks, _) = src_row.as_chunks::<2>();
            let dst_row = &mut out[dst_y * DEPTH_WIDTH..(dst_y + 1) * DEPTH_WIDTH];
            for (dst, chunk) in dst_row.iter_mut().zip(src_chunks) {
                *dst = u16::from_le_bytes(*chunk);
            }
        }
    } else {
        reader.read_u16_into(out)?;
    }
    let post = reader.read_u16()?;
    Ok((pre, post))
}

/// Parse `P0TablesResponse` (`buf.len() >= 1_302_572`) directly into caller-provided `512 * 424`
/// slices `out0`, `out1`, `out2` without heap allocation.
///
/// When `flip_rows` is `true`, rows are reversed vertically (`y <-> 423 - y`), matching
/// `CpuDepthPacketProcessor::loadP0TablesFromCommandResponse` (`flipHorizontal` in
/// `cpu_depth_packet_processor.cpp`). When `false`, rows remain in raw wire order.
///
/// # Errors
///
/// Returns [`Freenect2Error::InvalidBufferLength`] if any output slice does not have length
/// `512 * 424` (`217_088`), or [`Freenect2Error::Protocol`] with
/// [`ProtocolError::PacketTooShort`] if `buf.len() < 1_302_572`.
pub fn parse_p0_tables_into(
    buf: &[u8],
    out0: &mut [u16],
    out1: &mut [u16],
    out2: &mut [u16],
    flip_rows: bool,
) -> Result<P0TablesHeader, Freenect2Error> {
    for slice_len in [out0.len(), out1.len(), out2.len()] {
        if slice_len != DEPTH_PIXELS {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: slice_len,
            });
        }
    }
    if buf.len() < P0_TABLES_RESPONSE_SIZE {
        return Err(ProtocolError::PacketTooShort {
            min: P0_TABLES_RESPONSE_SIZE,
            actual: buf.len(),
        }
        .into());
    }

    let mut reader = LeReader::new(buf);
    let header_size = reader.read_u32()?;
    let unknown1 = reader.read_u32()?;
    let unknown2 = reader.read_u32()?;
    let table_size = reader.read_u32()?;
    let unknown3 = reader.read_u32()?;
    let unknown4 = reader.read_u32()?;
    let unknown5 = reader.read_u32()?;
    let unknown6 = reader.read_u32()?;

    let (unknown7, unknown8) = read_p0_table(&mut reader, out0, flip_rows)?;
    let (unknown9, unknown_a) = read_p0_table(&mut reader, out1, flip_rows)?;
    let (unknown_b, unknown_c) = read_p0_table(&mut reader, out2, flip_rows)?;

    Ok(P0TablesHeader {
        header_size,
        unknown1,
        unknown2,
        table_size,
        unknown3,
        unknown4,
        unknown5,
        unknown6,
        unknown7,
        unknown8,
        unknown9,
        unknown_a,
        unknown_b,
        unknown_c,
        trailing_bytes: reader.remaining_len(),
    })
}

/// Decoded `P0` phase-offset calibration tables (`512x424` × 3 `u16` tables).
///
/// Heap-backed to avoid putting 1.24 MiB by value on the thread stack, while allowing zero-allocation
/// reloads via [`P0Tables::load_from_command_response`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P0Tables {
    header: P0TablesHeader,
    table0: Box<[u16]>,
    table1: Box<[u16]>,
    table2: Box<[u16]>,
}

impl P0Tables {
    /// Allocate a zero-initialized `P0Tables` container ready for [`Self::load_from_command_response`].
    #[must_use]
    pub fn allocated() -> Self {
        Self {
            header: P0TablesHeader::default(),
            table0: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            table1: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
            table2: vec![0_u16; DEPTH_PIXELS].into_boxed_slice(),
        }
    }

    /// Parse `P0TablesResponse` and vertically flip rows (`y <-> 423 - y`), matching
    /// `CpuDepthPacketProcessor::loadP0TablesFromCommandResponse`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    /// `buf.len() < 1_302_572`.
    pub fn from_command_response(buf: &[u8]) -> Result<Self, Freenect2Error> {
        let mut tables = Self::allocated();
        tables.load_from_command_response(buf)?;
        Ok(tables)
    }

    /// Parse `P0TablesResponse` in raw wire row order (unflipped).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    /// `buf.len() < 1_302_572`.
    pub fn from_command_response_raw(buf: &[u8]) -> Result<Self, Freenect2Error> {
        let mut tables = Self::allocated();
        tables.load_from_command_response_raw(buf)?;
        Ok(tables)
    }

    /// Reload `P0TablesResponse` in place with vertical row flip (`y <-> 423 - y`), performing zero
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    /// `buf.len() < 1_302_572`.
    pub fn load_from_command_response(&mut self, buf: &[u8]) -> Result<(), Freenect2Error> {
        self.header = parse_p0_tables_into(
            buf,
            &mut self.table0,
            &mut self.table1,
            &mut self.table2,
            true,
        )?;
        Ok(())
    }

    /// Reload `P0TablesResponse` in place in raw wire row order, performing zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if
    /// `buf.len() < 1_302_572`.
    pub fn load_from_command_response_raw(&mut self, buf: &[u8]) -> Result<(), Freenect2Error> {
        self.header = parse_p0_tables_into(
            buf,
            &mut self.table0,
            &mut self.table1,
            &mut self.table2,
            false,
        )?;
        Ok(())
    }

    /// Parsed header and guard words from `P0TablesResponse`.
    #[must_use]
    pub const fn header(&self) -> &P0TablesHeader {
        &self.header
    }

    /// First `P0` table (`512 * 424` elements).
    #[must_use]
    pub fn p0table0(&self) -> &[u16] {
        &self.table0
    }

    /// Second `P0` table (`512 * 424` elements).
    #[must_use]
    pub fn p0table1(&self) -> &[u16] {
        &self.table1
    }

    /// Third `P0` table (`512 * 424` elements).
    #[must_use]
    pub fn p0table2(&self) -> &[u16] {
        &self.table2
    }

    /// All three `P0` tables as `[p0table0, p0table1, p0table2]`.
    #[must_use]
    pub fn tables(&self) -> [&[u16]; 3] {
        [&self.table0, &self.table1, &self.table2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn depth_camera_params_wire_order_and_short_buffer() -> TestResult {
        let mut buf = vec![0_u8; DEPTH_CAMERA_PARAMS_RESPONSE_SIZE];
        let vals: [f32; 23] = [
            365.7293_f32,
            365.7293,
            -0.0,
            257.6038,
            206.867,
            0.086_768_14,
            -0.267_656_4,
            0.00125,     // p1 (at wire index 7!)
            -0.0025,     // p2 (at wire index 8!)
            0.101_132_5, // k3 (at wire index 9!)
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
        ];
        for (i, v) in vals.iter().enumerate() {
            buf[i * 4..(i + 1) * 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }

        let resp = DepthCameraParamsResponse::parse(&buf)?;
        assert_eq!(resp.unknown0.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(resp.unknown1[12].to_bits(), 13.0_f32.to_bits());
        let ir = resp.to_ir_camera_params();
        assert_eq!(ir.p1.to_bits(), 0.00125_f32.to_bits());
        assert_eq!(ir.p2.to_bits(), (-0.0025_f32).to_bits());
        assert_eq!(ir.k3.to_bits(), 0.101_132_5_f32.to_bits());
        assert_eq!(parse_ir_camera_params(&buf)?, ir);

        assert_eq!(
            DepthCameraParamsResponse::parse(&buf[..91]),
            Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
                min: 92,
                actual: 91
            }))
        );
        Ok(())
    }

    #[test]
    fn rgb_camera_params_unaligned_and_short_buffer() -> TestResult {
        let mut buf = vec![0_u8; RGB_CAMERA_PARAMS_RESPONSE_SIZE + 8];
        buf[0] = 1;
        for idx in 0..(25 + RGB_COEFF_TABLE1_LEN + RGB_COEFF_TABLE2_LEN) {
            let v = f32::from(u16::try_from(idx)?) * 0.25 + 1.0;
            let start = 1 + idx * 4;
            buf[start..start + 4].copy_from_slice(&v.to_le_bytes());
        }

        let full = RgbCameraParamsResponse::parse(&buf)?;
        assert_eq!(full.table_id, 1);
        assert_eq!(full.params.fx.to_bits(), 1.0_f32.to_bits());
        assert_eq!(full.params.fy.to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            full.params.my_x0y0.to_bits(),
            (24.0 * 0.25 + 1.0_f32).to_bits()
        );
        assert_eq!(full.table1().len(), RGB_COEFF_TABLE1_LEN);
        assert_eq!(full.table2().len(), RGB_COEFF_TABLE2_LEN);
        assert_eq!(
            parse_color_camera_params(&buf)?,
            full.to_color_camera_params()
        );

        assert_eq!(
            RgbCameraParamsResponse::parse(&buf[..RGB_CAMERA_PARAMS_RESPONSE_SIZE - 1]),
            Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
                min: RGB_CAMERA_PARAMS_RESPONSE_SIZE,
                actual: RGB_CAMERA_PARAMS_RESPONSE_SIZE - 1
            }))
        );

        let mut t1 = vec![0.0_f32; RGB_COEFF_TABLE1_LEN - 1];
        let mut t2 = vec![0.0_f32; RGB_COEFF_TABLE2_LEN];
        assert_eq!(
            RgbCameraParamsResponse::parse_into(&buf, &mut t1, &mut t2),
            Err(Freenect2Error::InvalidBufferLength {
                expected: RGB_COEFF_TABLE1_LEN,
                actual: RGB_COEFF_TABLE1_LEN - 1
            })
        );
        Ok(())
    }

    #[test]
    fn p0_tables_vertical_flip_and_negative_cases() -> TestResult {
        let mut buf = vec![0_u8; P0_TABLES_RESPONSE_SIZE + 5];
        buf[0..4].copy_from_slice(&8_u32.to_le_bytes());
        buf[12..16].copy_from_slice(&u32::try_from(DEPTH_PIXELS * 2)?.to_le_bytes());

        // Set table 0 row 0 to 0x1111 and row 423 to 0x2222
        let t0_start = P0_TABLES_HEADER_SIZE + 2;
        for x in 0..DEPTH_WIDTH {
            let off_top = t0_start + x * 2;
            let off_bot = t0_start + ((DEPTH_HEIGHT - 1) * DEPTH_WIDTH + x) * 2;
            buf[off_top..off_top + 2].copy_from_slice(&0x1111_u16.to_le_bytes());
            buf[off_bot..off_bot + 2].copy_from_slice(&0x2222_u16.to_le_bytes());
        }

        let flipped = P0Tables::from_command_response(&buf)?;
        assert_eq!(flipped.header().header_size, 8);
        assert_eq!(flipped.header().trailing_bytes, 5);
        assert_eq!(flipped.p0table0()[0], 0x2222);
        assert_eq!(flipped.p0table0()[(DEPTH_HEIGHT - 1) * DEPTH_WIDTH], 0x1111);

        let raw = P0Tables::from_command_response_raw(&buf)?;
        assert_eq!(raw.p0table0()[0], 0x1111);
        assert_eq!(raw.p0table0()[(DEPTH_HEIGHT - 1) * DEPTH_WIDTH], 0x2222);

        assert_eq!(
            P0Tables::from_command_response(&buf[..P0_TABLES_RESPONSE_SIZE - 1]),
            Err(Freenect2Error::Protocol(ProtocolError::PacketTooShort {
                min: P0_TABLES_RESPONSE_SIZE,
                actual: P0_TABLES_RESPONSE_SIZE - 1
            }))
        );
        Ok(())
    }
}
