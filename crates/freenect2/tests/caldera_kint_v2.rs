use std::fs;
use std::path::{Path, PathBuf};

use freenect2::calibration::{DEPTH_CAMERA_PARAMS_RESPONSE_SIZE, parse_ir_camera_params};
use freenect2::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH, IrCameraParams};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const V2_CLIP_METAS: [&str; 5] = [
    "v2_canyon_depth_5f.cdump.meta.json",
    "v2_charuco_rgb_5f.cdump.meta.json",
    "v2_flat_depth_5f.cdump.meta.json",
    "v2_hands_moving_rgb_5f.cdump.meta.json",
    "v2_static_flat_rgb_5f.cdump.meta.json",
];

fn clips_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest
        .parent()
        .and_then(Path::parent)
        .ok_or("failed to locate workspace root")?;
    Ok(root.join("testdata/caldera_kint/clips"))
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
    let val_f32 = val_f64 as f32;
    assert_eq!(
        f64::from(val_f32).to_bits(),
        val_f64.to_bits(),
        "JSON field {key} ({val_f64}) is not an exact IEEE-754 f32"
    );
    Ok(val_f32)
}

fn encode_depth_camera_params_wire(ir: &IrCameraParams) -> [u8; DEPTH_CAMERA_PARAMS_RESPONSE_SIZE] {
    let mut wire = [0_u8; DEPTH_CAMERA_PARAMS_RESPONSE_SIZE];
    // Wire layout from response.h: fx, fy, unknown0, cx, cy, k1, k2, p1, p2, k3, unknown1[13]
    let slots: [f32; 10] = [
        ir.fx, ir.fy, 0.0, ir.cx, ir.cy, ir.k1, ir.k2, ir.p1, ir.p2, ir.k3,
    ];
    for (idx, v) in slots.iter().enumerate() {
        wire[idx * 4..(idx + 1) * 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    wire
}

#[test]
fn v2_cdump_meta_ir_intrinsics_match_ir_camera_params() -> TestResult {
    let dir = clips_dir()?;
    if !dir.join(V2_CLIP_METAS[0]).exists() {
        eprintln!(
            "SKIP v2_cdump_meta_ir_intrinsics_match_ir_camera_params: {} not found",
            dir.display()
        );
        return Ok(());
    }

    for name in V2_CLIP_METAS {
        let json = fs::read_to_string(dir.join(name))?;
        let width: usize = json_field_str(&json, "width")?.parse()?;
        let height: usize = json_field_str(&json, "height")?.parse()?;
        assert_eq!(width, DEPTH_WIDTH, "{name} width");
        assert_eq!(height, DEPTH_HEIGHT, "{name} height");

        let ir_block_start = json
            .find("\"ir_intrinsics\"")
            .ok_or_else(|| format!("{name} missing ir_intrinsics"))?;
        let ir_json = &json[ir_block_start..];
        assert_eq!(json_field_str(ir_json, "valid")?, "true", "{name} valid");

        let expected = IrCameraParams {
            fx: json_f32(ir_json, "fx")?,
            fy: json_f32(ir_json, "fy")?,
            cx: json_f32(ir_json, "cx")?,
            cy: json_f32(ir_json, "cy")?,
            k1: json_f32(ir_json, "k1")?,
            k2: json_f32(ir_json, "k2")?,
            k3: json_f32(ir_json, "k3")?,
            p1: json_f32(ir_json, "p1")?,
            p2: json_f32(ir_json, "p2")?,
        };

        assert!(expected.fx > 300.0 && expected.fy > 300.0);
        assert!(expected.cx > 200.0 && expected.cy > 150.0);
        assert_ne!(expected.k1.to_bits(), 0);
        assert_ne!(expected.k2.to_bits(), 0);
        assert_ne!(expected.k3.to_bits(), 0);

        let wire = encode_depth_camera_params_wire(&expected);
        let parsed = parse_ir_camera_params(&wire)?;
        assert_eq!(parsed.fx.to_bits(), expected.fx.to_bits(), "{name} fx");
        assert_eq!(parsed.fy.to_bits(), expected.fy.to_bits(), "{name} fy");
        assert_eq!(parsed.cx.to_bits(), expected.cx.to_bits(), "{name} cx");
        assert_eq!(parsed.cy.to_bits(), expected.cy.to_bits(), "{name} cy");
        assert_eq!(parsed.k1.to_bits(), expected.k1.to_bits(), "{name} k1");
        assert_eq!(parsed.k2.to_bits(), expected.k2.to_bits(), "{name} k2");
        assert_eq!(parsed.k3.to_bits(), expected.k3.to_bits(), "{name} k3");
        assert_eq!(parsed.p1.to_bits(), expected.p1.to_bits(), "{name} p1");
        assert_eq!(parsed.p2.to_bits(), expected.p2.to_bits(), "{name} p2");
    }

    let sample_depth_path = dir.join("sample_frames/v2_frame0_depth_512x424_u16le.bin");
    if !sample_depth_path.exists() {
        eprintln!(
            "SKIP caldera_kint_v2 sample depth size check: {} not found",
            sample_depth_path.display()
        );
        return Ok(());
    }
    let meta = fs::metadata(sample_depth_path)?;
    assert_eq!(usize::try_from(meta.len())?, DEPTH_PIXELS * 2);
    Ok(())
}
