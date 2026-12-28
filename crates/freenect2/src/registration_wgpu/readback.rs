#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::error::Freenect2Error;
use crate::tof_wgpu::{FRAME_F32_BYTES, MAP_ERR, MAP_OK, MAP_PENDING, copy_le_f32_slice};
use crate::types::DEPTH_PIXELS;

use super::WgpuRegistration;
use super::buffers::{BIGDEPTH_F32_BYTES, copy_le_i32_slice};

impl WgpuRegistration {
    pub(super) fn encode_readback_copies(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ir_src: Option<&wgpu::Buffer>,
        need_cdm: bool,
        need_bigdepth: bool,
    ) {
        encoder.copy_buffer_to_buffer(
            &self.bufs.undistorted_out,
            0,
            &self.bufs.out_staging,
            0,
            FRAME_F32_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.bufs.registered_out,
            0,
            &self.bufs.out_staging,
            FRAME_F32_BYTES,
            FRAME_F32_BYTES,
        );
        let mut next_offset = FRAME_F32_BYTES * 2;
        if need_cdm {
            encoder.copy_buffer_to_buffer(
                &self.bufs.color_depth_map_out,
                0,
                &self.bufs.out_staging,
                next_offset,
                FRAME_F32_BYTES,
            );
            next_offset += FRAME_F32_BYTES;
        }
        if let Some(ir_buf) = ir_src {
            encoder.copy_buffer_to_buffer(
                ir_buf,
                0,
                &self.bufs.out_staging,
                next_offset,
                FRAME_F32_BYTES,
            );
        }
        if need_bigdepth {
            encoder.copy_buffer_to_buffer(
                &self.bufs.bigdepth_out,
                0,
                &self.bufs.bigdepth_staging,
                0,
                BIGDEPTH_F32_BYTES,
            );
        }
    }

    pub(super) fn readback_single_f32_from(
        &self,
        buf: &wgpu::Buffer,
        submission: Option<wgpu::SubmissionIndex>,
        dst: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.out_map_status.store(MAP_PENDING, Ordering::Release);
        let flag = Arc::clone(&self.out_map_status);
        let slice = buf.slice(..FRAME_F32_BYTES);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            flag.store(
                if res.is_ok() { MAP_OK } else { MAP_ERR },
                Ordering::Release,
            );
        });

        if let Err(err) = self.poll_flags(submission, &[Some(&*self.out_map_status)]) {
            buf.unmap();
            return Err(err);
        }

        let copy_res = (|| -> Result<(), Freenect2Error> {
            let view = slice.get_mapped_range().map_err(|e| {
                Freenect2Error::GpuExecution(format!("reg undistort mapped range: {e}"))
            })?;
            copy_le_f32_slice(&view, dst);
            Ok(())
        })();
        buf.unmap();
        copy_res
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn readback_apply_outputs(
        &self,
        submission: Option<wgpu::SubmissionIndex>,
        pkt_remap_flag: Option<&AtomicU8>,
        ir_out: Option<&mut [f32]>,
        undistorted: &mut [f32],
        registered_bgrx: &mut [u8],
        bigdepth: Option<&mut [f32]>,
        color_depth_map: Option<&mut [i32]>,
    ) -> Result<(), Freenect2Error> {
        let slot_count = 2 + u64::from(color_depth_map.is_some()) + u64::from(ir_out.is_some());
        let out_bytes = FRAME_F32_BYTES * slot_count;

        self.out_map_status.store(MAP_PENDING, Ordering::Release);
        let out_flag = Arc::clone(&self.out_map_status);
        let out_slice = self.bufs.out_staging.slice(..out_bytes);
        out_slice.map_async(wgpu::MapMode::Read, move |res| {
            out_flag.store(
                if res.is_ok() { MAP_OK } else { MAP_ERR },
                Ordering::Release,
            );
        });

        let bd_flag_ref = if bigdepth.is_some() {
            self.bigdepth_map_status
                .store(MAP_PENDING, Ordering::Release);
            let bd_flag = Arc::clone(&self.bigdepth_map_status);
            self.bufs
                .bigdepth_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    bd_flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                });
            Some(&*self.bigdepth_map_status)
        } else {
            None
        };

        let poll_res = self.poll_flags(
            submission,
            &[Some(&*self.out_map_status), bd_flag_ref, pkt_remap_flag],
        );
        if let Err(err) = poll_res {
            self.bufs.out_staging.unmap();
            if bigdepth.is_some() {
                self.bufs.bigdepth_staging.unmap();
            }
            return Err(err);
        }

        let copy_res = (|| -> Result<(), Freenect2Error> {
            let stride = DEPTH_PIXELS * 4;
            let view = out_slice
                .get_mapped_range()
                .map_err(|e| Freenect2Error::GpuExecution(format!("reg out mapped range: {e}")))?;
            copy_le_f32_slice(&view[..stride], undistorted);
            registered_bgrx.copy_from_slice(&view[stride..stride * 2]);
            let mut offset = stride * 2;
            if let Some(cdm) = color_depth_map {
                copy_le_i32_slice(&view[offset..offset + stride], cdm);
                offset += stride;
            }
            if let Some(ir) = ir_out {
                copy_le_f32_slice(&view[offset..offset + stride], ir);
            }
            drop(view);

            if let Some(bd) = bigdepth {
                let bd_view = self
                    .bufs
                    .bigdepth_staging
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| {
                        Freenect2Error::GpuExecution(format!("reg bigdepth mapped range: {e}"))
                    })?;
                copy_le_f32_slice(&bd_view, bd);
            }
            Ok(())
        })();

        self.bufs.out_staging.unmap();
        if bd_flag_ref.is_some() {
            self.bufs.bigdepth_staging.unmap();
        }
        copy_res
    }

    pub(super) fn poll_flags(
        &self,
        submission: Option<wgpu::SubmissionIndex>,
        flags: &[Option<&AtomicU8>],
    ) -> Result<(), Freenect2Error> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            })
            .map_err(|e| Freenect2Error::GpuExecution(format!("wgpu device poll failed: {e}")))?;

        let any_pending = flags
            .iter()
            .flatten()
            .any(|f| f.load(Ordering::Acquire) == MAP_PENDING);
        if any_pending {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }

        for (idx, flag) in flags.iter().enumerate() {
            if let Some(f) = flag {
                let st = f.load(Ordering::Acquire);
                if st != MAP_OK {
                    return Err(Freenect2Error::GpuExecution(format!(
                        "reg buffer map failed (slot={idx}, status={st})"
                    )));
                }
            }
        }
        Ok(())
    }
}
