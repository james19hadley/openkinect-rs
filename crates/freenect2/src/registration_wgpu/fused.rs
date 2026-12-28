#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::error::Freenect2Error;
#[cfg(doc)]
use crate::registration::Registration;
use crate::registration::{BIGDEPTH_PIXELS, REGISTERED_FRAME_BYTES};
use crate::tof_wgpu::{
    FRAME_F32_BYTES, MAP_ERR, MAP_OK, MAP_PENDING, WgpuDepthPacketProcessor, copy_le_f32_slice,
};
use crate::types::{COLOR_FRAME_BYTES, DEPTH_PIXELS};

use super::WgpuRegistration;
use super::buffers::{
    DISPATCH_DEPTH, DISPATCH_DEPTH_X_32, DISPATCH_DEPTH_Y_8, check_buf_len, copy_le_i32_slice,
};

impl WgpuRegistration {
    fn verify_shared_tof(&self, tof: &WgpuDepthPacketProcessor) -> Result<(), Freenect2Error> {
        if self.device_token != Some(tof.device_token()) {
            return Err(Freenect2Error::GpuExecution(
                "WgpuRegistration must be created via WgpuRegistration::from_depth_processor(tof, ...) to fuse with tof"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Execute `ToF` depth processing and GPU depth undistortion in a **single fused GPU
    /// submission** with zero RGB upload and optional IR readback.
    ///
    /// `self` must have been created via [`Self::from_depth_processor`] from `tof`.
    ///
    /// # Errors
    ///
    /// Returns device-mismatch, calibration, packet-length, buffer-length, or GPU execution errors.
    #[allow(clippy::too_many_lines)]
    pub fn process_tof_and_undistort(
        &mut self,
        tof: &mut WgpuDepthPacketProcessor,
        raw_packet: &[u8],
        ir_out: Option<&mut [f32]>,
        undistorted_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.verify_shared_tof(tof)?;
        if let Some(ref ir) = ir_out {
            check_buf_len(DEPTH_PIXELS, ir.len())?;
        }
        check_buf_len(DEPTH_PIXELS, undistorted_out.len())?;

        let want_ir = ir_out.is_some();
        let use_mpb_direct =
            tof.use_mpb() && self.bufs.direct_out.is_some() && self.pipes.tof_direct.is_some();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tof-and-undistort-fused-encoder"),
            });
        tof.encode_frame_for_fused(&mut encoder, raw_packet, want_ir, use_mpb_direct)?;

        if use_mpb_direct
            && let (Some(direct_bufs), Some(tof_direct)) =
                (&self.bufs.direct_out, &self.pipes.tof_direct)
            && let Some(ref undist_mpb_bg) = tof_direct.undistort_direct_bg
        {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("reg-undistort-mpb-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.undistort_pipeline);
                pass.set_bind_group(0, undist_mpb_bg, &[]);
                pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);
            }

            let submission = self.queue.submit([encoder.finish()]);
            tof.queue_packet_remap(0);

            self.out_map_status.store(MAP_PENDING, Ordering::Release);
            let u_flag = Arc::clone(&self.out_map_status);
            let u_slice = direct_bufs.undistorted.slice(..);
            u_slice.map_async(wgpu::MapMode::Read, move |res| {
                u_flag.store(
                    if res.is_ok() { MAP_OK } else { MAP_ERR },
                    Ordering::Release,
                );
            });

            let has_direct_ir = want_ir && tof.direct_ir_buffer_slot0().is_some();
            if has_direct_ir && let Some(b) = tof.direct_ir_buffer_slot0() {
                self.ir_map_status.store(MAP_PENDING, Ordering::Release);
                let i_flag = Arc::clone(&self.ir_map_status);
                b.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                    i_flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                });
            }

            let poll_res = self.poll_flags(
                submission,
                &[
                    Some(&*self.out_map_status),
                    has_direct_ir.then_some(&*self.ir_map_status),
                    tof.packet_remap_status(0),
                ],
            );
            tof.finalize_packet_remap(0);
            if let Err(err) = poll_res {
                direct_bufs.undistorted.unmap();
                if has_direct_ir && let Some(b) = tof.direct_ir_buffer_slot0() {
                    b.unmap();
                }
                return Err(err);
            }

            let copy_res = (|| -> Result<(), Freenect2Error> {
                let u_view = u_slice.get_mapped_range().map_err(|e| {
                    Freenect2Error::GpuExecution(format!("tof+undistort direct range: {e}"))
                })?;
                copy_le_f32_slice(&u_view, undistorted_out);
                if has_direct_ir
                    && let (Some(ir), Some(ir_buf)) = (ir_out, tof.direct_ir_buffer_slot0())
                {
                    let i_view = ir_buf.slice(..).get_mapped_range().map_err(|e| {
                        Freenect2Error::GpuExecution(format!("tof+undistort IR direct range: {e}"))
                    })?;
                    copy_le_f32_slice(&i_view, ir);
                }
                Ok(())
            })();
            direct_bufs.undistorted.unmap();
            if has_direct_ir && let Some(b) = tof.direct_ir_buffer_slot0() {
                b.unmap();
            }
            return copy_res;
        }

        self.encode_undistort_from_depth_buffer(&mut encoder, tof.depth_buffer());

        encoder.copy_buffer_to_buffer(
            &self.bufs.undistorted_out,
            0,
            &self.bufs.out_staging,
            0,
            FRAME_F32_BYTES,
        );
        let map_bytes = if want_ir {
            encoder.copy_buffer_to_buffer(
                tof.ir_buffer(),
                0,
                &self.bufs.out_staging,
                FRAME_F32_BYTES,
                FRAME_F32_BYTES,
            );
            FRAME_F32_BYTES * 2
        } else {
            FRAME_F32_BYTES
        };

        let submission = self.queue.submit([encoder.finish()]);
        tof.queue_packet_remap(0);
        self.out_map_status.store(MAP_PENDING, Ordering::Release);
        let out_flag = Arc::clone(&self.out_map_status);
        let out_slice = self.bufs.out_staging.slice(..map_bytes);
        out_slice.map_async(wgpu::MapMode::Read, move |res| {
            out_flag.store(
                if res.is_ok() { MAP_OK } else { MAP_ERR },
                Ordering::Release,
            );
        });
        let poll_res = self.poll_flags(
            submission,
            &[Some(&*self.out_map_status), tof.packet_remap_status(0)],
        );
        tof.finalize_packet_remap(0);
        if let Err(err) = poll_res {
            self.bufs.out_staging.unmap();
            return Err(err);
        }

        let copy_res = (|| -> Result<(), Freenect2Error> {
            let stride = DEPTH_PIXELS * 4;
            let view = out_slice.get_mapped_range().map_err(|e| {
                Freenect2Error::GpuExecution(format!("tof+undistort mapped range: {e}"))
            })?;
            copy_le_f32_slice(&view[..stride], undistorted_out);
            if let Some(ir) = ir_out {
                copy_le_f32_slice(&view[stride..stride * 2], ir);
            }
            Ok(())
        })();
        self.bufs.out_staging.unmap();
        copy_res
    }

    /// Execute `ToF` depth processing, undistortion, and occlusion-filtered `color_depth_map`
    /// computation in a **single fused GPU submission** with **zero `8.29 MiB` RGB upload** and
    /// optional IR readback.
    ///
    /// Occluded pixels are masked to `-1` directly in `color_depth_map_out`, so passing the result
    /// and a CPU-decoded `1920x1080` `BGRX` or `RGBA` frame to
    /// [`Registration::gather_registered_rgb_from_cdm`] produces the exact occlusion-filtered
    /// registered color image without ever uploading RGB frames over `PCIe`.
    ///
    /// `self` must have been created via [`Self::from_depth_processor`] from `tof`.
    ///
    /// # Errors
    ///
    /// Returns device-mismatch, calibration, packet-length, buffer-length, or GPU execution errors.
    #[allow(clippy::too_many_lines)]
    pub fn process_tof_and_color_depth_map(
        &mut self,
        tof: &mut WgpuDepthPacketProcessor,
        raw_packet: &[u8],
        ir_out: Option<&mut [f32]>,
        undistorted_out: &mut [f32],
        color_depth_map_out: &mut [i32],
    ) -> Result<(), Freenect2Error> {
        self.verify_shared_tof(tof)?;
        if let Some(ref ir) = ir_out {
            check_buf_len(DEPTH_PIXELS, ir.len())?;
        }
        check_buf_len(DEPTH_PIXELS, undistorted_out.len())?;
        check_buf_len(DEPTH_PIXELS, color_depth_map_out.len())?;

        let want_ir = ir_out.is_some();
        let use_mpb_direct =
            tof.use_mpb() && self.bufs.direct_out.is_some() && self.pipes.direct_bgs.is_some();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tof-and-cdm-fused-encoder"),
            });
        tof.encode_frame_for_fused(&mut encoder, raw_packet, want_ir, use_mpb_direct)?;

        let project_bg = if let Some(ref direct) = self.pipes.tof_direct {
            &direct.project_bgs[1]
        } else {
            encoder.copy_buffer_to_buffer(
                tof.depth_buffer(),
                0,
                &self.bufs.depth_in,
                0,
                FRAME_F32_BYTES,
            );
            &self.pipes.project_bgs[1]
        };

        if use_mpb_direct
            && let (Some(direct_bufs), Some(direct_bgs)) =
                (&self.bufs.direct_out, &self.pipes.direct_bgs)
        {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("reg-cdm-mpb-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.clear_sparse_pipeline);
                pass.set_bind_group(0, &self.pipes.clear_sparse_bg, &[]);
                pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);

                pass.set_pipeline(&self.pipes.project_pipeline);
                pass.set_bind_group(0, project_bg, &[]);
                pass.dispatch_workgroups(DISPATCH_DEPTH_X_32, DISPATCH_DEPTH_Y_8, 1);

                pass.set_pipeline(&direct_bgs.mask_cdm_direct_pipeline);
                pass.set_bind_group(0, &direct_bgs.mask_cdm_direct_bg, &[]);
                pass.dispatch_workgroups(DISPATCH_DEPTH_X_32, DISPATCH_DEPTH_Y_8, 1);
            }

            let submission = self.queue.submit([encoder.finish()]);
            tof.queue_packet_remap(0);

            self.out_map_status.store(MAP_PENDING, Ordering::Release);
            let u_flag = Arc::clone(&self.out_map_status);
            let u_slice = direct_bufs.undistorted.slice(..);
            u_slice.map_async(wgpu::MapMode::Read, move |res| {
                u_flag.store(
                    if res.is_ok() { MAP_OK } else { MAP_ERR },
                    Ordering::Release,
                );
            });

            self.cdm_map_status.store(MAP_PENDING, Ordering::Release);
            let c_flag = Arc::clone(&self.cdm_map_status);
            let c_slice = direct_bufs.cdm.slice(..);
            c_slice.map_async(wgpu::MapMode::Read, move |res| {
                c_flag.store(
                    if res.is_ok() { MAP_OK } else { MAP_ERR },
                    Ordering::Release,
                );
            });

            let has_direct_ir = want_ir && tof.direct_ir_buffer_slot0().is_some();
            if has_direct_ir && let Some(b) = tof.direct_ir_buffer_slot0() {
                self.ir_map_status.store(MAP_PENDING, Ordering::Release);
                let i_flag = Arc::clone(&self.ir_map_status);
                b.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                    i_flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                });
            }

            let poll_res = self.poll_flags(
                submission,
                &[
                    Some(&*self.out_map_status),
                    Some(&*self.cdm_map_status),
                    has_direct_ir.then_some(&*self.ir_map_status),
                    tof.packet_remap_status(0),
                ],
            );
            tof.finalize_packet_remap(0);
            if let Err(err) = poll_res {
                direct_bufs.undistorted.unmap();
                direct_bufs.cdm.unmap();
                if has_direct_ir && let Some(b) = tof.direct_ir_buffer_slot0() {
                    b.unmap();
                }
                return Err(err);
            }

            let copy_res = (|| -> Result<(), Freenect2Error> {
                let u_view = u_slice.get_mapped_range().map_err(|e| {
                    Freenect2Error::GpuExecution(format!("tof+cdm direct undist range: {e}"))
                })?;
                copy_le_f32_slice(&u_view, undistorted_out);
                let c_view = c_slice.get_mapped_range().map_err(|e| {
                    Freenect2Error::GpuExecution(format!("tof+cdm direct cdm range: {e}"))
                })?;
                copy_le_i32_slice(&c_view, color_depth_map_out);
                if has_direct_ir
                    && let (Some(ir), Some(ir_buf)) = (ir_out, tof.direct_ir_buffer_slot0())
                {
                    let i_view = ir_buf.slice(..).get_mapped_range().map_err(|e| {
                        Freenect2Error::GpuExecution(format!("tof+cdm direct IR range: {e}"))
                    })?;
                    copy_le_f32_slice(&i_view, ir);
                }
                Ok(())
            })();
            direct_bufs.undistorted.unmap();
            direct_bufs.cdm.unmap();
            if has_direct_ir && let Some(b) = tof.direct_ir_buffer_slot0() {
                b.unmap();
            }
            return copy_res;
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reg-cdm-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.clear_sparse_pipeline);
            pass.set_bind_group(0, &self.pipes.clear_sparse_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH, 1, 1);

            pass.set_pipeline(&self.pipes.project_pipeline);
            pass.set_bind_group(0, project_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH_X_32, DISPATCH_DEPTH_Y_8, 1);

            pass.set_pipeline(&self.pipes.mask_cdm_pipeline);
            pass.set_bind_group(0, &self.pipes.mask_cdm_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_DEPTH_X_32, DISPATCH_DEPTH_Y_8, 1);
        }

        encoder.copy_buffer_to_buffer(
            &self.bufs.undistorted_out,
            0,
            &self.bufs.out_staging,
            0,
            FRAME_F32_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.bufs.color_depth_map_out,
            0,
            &self.bufs.out_staging,
            FRAME_F32_BYTES,
            FRAME_F32_BYTES,
        );
        let map_bytes = if want_ir {
            encoder.copy_buffer_to_buffer(
                tof.ir_buffer(),
                0,
                &self.bufs.out_staging,
                FRAME_F32_BYTES * 2,
                FRAME_F32_BYTES,
            );
            FRAME_F32_BYTES * 3
        } else {
            FRAME_F32_BYTES * 2
        };

        let submission = self.queue.submit([encoder.finish()]);
        tof.queue_packet_remap(0);
        self.out_map_status.store(MAP_PENDING, Ordering::Release);
        let out_flag = Arc::clone(&self.out_map_status);
        let out_slice = self.bufs.out_staging.slice(..map_bytes);
        out_slice.map_async(wgpu::MapMode::Read, move |res| {
            out_flag.store(
                if res.is_ok() { MAP_OK } else { MAP_ERR },
                Ordering::Release,
            );
        });
        let poll_res = self.poll_flags(
            submission,
            &[Some(&*self.out_map_status), tof.packet_remap_status(0)],
        );
        tof.finalize_packet_remap(0);
        if let Err(err) = poll_res {
            self.bufs.out_staging.unmap();
            return Err(err);
        }

        let copy_res = (|| -> Result<(), Freenect2Error> {
            let stride = DEPTH_PIXELS * 4;
            let view = out_slice
                .get_mapped_range()
                .map_err(|e| Freenect2Error::GpuExecution(format!("tof+cdm mapped range: {e}")))?;
            copy_le_f32_slice(&view[..stride], undistorted_out);
            copy_le_i32_slice(&view[stride..stride * 2], color_depth_map_out);
            if let Some(ir) = ir_out {
                copy_le_f32_slice(&view[stride * 2..stride * 3], ir);
            }
            Ok(())
        })();
        self.bufs.out_staging.unmap();
        copy_res
    }

    /// Execute `ToF` depth processing and RGB-D registration in a **single fused GPU submission**,
    /// eliminating intermediate CPU readback and re-upload of the raw depth map.
    ///
    /// `self` must have been created via [`Self::from_depth_processor`] from `tof`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::GpuExecution`] if `self` was not created from `tof`'s device, if `tof`
    ///   has a pending pipelined frame, or if GPU execution/mapping fails.
    /// - Calibration, packet-length, or buffer-length errors before touching GPU state.
    #[allow(clippy::too_many_arguments)]
    pub fn process_and_register(
        &mut self,
        tof: &mut WgpuDepthPacketProcessor,
        packet: &[u8],
        rgb_bgrx: &[u8],
        ir_out: Option<&mut [f32]>,
        undistorted: &mut [f32],
        registered_bgrx: &mut [u8],
        enable_filter: bool,
        bigdepth: Option<&mut [f32]>,
        color_depth_map: Option<&mut [i32]>,
    ) -> Result<(), Freenect2Error> {
        self.verify_shared_tof(tof)?;
        check_buf_len(COLOR_FRAME_BYTES, rgb_bgrx.len())?;
        if let Some(ref ir) = ir_out {
            check_buf_len(DEPTH_PIXELS, ir.len())?;
        }
        check_buf_len(DEPTH_PIXELS, undistorted.len())?;
        check_buf_len(REGISTERED_FRAME_BYTES, registered_bgrx.len())?;
        if let Some(ref bd) = bigdepth {
            check_buf_len(BIGDEPTH_PIXELS, bd.len())?;
        }
        if let Some(ref cdm) = color_depth_map {
            check_buf_len(DEPTH_PIXELS, cdm.len())?;
        }

        let read_bigdepth = enable_filter && bigdepth.is_some();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tof-and-reg-fused-encoder"),
            });
        tof.encode_frame_for_fused(&mut encoder, packet, ir_out.is_some(), false)?;
        self.encode_apply_from_depth_buffer(
            &mut encoder,
            tof.depth_buffer(),
            rgb_bgrx,
            enable_filter,
            read_bigdepth,
        )?;

        let ir_buf = ir_out.as_ref().map(|_| tof.ir_buffer());
        self.encode_readback_copies(
            &mut encoder,
            ir_buf,
            color_depth_map.is_some(),
            read_bigdepth,
        );

        let submission = self.queue.submit([encoder.finish()]);
        tof.queue_packet_remap(0);
        let res = self.readback_apply_outputs(
            submission,
            tof.packet_remap_status(0),
            ir_out,
            undistorted,
            registered_bgrx,
            if read_bigdepth { bigdepth } else { None },
            color_depth_map,
        );
        tof.finalize_packet_remap(0);
        res
    }
}
