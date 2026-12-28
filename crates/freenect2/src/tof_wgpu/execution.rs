#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::error::{Freenect2Error, MissingCalibration, ProtocolError};
use crate::tof_cpu::DEPTH_MIN_PACKET_BYTES;
use crate::types::{DEPTH_HEIGHT, DEPTH_PIXELS, DEPTH_WIDTH};

use super::buffers::{FRAME_F32_BYTES, MAP_ERR, MAP_OK, MAP_PENDING, copy_le_f32_slice};
use super::{PacketMapState, ParamsState, PendingFrame, WgpuDepthPacketProcessor};

#[allow(clippy::cast_possible_truncation)]
const DISPATCH_ROWS: u32 = DEPTH_HEIGHT as u32; // 424
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_X_16: u32 = (DEPTH_WIDTH as u32) / 16; // 32
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_Y_16: u32 = (DEPTH_HEIGHT as u32).div_ceil(16); // 27 (27*16 = 432 >= 424)
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_X_32: u32 = (DEPTH_WIDTH as u32) / 32; // 16
#[allow(clippy::cast_possible_truncation)]
const DISPATCH_Y_8: u32 = (DEPTH_HEIGHT as u32) / 8; // 53

impl WgpuDepthPacketProcessor {
    fn validate_packet_and_calibration(&self, packet: &[u8]) -> Result<(), Freenect2Error> {
        if !self.has_p0_tables {
            return Err(Freenect2Error::MissingCalibration(
                MissingCalibration::P0Tables,
            ));
        }
        if !self.has_xz_tables {
            return Err(Freenect2Error::MissingCalibration(
                MissingCalibration::XzTables,
            ));
        }
        if packet.len() < DEPTH_MIN_PACKET_BYTES {
            return Err(ProtocolError::PacketTooShort {
                min: DEPTH_MIN_PACKET_BYTES,
                actual: packet.len(),
            }
            .into());
        }
        Ok(())
    }

    fn validate_output_slices_opt(
        ir_out: Option<&[f32]>,
        depth_out: &[f32],
    ) -> Result<(), Freenect2Error> {
        if let Some(ir) = ir_out
            && ir.len() != DEPTH_PIXELS
        {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: ir.len(),
            });
        }
        if depth_out.len() != DEPTH_PIXELS {
            return Err(Freenect2Error::InvalidBufferLength {
                expected: DEPTH_PIXELS,
                actual: depth_out.len(),
            });
        }
        Ok(())
    }

    pub(crate) fn queue_packet_remap(&mut self, slot: usize) {
        if !self.use_mpb() || self.pkt_map_state[slot] != PacketMapState::Unmapped {
            return;
        }
        self.pkt_map_status[slot].store(MAP_PENDING, Ordering::Release);
        self.pkt_map_state[slot] = PacketMapState::Pending;
        let flag = Arc::clone(&self.pkt_map_status[slot]);
        self.bufs.packets[slot]
            .slice(..)
            .map_async(wgpu::MapMode::Write, move |res| {
                flag.store(
                    if res.is_ok() { MAP_OK } else { MAP_ERR },
                    Ordering::Release,
                );
            });
    }

    pub(crate) fn finalize_packet_remap(&mut self, slot: usize) {
        if !self.use_mpb() || self.pkt_map_state[slot] != PacketMapState::Pending {
            return;
        }
        match self.pkt_map_status[slot].load(Ordering::Acquire) {
            MAP_OK => self.pkt_map_state[slot] = PacketMapState::Mapped,
            MAP_ERR => self.pkt_map_state[slot] = PacketMapState::Unmapped,
            _ => {}
        }
    }

    pub(crate) fn packet_remap_status(&self, slot: usize) -> Option<&AtomicU8> {
        (self.use_mpb() && self.pkt_map_state[slot] == PacketMapState::Pending)
            .then_some(&*self.pkt_map_status[slot])
    }

    fn upload_packet_slot(&mut self, slot: usize, packet: &[u8]) -> Result<(), Freenect2Error> {
        if !self.use_mpb() {
            self.queue.write_buffer(
                &self.bufs.packets[slot],
                0,
                &packet[..DEPTH_MIN_PACKET_BYTES],
            );
            return Ok(());
        }
        if self.pkt_map_state[slot] == PacketMapState::Unmapped {
            self.queue_packet_remap(slot);
        }
        if self.pkt_map_state[slot] == PacketMapState::Pending {
            let mut status = self.pkt_map_status[slot].load(Ordering::Acquire);
            if status == MAP_PENDING {
                let _ = self.device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
                status = self.pkt_map_status[slot].load(Ordering::Acquire);
            }
            if status != MAP_OK {
                self.pkt_map_state[slot] = PacketMapState::Unmapped;
                return Err(Freenect2Error::GpuExecution(format!(
                    "packet buffer map_async(Write) failed (slot={slot}, status={status})"
                )));
            }
            self.pkt_map_state[slot] = PacketMapState::Mapped;
        }
        let copy_res = {
            let view_res = self.bufs.packets[slot].slice(..).get_mapped_range_mut();
            match view_res {
                Ok(mut view) => {
                    view.copy_from_slice(&packet[..DEPTH_MIN_PACKET_BYTES]);
                    Ok(())
                }
                Err(e) => Err(Freenect2Error::GpuExecution(format!(
                    "packet mapped range: {e}"
                ))),
            }
        };
        self.bufs.packets[slot].unmap();
        self.pkt_map_state[slot] = PacketMapState::Unmapped;
        copy_res
    }

    fn encode_compute_passes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        slot: usize,
        emit_ir: bool,
        direct_ir: bool,
        direct_depth: bool,
    ) {
        let wanted_state = if emit_ir {
            ParamsState::CleanEmitIr
        } else {
            ParamsState::CleanDepthOnly
        };
        if self.params_state != wanted_state {
            self.flush_params(emit_ir);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tof-compute-pass"),
            timestamp_writes: None,
        });
        if self.config.enable_bilateral_filter {
            let s1_bg = if direct_ir && let Some(ref d) = self.pipes.direct_bgs {
                &d.stage1_bgs[slot]
            } else {
                &self.pipes.stage1_vram_bgs[slot]
            };
            pass.set_pipeline(&self.pipes.stage1_row_pipeline);
            pass.set_bind_group(0, s1_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_ROWS, 1, 1);

            let f1_bg = if direct_depth && let Some(ref d) = self.pipes.direct_bgs {
                &d.filter1_s2_bgs[slot]
            } else {
                &self.pipes.filter1_s2_vram_bg
            };
            pass.set_pipeline(&self.pipes.filter1_s2_pipeline);
            pass.set_bind_group(0, f1_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_X_16, DISPATCH_Y_16, 1);
        } else {
            let s1_s2_bg = if let Some(ref d) = self.pipes.direct_bgs {
                match (direct_ir, direct_depth) {
                    (true, true) => &d.stage1_s2_bgs[slot],
                    (true, false) if slot == 0 => &d.stage1_s2_ir_direct_depth_vram_bg0,
                    _ => &self.pipes.stage1_s2_vram_bgs[slot],
                }
            } else {
                &self.pipes.stage1_s2_vram_bgs[slot]
            };
            pass.set_pipeline(&self.pipes.stage1_s2_row_pipeline);
            pass.set_bind_group(0, s1_s2_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_ROWS, 1, 1);
        }

        if self.config.enable_edge_aware_filter {
            let f2_bg = if direct_depth && let Some(ref d) = self.pipes.direct_bgs {
                &d.filter2_bgs[slot]
            } else {
                &self.pipes.filter2_vram_bg
            };
            pass.set_pipeline(&self.pipes.filter2_pipeline);
            pass.set_bind_group(0, f2_bg, &[]);
            pass.dispatch_workgroups(DISPATCH_X_32, DISPATCH_Y_8, 1);
        }
    }

    fn submit_slot_async(
        &mut self,
        packet: &[u8],
        slot: usize,
        include_ir: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, Freenect2Error> {
        self.upload_packet_slot(slot, packet)?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tof-frame-encoder"),
            });
        let use_direct = self.use_mpb();
        self.encode_compute_passes(&mut encoder, slot, include_ir, use_direct, use_direct);

        let mut staging_map_bytes = 0_u64;
        if let Some(ref out_staging) = self.bufs.out_staging {
            staging_map_bytes = if include_ir {
                encoder.copy_buffer_to_buffer(
                    &self.bufs.ir_out,
                    0,
                    &out_staging[slot],
                    0,
                    FRAME_F32_BYTES,
                );
                encoder.copy_buffer_to_buffer(
                    &self.bufs.depth_out,
                    0,
                    &out_staging[slot],
                    FRAME_F32_BYTES,
                    FRAME_F32_BYTES,
                );
                FRAME_F32_BYTES * 2
            } else {
                encoder.copy_buffer_to_buffer(
                    &self.bufs.depth_out,
                    0,
                    &out_staging[slot],
                    0,
                    FRAME_F32_BYTES,
                );
                FRAME_F32_BYTES
            };
        }

        let submission = self.queue.submit([encoder.finish()]);
        // Queue next-frame write-mapping of `packets[slot]` immediately so the single readback
        // poll retires both readback maps and the upload remap with zero extra stalls.
        self.queue_packet_remap(slot);

        if let Some(ref direct) = self.bufs.direct_out {
            self.map_status[slot].store(MAP_PENDING, Ordering::Release);
            let d_flag = Arc::clone(&self.map_status[slot]);
            direct.depth[slot]
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    d_flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                });
            if include_ir {
                self.ir_map_status[slot].store(MAP_PENDING, Ordering::Release);
                let i_flag = Arc::clone(&self.ir_map_status[slot]);
                direct.ir[slot]
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        i_flag.store(
                            if res.is_ok() { MAP_OK } else { MAP_ERR },
                            Ordering::Release,
                        );
                    });
            }
        } else if let Some(ref out_staging) = self.bufs.out_staging {
            self.map_status[slot].store(MAP_PENDING, Ordering::Release);
            let flag = Arc::clone(&self.map_status[slot]);
            out_staging[slot].slice(..staging_map_bytes).map_async(
                wgpu::MapMode::Read,
                move |res| {
                    flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                },
            );
        }
        Ok(submission)
    }

    #[allow(clippy::too_many_lines)]
    fn finish_slot_readback(
        &mut self,
        slot: usize,
        submission: Option<wgpu::SubmissionIndex>,
        include_ir: bool,
        ir_out: Option<&mut [f32]>,
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            })
            .map_err(|e| Freenect2Error::GpuExecution(format!("wgpu device poll failed: {e}")))?;

        let use_mpb = self.use_mpb();
        let needs_extra_poll = self.map_status[slot].load(Ordering::Acquire) == MAP_PENDING
            || (use_mpb
                && include_ir
                && self.ir_map_status[slot].load(Ordering::Acquire) == MAP_PENDING)
            || (use_mpb
                && self.pkt_map_state[slot] == PacketMapState::Pending
                && self.pkt_map_status[slot].load(Ordering::Acquire) == MAP_PENDING);
        if needs_extra_poll {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        self.finalize_packet_remap(slot);

        let status = self.map_status[slot].load(Ordering::Acquire);
        if status != MAP_OK {
            if let Some(ref direct) = self.bufs.direct_out {
                direct.depth[slot].unmap();
                if include_ir {
                    direct.ir[slot].unmap();
                }
            } else if let Some(ref out_staging) = self.bufs.out_staging {
                out_staging[slot].unmap();
            }
            return Err(Freenect2Error::GpuExecution(format!(
                "staging buffer map failed (slot={slot}, status={status})"
            )));
        }

        if let Some(ref direct) = self.bufs.direct_out {
            let ir_status = if include_ir {
                self.ir_map_status[slot].load(Ordering::Acquire)
            } else {
                MAP_OK
            };
            if ir_status != MAP_OK {
                direct.depth[slot].unmap();
                direct.ir[slot].unmap();
                return Err(Freenect2Error::GpuExecution(format!(
                    "direct IR buffer map failed (slot={slot}, status={ir_status})"
                )));
            }
            let copy_res = (|| -> Result<(), Freenect2Error> {
                let d_view = direct.depth[slot]
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| {
                        Freenect2Error::GpuExecution(format!("direct depth mapped range: {e}"))
                    })?;
                copy_le_f32_slice(&d_view, depth_out);
                if let Some(ir) = ir_out
                    && include_ir
                {
                    let i_view = direct.ir[slot].slice(..).get_mapped_range().map_err(|e| {
                        Freenect2Error::GpuExecution(format!("direct IR mapped range: {e}"))
                    })?;
                    copy_le_f32_slice(&i_view, ir);
                }
                Ok(())
            })();
            direct.depth[slot].unmap();
            if include_ir {
                direct.ir[slot].unmap();
            }
            return copy_res;
        }

        let Some(ref out_staging) = self.bufs.out_staging else {
            return Err(Freenect2Error::GpuExecution(
                "missing output readback staging buffer".to_owned(),
            ));
        };
        let staging = &out_staging[slot];
        let map_bytes = if include_ir {
            FRAME_F32_BYTES * 2
        } else {
            FRAME_F32_BYTES
        };
        let copy_res = (|| -> Result<(), Freenect2Error> {
            let view = staging
                .slice(..map_bytes)
                .get_mapped_range()
                .map_err(|e| Freenect2Error::GpuExecution(format!("out mapped range: {e}")))?;
            let split = DEPTH_PIXELS * 4;
            if let Some(ir) = ir_out
                && include_ir
            {
                copy_le_f32_slice(&view[..split], ir);
                copy_le_f32_slice(&view[split..], depth_out);
            } else {
                copy_le_f32_slice(&view[..split], depth_out);
            }
            Ok(())
        })();

        staging.unmap();
        copy_res
    }

    pub(crate) fn encode_frame_for_fused(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        packet: &[u8],
        emit_ir: bool,
        ir_to_direct: bool,
    ) -> Result<(), Freenect2Error> {
        if self.pending.is_some() {
            return Err(Freenect2Error::GpuExecution(
                "cannot call encode_frame() while a pipelined frame is pending; call collect_frame() first"
                    .to_owned(),
            ));
        }
        self.validate_packet_and_calibration(packet)?;
        self.upload_packet_slot(0, packet)?;
        let use_direct_ir = ir_to_direct && self.use_mpb();
        self.encode_compute_passes(encoder, 0, emit_ir, use_direct_ir, false);
        Ok(())
    }

    /// Encode one raw Kinect v2 `ToF` packet into `encoder` without copying outputs back to the CPU.
    ///
    /// After submitting `encoder`, the resulting `512x424` `f32` frames reside in
    /// [`Self::ir_buffer`] and [`Self::depth_buffer`] for zero-readback GPU consumers such as
    /// [`WgpuRegistration`](crate::registration_wgpu::WgpuRegistration).
    ///
    /// # Errors
    ///
    /// Returns calibration/packet validation errors, or [`Freenect2Error::GpuExecution`] if a
    /// pipelined frame is currently pending (call [`Self::collect_frame`] first).
    pub fn encode_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        packet: &[u8],
    ) -> Result<(), Freenect2Error> {
        self.encode_frame_for_fused(encoder, packet, true, false)
    }

    /// Process one raw Kinect v2 `ToF` packet (`>= 9 * 298_496` bytes) synchronously on the GPU
    /// via `wgpu`, writing `512x424` `ir_out` and `depth_out` directly into caller-provided slices
    /// without per-frame allocations.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Freenect2Error::MissingCalibration`] if `P0` or `X/Z` tables have not been loaded.
    /// - [`Freenect2Error::Protocol`] with [`ProtocolError::PacketTooShort`] if `packet.len() < 9 * 298_496`.
    /// - [`Freenect2Error::InvalidBufferLength`] if `ir_out.len() != 512 * 424` or `depth_out.len() != 512 * 424`.
    /// - [`Freenect2Error::GpuExecution`] if a pipelined frame is pending or GPU execution/mapping fails.
    pub fn process(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.process_into_opt(packet, Some(ir_out), depth_out)
    }

    /// Process one raw Kinect v2 `ToF` packet synchronously on the GPU, optionally skipping the
    /// `868 KiB` `ir_out` write and `PCIe` readback when `ir_out` is `None`.
    ///
    /// # Errors
    ///
    /// Returns calibration, packet-length, buffer-length, or GPU execution errors.
    pub fn process_into_opt(
        &mut self,
        packet: &[u8],
        ir_out: Option<&mut [f32]>,
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        if self.pending.is_some() {
            return Err(Freenect2Error::GpuExecution(
                "cannot call process() while a pipelined frame is pending; call collect_frame() first"
                    .to_owned(),
            ));
        }
        self.validate_packet_and_calibration(packet)?;
        Self::validate_output_slices_opt(ir_out.as_deref(), depth_out)?;

        let include_ir = ir_out.is_some();
        let submission = self.submit_slot_async(packet, 0, include_ir)?;
        self.finish_slot_readback(0, submission, include_ir, ir_out, depth_out)
    }

    /// Process one raw Kinect v2 `ToF` packet synchronously on the GPU, reading back only the
    /// `512x424` depth frame (skipping the `868 KiB` IR write and readback).
    ///
    /// # Errors
    ///
    /// Returns calibration, packet-length, buffer-length, or GPU execution errors.
    pub fn process_depth_only(
        &mut self,
        packet: &[u8],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        self.process_into_opt(packet, None, depth_out)
    }

    /// Prime the double-buffered GPU pipeline by submitting frame 0 asynchronously without waiting
    /// for GPU completion.
    ///
    /// Follow with zero or more [`Self::submit_and_collect`] calls (overlapping frame `N+1` GPU
    /// upload/compute with frame `N` CPU readback) and drain the final frame with
    /// [`Self::collect_frame`].
    ///
    /// # Errors
    ///
    /// Returns calibration/packet validation errors, or [`Freenect2Error::GpuExecution`] if a
    /// pipelined frame is already pending.
    pub fn submit_frame(&mut self, packet: &[u8]) -> Result<(), Freenect2Error> {
        if self.pending.is_some() {
            return Err(Freenect2Error::GpuExecution(
                "a pipelined frame is already pending; call submit_and_collect() or collect_frame()"
                    .to_owned(),
            ));
        }
        self.validate_packet_and_calibration(packet)?;
        let slot = self.next_slot;
        self.next_slot ^= 1;
        let submission = self.submit_slot_async(packet, slot, true)?;
        self.pending = Some(PendingFrame {
            slot,
            submission,
            include_ir: true,
        });
        Ok(())
    }

    /// Submit the next `packet` onto the alternate double-buffered slot **before** waiting for and
    /// copying out the previously submitted frame into `ir_out` / `depth_out`.
    ///
    /// This overlaps `PCIe` upload and Vulkan/Metal/DX12 compute of frame `N+1` with staging map,
    /// readback copy, and downstream CPU work on frame `N` with zero per-frame allocations.
    ///
    /// # Errors
    ///
    /// Returns calibration/packet/buffer validation errors, or [`Freenect2Error::GpuExecution`] if
    /// no frame is currently pending (call [`Self::submit_frame`] first) or GPU mapping fails.
    pub fn submit_and_collect(
        &mut self,
        packet: &[u8],
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        let Some(prev) = self.pending.as_ref() else {
            return Err(Freenect2Error::GpuExecution(
                "no pipelined frame is pending; call submit_frame() first".to_owned(),
            ));
        };
        let prev_slot = prev.slot;
        self.validate_packet_and_calibration(packet)?;
        Self::validate_output_slices_opt(Some(ir_out), depth_out)?;

        let Some(prev) = self.pending.take() else {
            return Err(Freenect2Error::GpuExecution(
                "no pipelined frame is pending; call submit_frame() first".to_owned(),
            ));
        };
        let next_slot = prev_slot ^ 1;
        self.next_slot = prev_slot;

        // Overlap: submit next frame on the alternate slot before stalling on `prev`.
        let next_submission = self.submit_slot_async(packet, next_slot, true)?;
        self.pending = Some(PendingFrame {
            slot: next_slot,
            submission: next_submission,
            include_ir: true,
        });

        self.finish_slot_readback(
            prev.slot,
            prev.submission,
            prev.include_ir,
            Some(ir_out),
            depth_out,
        )
    }

    /// Wait for and copy out the currently pending pipelined frame into `ir_out` and `depth_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::InvalidBufferLength`] if output lengths are wrong (leaving the
    /// pending frame intact), or [`Freenect2Error::GpuExecution`] if no frame is pending or
    /// readback fails.
    pub fn collect_frame(
        &mut self,
        ir_out: &mut [f32],
        depth_out: &mut [f32],
    ) -> Result<(), Freenect2Error> {
        Self::validate_output_slices_opt(Some(ir_out), depth_out)?;
        let Some(prev) = self.pending.take() else {
            return Err(Freenect2Error::GpuExecution(
                "no pipelined frame is pending; call submit_frame() first".to_owned(),
            ));
        };
        self.finish_slot_readback(
            prev.slot,
            prev.submission,
            prev.include_ir,
            Some(ir_out),
            depth_out,
        )
    }
}
