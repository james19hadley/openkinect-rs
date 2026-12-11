#![forbid(unsafe_code)]

use std::time::Duration;

#[cfg(feature = "rusb")]
use rusb::{Context, Device, DeviceHandle, TransferType};

use crate::error::Freenect2Error;
#[cfg(any(feature = "rusb", test))]
use crate::error::UsbError;

/// Active USB configuration value for Kinect v2 (`desired_config_id = 1`).
pub const KINECT2_CONFIG_ID: u8 = 1;

/// Interface `0`: firmware command control & bulk RGB IN (`UsbControl::ControlAndRgbInterfaceId`).
pub const CONTROL_AND_RGB_INTERFACE_ID: u8 = 0;

/// Interface `1`: isochronous IR/depth IN (`UsbControl::IrInterfaceId`).
pub const IR_INTERFACE_ID: u8 = 1;

/// Alternate setting `0` on interface `1`: IR stream disabled.
pub const IR_ALT_SETTING_DISABLED: u8 = 0;

/// Alternate setting `1` on interface `1`: IR stream enabled.
pub const IR_ALT_SETTING_ENABLED: u8 = 1;

/// Bulk IN endpoint for firmware command replies & completion trailers (`0x81`).
pub const EP_CMD_IN: u8 = 0x81;

/// Bulk OUT endpoint for serialized firmware commands (`0x02`).
pub const EP_CMD_OUT: u8 = 0x02;

/// Interrupt IN endpoint on interface `0` (`0x82`, unused by `libfreenect2`).
pub const EP_INTERRUPT_IN: u8 = 0x82;

/// Bulk IN endpoint for 1080p JPEG RGB frames (`0x83`).
pub const EP_RGB_IN: u8 = 0x83;

/// Isochronous IN endpoint for IR/depth sub-frames (`0x84`).
pub const EP_IR_IN: u8 = 0x84;

/// Minimum `wBytesPerInterval` required on endpoint `0x84` (`0x8400 = 33_792` bytes).
pub const MIN_IR_MAX_ISO_PACKET_SIZE: usize = 0x8400;

/// Default USB control transfer timeout (`1000 ms`, matching `UsbControl::timeout_`).
pub const DEFAULT_USB_CONTROL_TIMEOUT: Duration = Duration::from_secs(1);

/// USB standard `SET_FEATURE` request (`0x03`).
pub const USB_REQ_SET_FEATURE: u8 = 0x03;

/// USB 3.0 `SET_SEL` request (`0x30` = `LIBUSB_REQUEST_SET_SEL`).
pub const USB_REQ_SET_SEL: u8 = 0x30;

/// USB 3.0 `SET_ISOCH_DELAY` request (`0x31` = `LIBUSB_SET_ISOCH_DELAY`).
pub const USB_REQ_SET_ISOCH_DELAY: u8 = 0x31;

/// Default isochronous transmission delay in nanoseconds (`40 ns`, USB 3.1 section 9.4.11).
pub const ISOCH_DELAY_NS: u16 = 40;

/// USB 3.0 device feature selector `U1_ENABLE` (`48`).
pub const FEATURE_U1_ENABLE: u16 = 48;

/// USB 3.0 device feature selector `U2_ENABLE` (`49`).
pub const FEATURE_U2_ENABLE: u16 = 49;

/// USB 3.0 interface feature selector `FUNCTION_SUSPEND` (`0`).
pub const FEATURE_FUNCTION_SUSPEND: u16 = 0;

/// `wIndex` for suspending interface 0 (`low_power_suspend = true`, `function_remote_wake = true`).
pub const FUNCTION_SUSPEND_WINDEX_DISABLED: u16 = 0x0300;

/// `wIndex` for enabling interface 0 (`low_power_suspend = false`, `function_remote_wake = false`).
pub const FUNCTION_SUSPEND_WINDEX_ENABLED: u16 = 0x0000;

/// USB `SuperSpeed` Endpoint Companion descriptor type (`0x30`).
pub const DT_SS_ENDPOINT_COMPANION: u8 = 0x30;

/// Standard `SET_SEL` 6-byte power-state latency payload (`usb_control.cpp:94`).
pub const DEFAULT_SEL_LATENCY_PAYLOAD: [u8; 6] = [0x55, 0x00, 0x55, 0x00, 0x00, 0x00];

/// `bmRequestType` for host-to-device standard requests (`0x00`).
#[must_use]
pub const fn request_type_device_out() -> u8 {
    0x00
}

/// `bmRequestType` for host-to-interface standard requests (`0x01`).
#[must_use]
pub const fn request_type_interface_out() -> u8 {
    0x01
}

/// Enable/disable state for USB interface functions and alternate settings (`UsbControl::State`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterfaceState {
    /// Interface or function enabled.
    Enabled,
    /// Interface or function suspended/disabled.
    Disabled,
}

/// Parse `wBytesPerInterval` from a `SuperSpeed` Endpoint Companion descriptor inside an endpoint's
/// `extra` descriptor bytes without `unsafe` pointer casts.
///
/// Scans standard `[bLength, bDescriptorType, ...]` descriptor records for `bDescriptorType == 0x30`
/// and `bLength >= 6`, returning little-endian bytes `4..6`.
#[must_use]
pub fn parse_ss_endpoint_companion_wbytes_per_interval(extra: &[u8]) -> Option<u16> {
    let mut offset = 0_usize;
    while offset + 2 <= extra.len() {
        let desc_len = usize::from(extra[offset]);
        if desc_len < 2 || offset + desc_len > extra.len() {
            break;
        }
        let desc_type = extra[offset + 1];
        if desc_type == DT_SS_ENDPOINT_COMPANION && desc_len >= 6 {
            return Some(u16::from_le_bytes([extra[offset + 4], extra[offset + 5]]));
        }
        offset += desc_len;
    }
    None
}

/// Inspect `device`'s configuration `1` -> interface alt-setting `1` -> isochronous endpoint
/// `0x84` and read `wBytesPerInterval` from its `SuperSpeed` Endpoint Companion descriptor.
///
/// Matches `libusb_ext::get_max_iso_packet_size` in `reference/libfreenect2/src/usb_control.cpp`.
///
/// # Errors
///
/// Returns [`Freenect2Error::Usb`] if descriptor inspection fails or the `0x84` `SuperSpeed`
/// companion descriptor is missing.
#[cfg(feature = "rusb")]
pub fn find_ir_max_iso_packet_size(device: &Device<Context>) -> Result<usize, Freenect2Error> {
    let dev_desc = device.device_descriptor()?;
    for cfg_idx in 0..dev_desc.num_configurations() {
        let Ok(cfg) = device.config_descriptor(cfg_idx) else {
            continue;
        };
        if cfg.number() != KINECT2_CONFIG_ID {
            continue;
        }
        for iface in cfg.interfaces() {
            for iface_desc in iface.descriptors() {
                if iface_desc.setting_number() != IR_ALT_SETTING_ENABLED {
                    continue;
                }
                if let Some(bytes_per_interval) = iface_desc
                    .endpoint_descriptors()
                    .filter(|ep| {
                        ep.address() == EP_IR_IN && ep.transfer_type() == TransferType::Isochronous
                    })
                    .find_map(|ep| {
                        ep.extra()
                            .and_then(parse_ss_endpoint_companion_wbytes_per_interval)
                    })
                {
                    return Ok(usize::from(bytes_per_interval));
                }
            }
        }
    }
    Err(Freenect2Error::Usb(UsbError::NotFound))
}

/// Low-level USB control & interface operations abstracted for offline mock testing.
pub trait ControlTransport {
    /// Query currently active USB configuration value.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on transport failure.
    fn active_configuration(&self) -> Result<u8, Freenect2Error>;

    /// Set the active USB configuration value.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on transport failure.
    fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error>;

    /// Claim a USB interface on the opened handle.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on transport failure.
    fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error>;

    /// Release a previously claimed USB interface.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on transport failure.
    fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error>;

    /// Select an alternate setting on a claimed interface.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on transport failure.
    fn set_alternate_setting(&mut self, iface: u8, alt_setting: u8) -> Result<(), Freenect2Error>;

    /// Execute an outbound USB control transfer on EP0.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] on transport failure.
    fn write_control(
        &mut self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error>;

    /// Read `wBytesPerInterval` for isochronous IR endpoint `0x84` (alt-setting `1`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if descriptors are missing or unreadable.
    fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error>;
}

#[cfg(feature = "rusb")]
impl ControlTransport for DeviceHandle<Context> {
    fn active_configuration(&self) -> Result<u8, Freenect2Error> {
        Ok(DeviceHandle::active_configuration(self)?)
    }

    fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::set_active_configuration(self, config)?;
        Ok(())
    }

    fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::claim_interface(self, iface)?;
        Ok(())
    }

    fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::release_interface(self, iface)?;
        Ok(())
    }

    fn set_alternate_setting(&mut self, iface: u8, alt_setting: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::set_alternate_setting(self, iface, alt_setting)?;
        Ok(())
    }

    fn write_control(
        &mut self,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        Ok(DeviceHandle::write_control(
            self,
            request_type,
            request,
            value,
            index,
            data,
            timeout,
        )?)
    }

    fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
        find_ir_max_iso_packet_size(&self.device())
    }
}

/// USB 3.0 control sequence driver matching `libfreenect2::protocol::UsbControl`.
#[derive(Debug)]
pub struct UsbControl<T> {
    transport: T,
    timeout: Duration,
}

impl<T> UsbControl<T> {
    /// Wrap `transport` with the default `1000 ms` control timeout.
    #[must_use]
    pub const fn new(transport: T) -> Self {
        Self {
            transport,
            timeout: DEFAULT_USB_CONTROL_TIMEOUT,
        }
    }

    /// Borrow the underlying transport.
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// Mutably borrow the underlying transport.
    pub const fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Consume `self` and return the inner transport.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.transport
    }
}

impl<T: ControlTransport> UsbControl<T> {
    /// Ensure USB configuration `1` is active (`UsbControl::setConfiguration`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if querying or switching configuration fails.
    pub fn set_configuration(&mut self) -> Result<(), Freenect2Error> {
        if self.transport.active_configuration()? != KINECT2_CONFIG_ID {
            self.transport.set_active_configuration(KINECT2_CONFIG_ID)?;
        }
        Ok(())
    }

    /// Claim interface `0` (control/RGB) and interface `1` (IR) (`UsbControl::claimInterfaces`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if claiming either interface fails.
    pub fn claim_interfaces(&mut self) -> Result<(), Freenect2Error> {
        self.transport
            .claim_interface(CONTROL_AND_RGB_INTERFACE_ID)?;
        if let Err(err) = self.transport.claim_interface(IR_INTERFACE_ID) {
            let _ = self
                .transport
                .release_interface(CONTROL_AND_RGB_INTERFACE_ID);
            return Err(err);
        }
        Ok(())
    }

    /// Release interface `0` and interface `1` (`UsbControl::releaseInterfaces`).
    ///
    /// # Errors
    ///
    /// Returns the first [`Freenect2Error::Usb`] encountered while releasing both interfaces.
    pub fn release_interfaces(&mut self) -> Result<(), Freenect2Error> {
        let r0 = self
            .transport
            .release_interface(CONTROL_AND_RGB_INTERFACE_ID);
        let r1 = self.transport.release_interface(IR_INTERFACE_ID);
        r0?;
        r1
    }

    /// Issue USB 3.0 `SET_ISOCH_DELAY` with `40 ns` (`UsbControl::setIsochronousDelay`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if the control transfer fails.
    pub fn set_isochronous_delay(&mut self) -> Result<(), Freenect2Error> {
        let _ = self.transport.write_control(
            request_type_device_out(),
            USB_REQ_SET_ISOCH_DELAY,
            ISOCH_DELAY_NS,
            0,
            &[],
            self.timeout,
        )?;
        Ok(())
    }

    /// Issue USB 3.0 `SET_SEL` (`[0x55, 0, 0x55, 0, 0, 0]`) (`UsbControl::setPowerStateLatencies`).
    ///
    /// Note: `libfreenect2.cpp:832-833` intentionally skips calling this during `open()` because
    /// Kinect v2 hardware returns `TRANSFER_OVERFLOW`.
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if the control transfer fails.
    pub fn set_power_state_latencies(&mut self) -> Result<(), Freenect2Error> {
        let _ = self.transport.write_control(
            request_type_device_out(),
            USB_REQ_SET_SEL,
            0,
            0,
            &DEFAULT_SEL_LATENCY_PAYLOAD,
            self.timeout,
        )?;
        Ok(())
    }

    /// Enable USB 3.0 `U1` and `U2` device power states (`UsbControl::enablePowerStates`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if either `SET_FEATURE` request fails.
    pub fn enable_power_states(&mut self) -> Result<(), Freenect2Error> {
        let req_type = request_type_device_out();
        let _ = self.transport.write_control(
            req_type,
            USB_REQ_SET_FEATURE,
            FEATURE_U1_ENABLE,
            0,
            &[],
            self.timeout,
        )?;
        let _ = self.transport.write_control(
            req_type,
            USB_REQ_SET_FEATURE,
            FEATURE_U2_ENABLE,
            0,
            &[],
            self.timeout,
        )?;
        Ok(())
    }

    /// Suspend or resume interface `0` video transfer function via `FUNCTION_SUSPEND`
    /// (`UsbControl::setVideoTransferFunctionState`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if the control transfer fails.
    pub fn set_video_transfer_function_state(
        &mut self,
        state: InterfaceState,
    ) -> Result<(), Freenect2Error> {
        let w_index = match state {
            InterfaceState::Enabled => FUNCTION_SUSPEND_WINDEX_ENABLED,
            InterfaceState::Disabled => FUNCTION_SUSPEND_WINDEX_DISABLED,
        };
        let _ = self.transport.write_control(
            request_type_interface_out(),
            USB_REQ_SET_FEATURE,
            FEATURE_FUNCTION_SUSPEND,
            w_index,
            &[],
            self.timeout,
        )?;
        Ok(())
    }

    /// Enable (alt-setting `1`) or disable (alt-setting `0`) interface `1` IR isochronous endpoint
    /// (`UsbControl::setIrInterfaceState`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if switching alternate setting fails.
    pub fn set_ir_interface_state(&mut self, state: InterfaceState) -> Result<(), Freenect2Error> {
        let alt = match state {
            InterfaceState::Enabled => IR_ALT_SETTING_ENABLED,
            InterfaceState::Disabled => IR_ALT_SETTING_DISABLED,
        };
        self.transport.set_alternate_setting(IR_INTERFACE_ID, alt)
    }

    /// Query `wBytesPerInterval` for endpoint `0x84` on alt-setting `1`
    /// (`UsbControl::getIrMaxIsoPacketSize`).
    ///
    /// # Errors
    ///
    /// Returns [`Freenect2Error::Usb`] if descriptor inspection fails.
    pub fn get_ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
        self.transport.ir_max_iso_packet_size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type ControlCall = (u8, u8, u16, u16, Vec<u8>, Duration);

    #[derive(Default)]
    struct MockControlTransport {
        active_cfg: u8,
        max_iso_size: usize,
        set_cfg_calls: Vec<u8>,
        claimed: Vec<u8>,
        released: Vec<u8>,
        alt_settings: Vec<(u8, u8)>,
        control_calls: Vec<ControlCall>,
        fail_claim_iface: Option<u8>,
    }

    impl ControlTransport for MockControlTransport {
        fn active_configuration(&self) -> Result<u8, Freenect2Error> {
            Ok(self.active_cfg)
        }

        fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
            self.set_cfg_calls.push(config);
            self.active_cfg = config;
            Ok(())
        }

        fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            if self.fail_claim_iface == Some(iface) {
                return Err(Freenect2Error::Usb(UsbError::Busy));
            }
            self.claimed.push(iface);
            Ok(())
        }

        fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
            self.released.push(iface);
            Ok(())
        }

        fn set_alternate_setting(
            &mut self,
            iface: u8,
            alt_setting: u8,
        ) -> Result<(), Freenect2Error> {
            self.alt_settings.push((iface, alt_setting));
            Ok(())
        }

        fn write_control(
            &mut self,
            request_type: u8,
            request: u8,
            value: u16,
            index: u16,
            data: &[u8],
            timeout: Duration,
        ) -> Result<usize, Freenect2Error> {
            self.control_calls
                .push((request_type, request, value, index, data.to_vec(), timeout));
            Ok(data.len())
        }

        fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
            Ok(self.max_iso_size)
        }
    }

    #[test]
    fn parses_ss_endpoint_companion_descriptor_bytes() {
        // Unknown descriptor (len=4, type=0x29) followed by SS Endpoint Companion (len=6, type=0x30, wBytesPerInterval=0x8400).
        let extra = [
            4, 0x29, 0x11, 0x22, // unknown preceding descriptor
            6, 0x30, 0x0A, 0x02, 0x00, 0x84, // SS Endpoint Companion: 0x8400
        ];
        assert_eq!(
            parse_ss_endpoint_companion_wbytes_per_interval(&extra),
            Some(0x8400)
        );
        assert_eq!(
            parse_ss_endpoint_companion_wbytes_per_interval(&[4, 0x29, 0, 0]),
            None
        );
        // Truncated/corrupt length must not panic.
        assert_eq!(
            parse_ss_endpoint_companion_wbytes_per_interval(&[10, 0x30, 0, 0, 0, 0]),
            None
        );
        assert_eq!(
            parse_ss_endpoint_companion_wbytes_per_interval(&[0, 0x30, 0, 0, 0, 0]),
            None
        );
    }

    #[test]
    fn usb_control_sequences_match_usb_control_cpp() -> Result<(), Box<dyn std::error::Error>> {
        let mut ctrl = UsbControl::new(MockControlTransport {
            active_cfg: 0,
            max_iso_size: 0x8400,
            ..Default::default()
        });

        ctrl.set_configuration()?;
        assert_eq!(ctrl.transport().set_cfg_calls, vec![1]);
        // Second call sees config == 1 and does not issue redundant set_configuration.
        ctrl.set_configuration()?;
        assert_eq!(ctrl.transport().set_cfg_calls, vec![1]);

        ctrl.claim_interfaces()?;
        assert_eq!(ctrl.transport().claimed, vec![0, 1]);

        ctrl.set_isochronous_delay()?;
        ctrl.set_power_state_latencies()?;
        ctrl.enable_power_states()?;
        ctrl.set_video_transfer_function_state(InterfaceState::Disabled)?;
        ctrl.set_video_transfer_function_state(InterfaceState::Enabled)?;
        ctrl.set_ir_interface_state(InterfaceState::Disabled)?;
        ctrl.set_ir_interface_state(InterfaceState::Enabled)?;
        assert_eq!(ctrl.get_ir_max_iso_packet_size()?, 0x8400);
        ctrl.release_interfaces()?;

        let t = ctrl.transport();
        assert_eq!(t.alt_settings, vec![(1, 0), (1, 1)]);
        assert_eq!(t.released, vec![0, 1]);
        assert_eq!(
            t.control_calls,
            vec![
                (0x00, 0x31, 40, 0, vec![], DEFAULT_USB_CONTROL_TIMEOUT),
                (
                    0x00,
                    0x30,
                    0,
                    0,
                    DEFAULT_SEL_LATENCY_PAYLOAD.to_vec(),
                    DEFAULT_USB_CONTROL_TIMEOUT
                ),
                (0x00, 0x03, 48, 0, vec![], DEFAULT_USB_CONTROL_TIMEOUT),
                (0x00, 0x03, 49, 0, vec![], DEFAULT_USB_CONTROL_TIMEOUT),
                (0x01, 0x03, 0, 0x0300, vec![], DEFAULT_USB_CONTROL_TIMEOUT),
                (0x01, 0x03, 0, 0x0000, vec![], DEFAULT_USB_CONTROL_TIMEOUT),
            ]
        );

        // Claiming interface 1 failure cleanly releases interface 0.
        let mut failing = UsbControl::new(MockControlTransport {
            fail_claim_iface: Some(1),
            ..Default::default()
        });
        assert_eq!(
            failing.claim_interfaces(),
            Err(Freenect2Error::Usb(UsbError::Busy))
        );
        assert_eq!(failing.transport().claimed, vec![0]);
        assert_eq!(failing.transport().released, vec![0]);
        Ok(())
    }
}
