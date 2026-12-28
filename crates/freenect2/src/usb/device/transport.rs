use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

#[cfg(feature = "rusb")]
use rusb::{Context, DeviceHandle};

use crate::error::Freenect2Error;
#[cfg(all(feature = "nusb", not(target_os = "linux")))]
use crate::error::UsbError;
use crate::usb::command_transaction::BulkTransport;
use crate::usb::control::ControlTransport;
#[cfg(feature = "nusb")]
use crate::usb::nusb_backend::{NusbBulkPool, NusbHandleTransport};
#[cfg(all(feature = "nusb", target_os = "linux"))]
use crate::usb::nusb_iso::NusbIsoPool;
#[cfg(feature = "rusb")]
use crate::usb::transfer_pool::TransferPool;

/// USB transport backend used by [`Freenect2Context`](super::Freenect2Context).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UsbBackend {
    /// `libusb` via `rusb` (default backend supporting async bulk + cross-platform iso).
    #[cfg(feature = "rusb")]
    #[default]
    Rusb,
    /// Pure-Rust `nusb` backend (with pure-Rust Linux `usbdevfs` isochronous IR streaming).
    #[cfg(feature = "nusb")]
    #[cfg_attr(not(feature = "rusb"), default)]
    Nusb,
}

/// Shared `Arc<DeviceHandle<Context>>` wrapper implementing [`ControlTransport`] + [`BulkTransport`].
#[cfg(feature = "rusb")]
pub(super) struct RusbHandleTransport(pub(super) Arc<DeviceHandle<Context>>);

#[cfg(feature = "rusb")]
impl ControlTransport for RusbHandleTransport {
    fn active_configuration(&self) -> Result<u8, Freenect2Error> {
        Ok(DeviceHandle::active_configuration(&self.0)?)
    }

    fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::set_active_configuration(&self.0, config)?;
        Ok(())
    }

    fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::claim_interface(&self.0, iface)?;
        Ok(())
    }

    fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::release_interface(&self.0, iface)?;
        Ok(())
    }

    fn set_alternate_setting(&mut self, iface: u8, alt_setting: u8) -> Result<(), Freenect2Error> {
        DeviceHandle::set_alternate_setting(&self.0, iface, alt_setting)?;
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
            &self.0,
            request_type,
            request,
            value,
            index,
            data,
            timeout,
        )?)
    }

    fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
        self.0.ir_max_iso_packet_size()
    }
}

#[cfg(feature = "rusb")]
impl BulkTransport for RusbHandleTransport {
    fn write_bulk(
        &mut self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        Ok(DeviceHandle::write_bulk(&self.0, endpoint, data, timeout)?)
    }

    fn read_bulk(
        &mut self,
        endpoint: u8,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        Ok(DeviceHandle::read_bulk(&self.0, endpoint, buf, timeout)?)
    }
}

pub(super) enum LiveTransport {
    #[cfg(feature = "rusb")]
    Rusb(RusbHandleTransport),
    #[cfg(feature = "nusb")]
    Nusb(NusbHandleTransport),
    #[cfg(test)]
    Mock(super::tests::MockUsbBackend),
}

impl LiveTransport {
    #[cfg(feature = "nusb")]
    #[allow(clippy::unnecessary_wraps)]
    pub(super) fn as_nusb(&self) -> Option<&NusbHandleTransport> {
        match self {
            Self::Nusb(t) => Some(t),
            #[cfg(feature = "rusb")]
            Self::Rusb(_) => None,
            #[cfg(test)]
            Self::Mock(_) => None,
        }
    }
}

macro_rules! delegate_transport {
    ($self:expr, $t:ident => $body:expr) => {
        match $self {
            #[cfg(feature = "rusb")]
            Self::Rusb($t) => $body,
            #[cfg(feature = "nusb")]
            Self::Nusb($t) => $body,
            #[cfg(test)]
            Self::Mock($t) => $body,
        }
    };
}

impl ControlTransport for LiveTransport {
    fn active_configuration(&self) -> Result<u8, Freenect2Error> {
        delegate_transport!(self, t => t.active_configuration())
    }
    fn set_active_configuration(&mut self, config: u8) -> Result<(), Freenect2Error> {
        delegate_transport!(self, t => t.set_active_configuration(config))
    }
    fn claim_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        delegate_transport!(self, t => t.claim_interface(iface))
    }
    fn release_interface(&mut self, iface: u8) -> Result<(), Freenect2Error> {
        delegate_transport!(self, t => t.release_interface(iface))
    }
    fn set_alternate_setting(&mut self, iface: u8, alt_setting: u8) -> Result<(), Freenect2Error> {
        delegate_transport!(self, t => t.set_alternate_setting(iface, alt_setting))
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
        delegate_transport!(self, t => t.write_control(request_type, request, value, index, data, timeout))
    }
    fn ir_max_iso_packet_size(&self) -> Result<usize, Freenect2Error> {
        delegate_transport!(self, t => t.ir_max_iso_packet_size())
    }
}

impl BulkTransport for LiveTransport {
    fn write_bulk(
        &mut self,
        endpoint: u8,
        data: &[u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        delegate_transport!(self, t => t.write_bulk(endpoint, data, timeout))
    }
    fn read_bulk(
        &mut self,
        endpoint: u8,
        buf: &mut [u8],
        timeout: Duration,
    ) -> Result<usize, Freenect2Error> {
        delegate_transport!(self, t => t.read_bulk(endpoint, buf, timeout))
    }
}

pub(super) enum RgbPoolFactory {
    #[cfg(feature = "rusb")]
    Rusb {
        usb: Context,
        handle: Arc<DeviceHandle<Context>>,
        num_xfers: usize,
        xfer_size: usize,
    },
    #[cfg(feature = "nusb")]
    Nusb { num_xfers: usize, xfer_size: usize },
    #[cfg(test)]
    Mock { fail_enable: bool },
}

pub(super) enum LiveTransferPool {
    #[cfg(feature = "rusb")]
    Rusb(TransferPool),
    #[cfg(feature = "nusb")]
    NusbBulk(NusbBulkPool),
    #[cfg(all(feature = "nusb", target_os = "linux"))]
    NusbIso(NusbIsoPool),
    #[cfg(all(feature = "nusb", not(target_os = "linux")))]
    Unsupported,
    #[cfg(test)]
    Mock { enabled: bool, fail_enable: bool },
}

macro_rules! delegate_pool {
    ($self:expr, $p:ident => $body:expr, unsupported => $unsup:expr, mock => |$en:pat_param, $fe:pat_param| $mbody:expr) => {
        match $self {
            #[cfg(feature = "rusb")]
            Self::Rusb($p) => $body,
            #[cfg(feature = "nusb")]
            Self::NusbBulk($p) => $body,
            #[cfg(all(feature = "nusb", target_os = "linux"))]
            Self::NusbIso($p) => $body,
            #[cfg(all(feature = "nusb", not(target_os = "linux")))]
            Self::Unsupported => $unsup,
            #[cfg(test)]
            Self::Mock {
                enabled: $en,
                fail_enable: $fe,
            } => $mbody,
        }
    };
}

impl LiveTransferPool {
    pub(super) fn is_enabled(&self) -> bool {
        delegate_pool!(self, p => p.is_enabled(), unsupported => false, mock => |enabled, _| *enabled)
    }
    pub(super) fn is_device_dead(&self) -> bool {
        delegate_pool!(self, p => p.is_device_dead(), unsupported => false, mock => |_, _| false)
    }
    pub(super) fn enable_and_submit(&mut self) -> Result<(), Freenect2Error> {
        delegate_pool!(
            self,
            p => p.enable_and_submit(),
            unsupported => Err(Freenect2Error::Usb(UsbError::NotSupported)),
            mock => |enabled, fail_enable| {
                if *fail_enable {
                    Err(Freenect2Error::TransferPoolSubmitFailed { endpoint: 0x84, count: 1 })
                } else {
                    *enabled = true;
                    Ok(())
                }
            }
        )
    }
    pub(super) fn disable_and_cancel(&mut self) {
        delegate_pool!(self, p => p.disable_and_cancel(), unsupported => {}, mock => |enabled, _| *enabled = false);
    }
}

pub(super) type OpenDeviceRegistry = Arc<Mutex<Vec<(u8, u8, String)>>>;

pub(super) struct OpenRegistrationGuard {
    pub(super) bus: u8,
    pub(super) address: u8,
    pub(super) registry: OpenDeviceRegistry,
}

impl OpenRegistrationGuard {
    pub(super) fn update_serial(&self, serial: &str) {
        let mut list = self.registry.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = list
            .iter_mut()
            .find(|(b, a, _)| *b == self.bus && *a == self.address)
        {
            serial.clone_into(&mut entry.2);
        }
    }
}

impl Drop for OpenRegistrationGuard {
    fn drop(&mut self) {
        let mut list = self.registry.lock().unwrap_or_else(PoisonError::into_inner);
        list.retain(|(b, a, _)| !(*b == self.bus && *a == self.address));
    }
}
