#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rusb::{Context, UsbContext};

const EVENT_LOOP_TIMEOUT: Duration = Duration::from_millis(100);

/// Background `libusb` event-handling thread matching `libfreenect2::usb::EventLoop`.
pub struct EventLoop {
    shutdown: Arc<AtomicBool>,
    ctx: Option<Context>,
    thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for EventLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventLoop")
            .field("running", &self.is_running())
            .finish()
    }
}

impl EventLoop {
    /// Construct a stopped event loop handle.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shutdown: Arc::new(AtomicBool::new(false)),
            ctx: None,
            thread: None,
        }
    }

    /// Returns `true` when the background event-loop thread is active.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.thread.is_some()
    }

    /// Start the background event-loop thread on `ctx` if not already running.
    pub fn start(&mut self, ctx: &Context) {
        if self.thread.is_some() {
            return;
        }
        self.shutdown.store(false, Ordering::Release);
        let shutdown = Arc::clone(&self.shutdown);
        let thread_ctx = ctx.clone();
        self.ctx = Some(ctx.clone());

        let handle = thread::Builder::new()
            .name("freenect2-usb".to_owned())
            .spawn(move || {
                while !shutdown.load(Ordering::Acquire) {
                    let _ = thread_ctx.handle_events(Some(EVENT_LOOP_TIMEOUT));
                }
            });

        if let Ok(join) = handle {
            self.thread = Some(join);
        } else {
            self.ctx = None;
        }
    }

    /// Signal the event-loop thread to exit, wake `libusb_handle_events`, and join it.
    pub fn stop(&mut self) {
        if let Some(join) = self.thread.take() {
            self.shutdown.store(true, Ordering::Release);
            if let Some(ctx) = self.ctx.take() {
                ctx.interrupt_handle_events();
            }
            let _ = join.join();
        }
    }
}

impl Default for EventLoop {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for EventLoop {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_loop_starts_and_stops_cleanly_without_hardware()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = Context::new()?;
        let mut loop_runner = EventLoop::new();
        assert!(!loop_runner.is_running());

        loop_runner.start(&ctx);
        assert!(loop_runner.is_running());
        // Calling start twice is a harmless no-op.
        loop_runner.start(&ctx);
        assert!(loop_runner.is_running());

        loop_runner.stop();
        assert!(!loop_runner.is_running());
        // Calling stop twice is idempotent.
        loop_runner.stop();
        assert!(!loop_runner.is_running());
        Ok(())
    }
}
