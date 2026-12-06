//! Run a cleanup when the process is asked to stop (Ctrl-C, SIGTERM, console close).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

#[cfg(windows)]
unsafe extern "system" fn on_ctrl(_: u32) -> windows_sys::core::BOOL {
    STOP.store(true, Ordering::SeqCst);
    // Give the watcher a moment to stop llama-server before Windows ends us.
    std::thread::sleep(Duration::from_secs(3));
    1
}

/// Call `f` once on SIGINT/SIGTERM (Ctrl-C / close on Windows).
pub fn on_terminate(f: impl FnOnce() + Send + 'static) {
    #[cfg(unix)]
    unsafe {
        let h = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::signal(libc::SIGINT, h);
        libc::signal(libc::SIGTERM, h);
        libc::signal(libc::SIGHUP, h);
    }
    #[cfg(windows)]
    unsafe {
        windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(on_ctrl), 1);
    }
    std::thread::spawn(move || {
        while !STOP.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(150));
        }
        f();
    });
}
