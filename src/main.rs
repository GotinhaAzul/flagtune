// The release build is a GUI app on Windows (no console window flashes up);
// CLI use re-attaches to the terminal it was started from.
#![cfg_attr(all(windows, feature = "desktop", not(debug_assertions)), windows_subsystem = "windows")]

use clap::Parser;

#[cfg(all(windows, feature = "desktop"))]
fn attach_console() {
    use windows_sys::Win32::System::Console::{AttachConsole, GetStdHandle, ATTACH_PARENT_PROCESS, STD_OUTPUT_HANDLE};
    // Redirected output (pipes, files) already has a handle; only a bare
    // terminal needs the parent's console.
    unsafe {
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        if h.is_null() {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn main() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    #[cfg(feature = "desktop")]
    {
        // No arguments (double-click, app launcher, .app bundle): the window.
        // macOS passes -psn_* when launched from Finder on old systems.
        let gui = args.len() == 1 || (args.len() == 2 && args[1].to_string_lossy().starts_with("-psn_"));
        if gui {
            std::process::exit(flagtune::desktop::run());
        }
        #[cfg(windows)]
        attach_console();
    }
    // `flagtune list | head` should end quietly, like any Unix tool. Servers
    // keep SIGPIPE ignored so a dropped client never kills them.
    #[cfg(unix)]
    {
        let server = args.get(1).map(|a| matches!(a.to_str(), Some("serve" | "ui" | "app"))).unwrap_or(false);
        if !server {
            unsafe {
                libc::signal(libc::SIGPIPE, libc::SIG_DFL);
            }
        }
    }
    let cli = flagtune::cli::Cli::parse_from(args);
    std::process::exit(flagtune::cli::run(cli));
}
