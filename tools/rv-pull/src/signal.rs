//! Ctrl-C / SIGTERM / SIGHUP (a closed terminal or ssh session): the first one asks the
//! download loop to stop cleanly (flush the `.part`, print the rerun line, exit 7). Only a
//! second *Ctrl-C* (a user pressing it twice) exits at once (still resumable: the `.part` holds
//! only bytes that were written). Repeated SIGTERM/SIGHUP are ignored: `timeout`, a systemd stop
//! or `kill` on the process group deliver the same signal twice under `rv pull` (once directly,
//! once forwarded by rv), and that must still end with the rerun line.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static STOP: AtomicBool = AtomicBool::new(false);
/// SIGINTs seen so far.
static INTS: AtomicU32 = AtomicU32::new(0);

/// Whether a stop was requested.
#[must_use]
pub fn stop_requested() -> bool {
    STOP.load(Ordering::Relaxed)
}

/// Requests a stop as if a signal had arrived (tests, and non-Unix builds).
pub fn request_stop() {
    STOP.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
extern "C" fn on_signal(sig: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
    if sig == libc::SIGINT && INTS.fetch_add(1, Ordering::Relaxed) >= 1 {
        // SAFETY: `_exit` is async-signal-safe (POSIX); it ends the process without running
        // destructors or flushing stdio, which is what a second Ctrl-C asks for.
        unsafe { libc::_exit(7) };
    }
}

/// Windows: Ctrl-C and Ctrl-Break (the keys, like SIGINT: a second one exits at once) and a closed
/// console window (like SIGHUP). The system runs this on a thread of its own, so it may block and
/// exit freely.
#[cfg(windows)]
unsafe extern "system" fn on_console_event(kind: u32) -> windows_sys::core::BOOL {
    use windows_sys::Win32::System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT};
    match kind {
        CTRL_C_EVENT | CTRL_BREAK_EVENT => {
            STOP.store(true, Ordering::Relaxed);
            if INTS.fetch_add(1, Ordering::Relaxed) >= 1 {
                std::process::exit(7);
            }
            1
        }
        CTRL_CLOSE_EVENT => {
            // The system ends the process once this returns (or after about 5 s): hold it for
            // most of that, so the download loop can flush the `.part` and print the rerun line.
            STOP.store(true, Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_secs(4));
            1
        }
        _ => 0,
    }
}

/// Installs the SIGINT + SIGTERM + SIGHUP handlers (Windows: the console control handler for
/// Ctrl-C, Ctrl-Break and a closed console window). Elsewhere a no-op: Ctrl-C then kills the
/// process, which leaves a `.part` that the next run resumes.
pub fn install() {
    #[cfg(windows)]
    {
        // SAFETY: registers a handler routine of the signature the system calls; it touches
        // only atomics, sleeps, or ends the process.
        unsafe {
            windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(on_console_event), 1);
        }
    }
    #[cfg(unix)]
    {
        let handler = on_signal as extern "C" fn(libc::c_int);
        // SAFETY: `signal` only changes this process's disposition for SIGINT/SIGTERM/SIGHUP. The
        // handler touches nothing but an atomic and `_exit`, both async-signal-safe, so it may
        // run at any point on any thread.
        unsafe {
            libc::signal(libc::SIGINT, handler as libc::sighandler_t);
            libc::signal(libc::SIGTERM, handler as libc::sighandler_t);
            libc::signal(libc::SIGHUP, handler as libc::sighandler_t);
        }
    }
}
