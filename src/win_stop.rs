// ============================================================
// src/win_stop.rs — the named stop event (`rv stop` on Windows)
// ============================================================
//! Windows has no `SIGTERM`: one process cannot ask an unrelated one to shut
//! down gracefully. `GenerateConsoleCtrlEvent` reaches only processes sharing
//! the sender's console, and `taskkill` without `/F` posts `WM_CLOSE` to
//! windows a console server does not have. So the server (and the supervisor)
//! creates a named manual-reset event, [`event_name`]`(pid)`, and drains when
//! it is set: `rv stop` opens it by the PID it found and sets it. That is
//! `kill -TERM <pid>` for Windows.
//!
//! The name lives in the session namespace (`Local\`), so it reaches a server
//! started in the same logon session (a server in another session — a service
//! in session 0 — is out of reach, as it is for most desktop tools). Access is
//! the creator's default DACL: the same user, administrators and `SYSTEM`,
//! about who may `kill` a process on Unix.

/// The stop event's name for process `pid`. `rv` keeps its own copy (it cannot
/// depend on this crate, which links `OpenVINO`); `tests/rv_stop_contract.rs`
/// pins the two together.
#[must_use]
pub fn event_name(pid: u32) -> String {
    format!("Local\\RustedVINO-stop-{pid}")
}

/// Creates this process's stop event and starts a thread that calls `on_set`
/// once it is set. Idempotent: later calls return the first call's result and
/// create nothing (the event lives as long as the process).
///
/// # Errors
///
/// The OS error from creating the event or the waiter thread, as text (the
/// error is kept for later calls, and `io::Error` is not `Clone`).
#[cfg(windows)]
pub fn install(on_set: fn()) -> Result<(), String> {
    static INSTALLED: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    INSTALLED.get_or_init(|| create_and_watch(on_set)).clone()
}

#[cfg(windows)]
fn create_and_watch(on_set: fn()) -> Result<(), String> {
    use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        CreateEventW, INFINITE, ResetEvent, WaitForSingleObject,
    };

    let name: Vec<u16> = event_name(std::process::id())
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `name` is a NUL-terminated UTF-16 string that outlives the call; a null security
    // attributes pointer means the default DACL and a non-inheritable handle. Manual reset,
    // initially unset.
    let handle = unsafe { CreateEventW(std::ptr::null(), 1, 0, name.as_ptr()) };
    if handle.is_null() {
        return Err(std::io::Error::last_os_error().to_string());
    }
    // SAFETY: reads this thread's last-error value, set by the `CreateEventW` just above.
    if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        // A leftover of an earlier process with the same PID (kept open by someone): anything
        // set before this process existed was not meant for it.
        // SAFETY: `handle` is the valid event handle `CreateEventW` returned.
        unsafe { ResetEvent(handle) };
    }
    // `HANDLE` is a raw pointer (not `Send`); the waiter thread gets it as an integer. The handle
    // is never closed: the event must exist for the whole process.
    let raw = handle as usize;
    std::thread::Builder::new()
        .name("stop-event".to_owned())
        .spawn(move || {
            // SAFETY: `raw` is the event handle created above, never closed.
            let r = unsafe {
                WaitForSingleObject(raw as windows_sys::Win32::Foundation::HANDLE, INFINITE)
            };
            if r == WAIT_OBJECT_0 {
                tracing::warn!(
                    event = %event_name(std::process::id()),
                    "stop event set (rv stop) — draining and shutting down"
                );
                on_set();
            } else {
                tracing::error!(
                    result = r,
                    error = %std::io::Error::last_os_error(),
                    "waiting on the stop event failed — rv stop cannot reach this process"
                );
            }
        })
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Sets process `pid`'s stop event: `rv stop`'s side of the contract (`rv` has its own copy),
/// here for this crate's tests and tools.
///
/// # Errors
///
/// The process has no stop event (not a `RustedVINO` process, not that far into its start, or in
/// another logon session), or setting it was refused; the text names the event.
#[cfg(windows)]
pub fn signal(pid: u32) -> Result<(), String> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{EVENT_MODIFY_STATE, OpenEventW, SetEvent};

    let name = event_name(pid);
    let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
    let handle = unsafe { OpenEventW(EVENT_MODIFY_STATE, 0, wide.as_ptr()) };
    if handle.is_null() {
        return Err(format!("{name}: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: `handle` is a valid event handle opened with EVENT_MODIFY_STATE.
    let set = unsafe { SetEvent(handle) } != 0;
    let err = std::io::Error::last_os_error();
    // SAFETY: `handle` is open and closed exactly once, here.
    unsafe { CloseHandle(handle) };
    if set {
        Ok(())
    } else {
        Err(format!("{name}: {err}"))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn event_name_is_session_local_and_per_pid() {
        assert_eq!(super::event_name(4242), "Local\\RustedVINO-stop-4242");
        assert_ne!(super::event_name(1), super::event_name(2));
    }
}
