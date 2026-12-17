//! Windows process plumbing for `rv status`, `rv start` and `rv stop`: the few
//! things std does not offer there (who holds a port, a process's parent and
//! image, its start time, the server's named stop event, OS randomness). On
//! Linux the same answers come from `/proc` and `kill`; Windows has neither, so
//! this is the one module of `rv` with `unsafe` in it. Every call is a plain
//! Win32 query on a handle that is opened and closed right here.

use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_INSUFFICIENT_BUFFER, FILETIME, HANDLE, INVALID_HANDLE_VALUE, NO_ERROR,
    WAIT_TIMEOUT,
};
use windows_sys::Win32::NetworkManagement::IpHelper::{
    GetExtendedTcpTable, MIB_TCP6ROW_OWNER_PID, MIB_TCPROW_OWNER_PID, TCP_TABLE_OWNER_PID_LISTENER,
};
use windows_sys::Win32::Security::Cryptography::{
    BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
};
use windows_sys::Win32::System::Console::SetConsoleCtrlHandler;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime;
use windows_sys::Win32::System::Threading::{
    EVENT_MODIFY_STATE, GetProcessTimes, OpenEventW, OpenProcess, PROCESS_NAME_WIN32,
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, QueryFullProcessImageNameW, SetEvent,
    WaitForSingleObject,
};

/// `AF_INET` / `AF_INET6` as `GetExtendedTcpTable` takes them (spelled out so
/// rv does not pull in the whole `WinSock` binding for two numbers).
const AF_INET: u32 = 2;
const AF_INET6: u32 = 23;

/// One process of a [`processes`] snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Process {
    pub pid: u32,
    /// The PID of the process that created it. Windows does not re-parent
    /// orphans, so this can name a process that has exited, or by now an
    /// unrelated one that reuses its PID: check what it is before trusting it.
    pub parent: u32,
    /// The executable's file name, e.g. `rustedvino.exe`.
    pub exe_name: String,
}

/// A process handle closed on drop.
struct Owned(HANDLE);

impl Owned {
    /// Opens `pid` with `access`; `None` when it is gone or access is denied.
    fn process(pid: u32, access: u32) -> Option<Self> {
        // SAFETY: plain call; a null return is handled.
        let h = unsafe { OpenProcess(access, 0, pid) };
        (!h.is_null()).then_some(Self(h))
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid handle owned by this value, closed exactly once.
        unsafe { CloseHandle(self.0) };
    }
}

/// Text of a NUL-terminated UTF-16 buffer.
fn wide_to_string(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

/// `s` as a NUL-terminated UTF-16 string.
fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Every process running now. Empty when the snapshot fails.
#[must_use]
pub fn processes() -> Vec<Process> {
    // SAFETY: plain call; failure is INVALID_HANDLE_VALUE, handled below.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snap == INVALID_HANDLE_VALUE || snap.is_null() {
        return Vec::new();
    }
    let snap = Owned(snap);
    let mut out = Vec::new();
    let mut entry = PROCESSENTRY32W {
        dwSize: u32::try_from(std::mem::size_of::<PROCESSENTRY32W>()).unwrap_or(0),
        ..PROCESSENTRY32W::default()
    };
    // SAFETY: `snap.0` is a valid snapshot handle and `entry` a PROCESSENTRY32W whose `dwSize`
    // is set, as both calls require.
    let mut more = unsafe { Process32FirstW(snap.0, &raw mut entry) } != 0;
    while more {
        out.push(Process {
            pid: entry.th32ProcessID,
            parent: entry.th32ParentProcessID,
            exe_name: wide_to_string(&entry.szExeFile),
        });
        // SAFETY: as above.
        more = unsafe { Process32NextW(snap.0, &raw mut entry) } != 0;
    }
    out
}

/// The full path of `pid`'s executable. `None` when it is gone or access is denied.
#[must_use]
pub fn image_path(pid: u32) -> Option<PathBuf> {
    let h = Owned::process(pid, PROCESS_QUERY_LIMITED_INFORMATION)?;
    // Long-path aware: 32 767 UTF-16 units is the longest Win32 path.
    let mut buf = vec![0_u16; 32_768];
    let mut len = u32::try_from(buf.len()).unwrap_or(u32::MAX);
    // SAFETY: `h.0` is a valid process handle opened with PROCESS_QUERY_LIMITED_INFORMATION;
    // `buf` holds `len` UTF-16 units, and the call writes back how many it used.
    let ok = unsafe {
        QueryFullProcessImageNameW(h.0, PROCESS_NAME_WIN32, buf.as_mut_ptr(), &raw mut len)
    };
    if ok == 0 {
        return None;
    }
    buf.truncate(usize::try_from(len).ok()?);
    Some(PathBuf::from(OsString::from_wide(&buf)))
}

/// Whether `pid` names a process that has not exited.
#[must_use]
pub fn pid_alive(pid: u32) -> bool {
    let Some(h) = Owned::process(pid, PROCESS_SYNCHRONIZE) else {
        return false;
    };
    // A process handle is signalled once the process has exited.
    // SAFETY: `h.0` is a valid process handle opened with SYNCHRONIZE; a zero timeout only polls.
    unsafe { WaitForSingleObject(h.0, 0) == WAIT_TIMEOUT }
}

/// A `FILETIME` as 100 ns ticks.
fn ticks(t: FILETIME) -> u64 {
    (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)
}

/// Seconds since `pid` started. `None` when it is gone or access is denied.
#[must_use]
pub fn uptime_secs(pid: u32) -> Option<u64> {
    let h = Owned::process(pid, PROCESS_QUERY_LIMITED_INFORMATION)?;
    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: `h.0` is a valid process handle with PROCESS_QUERY_LIMITED_INFORMATION; the four
    // out-pointers are live FILETIMEs.
    let ok = unsafe {
        GetProcessTimes(
            h.0,
            &raw mut created,
            &raw mut exited,
            &raw mut kernel,
            &raw mut user,
        )
    };
    if ok == 0 {
        return None;
    }
    let mut now = FILETIME::default();
    // SAFETY: writes the current time into a live FILETIME.
    unsafe { GetSystemTimeAsFileTime(&raw mut now) };
    Some(ticks(now).saturating_sub(ticks(created)) / 10_000_000)
}

/// The rows of one `GetExtendedTcpTable` listener table, as raw bytes; `None` when the call fails.
fn tcp_listener_table(af: u32) -> Option<Vec<u8>> {
    let mut size = 0_u32;
    for _ in 0..4 {
        // u32 words, so the table (whose rows are u32 fields) is aligned for reading below.
        let mut buf = vec![0_u32; usize::try_from(size).ok()?.div_ceil(4).max(1)];
        let mut len = u32::try_from(buf.len() * 4).ok()?;
        // SAFETY: `buf` holds `len` writable bytes; the call writes the table there, or the size
        // it needs into `len` and returns ERROR_INSUFFICIENT_BUFFER.
        let r = unsafe {
            GetExtendedTcpTable(
                buf.as_mut_ptr().cast(),
                &raw mut len,
                0,
                af,
                TCP_TABLE_OWNER_PID_LISTENER,
                0,
            )
        };
        if r == NO_ERROR {
            let bytes: Vec<u8> = buf.iter().flat_map(|w| w.to_ne_bytes()).collect();
            return Some(bytes);
        }
        if r != ERROR_INSUFFICIENT_BUFFER {
            return None;
        }
        // Grows between calls when sockets open meanwhile: ask again with room to spare.
        size = len.saturating_add(4096);
    }
    None
}

/// The listening PIDs of `af`'s table on `port`.
fn listeners_on(af: u32, port: u16) -> Vec<u32> {
    let Some(bytes) = tcp_listener_table(af) else {
        return Vec::new();
    };
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_ne_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let Some(count) = word(0).and_then(|n| usize::try_from(n).ok()) else {
        return Vec::new();
    };
    // Rows start after `dwNumEntries`, at the row type's alignment (4 for both tables).
    let (row_size, port_at, pid_at) = if af == AF_INET {
        (
            std::mem::size_of::<MIB_TCPROW_OWNER_PID>(),
            std::mem::offset_of!(MIB_TCPROW_OWNER_PID, dwLocalPort),
            std::mem::offset_of!(MIB_TCPROW_OWNER_PID, dwOwningPid),
        )
    } else {
        (
            std::mem::size_of::<MIB_TCP6ROW_OWNER_PID>(),
            std::mem::offset_of!(MIB_TCP6ROW_OWNER_PID, dwLocalPort),
            std::mem::offset_of!(MIB_TCP6ROW_OWNER_PID, dwOwningPid),
        )
    };
    (0..count)
        .filter_map(|i| {
            let row = 4 + i * row_size;
            // The port is in network byte order in the low 16 bits.
            let local = word(row + port_at)?;
            let local = u16::from_be(u16::try_from(local & 0xFFFF).ok()?);
            (local == port).then(|| word(row + pid_at)).flatten()
        })
        .collect()
}

/// The PID holding a TCP listening socket on `port` (IPv4, then IPv6). `None`
/// means unknown, never "not running".
#[must_use]
pub fn pid_listening_on(port: u16) -> Option<u32> {
    [AF_INET, AF_INET6]
        .into_iter()
        .flat_map(|af| listeners_on(af, port))
        // PID 0/4 are the idle and System processes (http.sys reservations): no server of ours.
        .find(|pid| *pid > 4)
}

/// Sets the stop event named `name` (the server's `Local\RustedVINO-stop-<pid>`):
/// `kill -TERM` for Windows.
///
/// # Errors
///
/// The event does not exist (not a `RustedVINO` server, a build without the
/// Windows stop event, not that far into its start, or in another logon
/// session) or setting it was refused; the text is the OS error.
pub fn set_event(name: &str) -> Result<(), String> {
    let wide = to_wide(name);
    // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
    let h = unsafe { OpenEventW(EVENT_MODIFY_STATE, 0, wide.as_ptr()) };
    if h.is_null() {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let h = Owned(h);
    // SAFETY: `h.0` is a valid event handle opened with EVENT_MODIFY_STATE.
    if unsafe { SetEvent(h.0) } == 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}

/// Makes Ctrl-C stop reaching this process (`ignore`), or reach it again. Processes started
/// afterwards inherit the setting, so set it only once they run.
pub fn ignore_ctrl_c(ignore: bool) {
    // SAFETY: a null handler routine only flips this process's ignore-Ctrl-C attribute.
    unsafe { SetConsoleCtrlHandler(None, i32::from(ignore)) };
}

/// Fills `buf` from the system's preferred random number generator.
///
/// # Errors
///
/// The NTSTATUS of a failed `BCryptGenRandom`, as an I/O error.
pub fn fill_random(buf: &mut [u8]) -> std::io::Result<()> {
    let len = u32::try_from(buf.len()).map_err(std::io::Error::other)?;
    // SAFETY: `buf` holds `len` writable bytes; a null algorithm handle is allowed with
    // BCRYPT_USE_SYSTEM_PREFERRED_RNG.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status < 0 {
        return Err(std::io::Error::other(format!(
            "BCryptGenRandom failed (NTSTATUS {status:#010x})"
        )));
    }
    Ok(())
}

/// Marks `f` sparse, so a test can `set_len` it to tens of GB without the disk holding them
/// (NTFS allocates an ordinary file's length up front; ext4 and friends do not).
#[cfg(test)]
pub(crate) fn make_sparse(f: &std::fs::File) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::FSCTL_SET_SPARSE;
    let mut returned = 0_u32;
    // SAFETY: a valid open file handle; FSCTL_SET_SPARSE takes no input or output buffer.
    let ok = unsafe {
        DeviceIoControl(
            f.as_raw_handle(),
            FSCTL_SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &raw mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    #[test]
    fn this_process_is_alive_listed_and_located() {
        let me = std::process::id();
        assert!(super::pid_alive(me));
        let procs = super::processes();
        let entry = procs.iter().find(|p| p.pid == me).unwrap();
        let image = super::image_path(me).unwrap();
        assert_eq!(
            image.file_name().unwrap().to_string_lossy().to_lowercase(),
            entry.exe_name.to_lowercase()
        );
        assert!(super::uptime_secs(me).is_some());
    }

    #[test]
    fn a_listening_socket_is_found_by_port() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        assert_eq!(super::pid_listening_on(port), Some(std::process::id()));
    }

    #[test]
    fn a_missing_event_is_an_error_and_random_bytes_differ() {
        assert!(super::set_event("Local\\RustedVINO-stop-no-such-event").is_err());
        let (mut a, mut b) = ([0_u8; 24], [0_u8; 24]);
        super::fill_random(&mut a).unwrap();
        super::fill_random(&mut b).unwrap();
        assert_ne!(a, b);
    }
}
