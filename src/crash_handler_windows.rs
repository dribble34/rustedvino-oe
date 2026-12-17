//! Last-resort logging for native (non-Rust) crashes — Windows edition of
//! `crash_handler` (same purpose, same log markers).
//!
//! An access violation inside `OpenVINO`'s C++ runtime on a model's engine
//! thread, or an `abort()` from `std::terminate`, ends a Windows process with
//! nothing in the application log: Windows Error Reporting files an event-log
//! entry at best. This installs two hooks that write a report to stderr —
//! captured by the launch script's redirect, as on Unix — and then let the
//! crash finish exactly as it would have:
//!
//! - a top-level SEH filter (`SetUnhandledExceptionFilter`). Windows calls it
//!   on the faulting thread for an exception no frame handled. It writes the
//!   exception code (named, see [`crate::win_status`]) and address, the module
//!   and offset the address falls in, for an access violation the kind of
//!   access (read / write / execute) and the address touched, the thread id,
//!   RIP and RSP, then a stack walk from the faulting context (x86-64:
//!   `RtlLookupFunctionEntry` + `RtlVirtualUnwind`, the unwinder the exception
//!   dispatcher itself uses), one `module.dll+0xOFFSET` per frame. It returns
//!   `EXCEPTION_CONTINUE_SEARCH`: the process ends with the exception code as
//!   its exit code, and a WER report or `LocalDumps` minidump is still made;
//! - a C-runtime `SIGABRT` handler (`signal`). The UCRT's `abort()` raises
//!   `SIGABRT` before it fast-fails, so `std::terminate` (an uncaught C++
//!   exception) and failed `assert`s are reported with a stack walk from the
//!   handler; returning lets `abort()` finish (exit `0xC0000409`).
//!
//! `install` also turns off the "has stopped working" dialog and the critical
//! error boxes (`SetErrorMode`, inherited by child processes): a crashed
//! server must exit so the supervisor can respawn it, not wait for a click.
//!
//! # What the handlers call
//!
//! No allocation, no Rust formatting machinery, no lock of ours: numbers and
//! text are formatted by hand into a static scratch buffer claimed with one
//! atomic swap (a second crash while it is claimed writes only a short line),
//! and output goes through `WriteFile` on the stderr handle. The external
//! calls: `GetStdHandle`, `WriteFile`, `GetCurrentThreadId`,
//! `RtlPcToFileHeader`, `RtlLookupFunctionEntry` / `RtlVirtualUnwind` (both
//! built for use during exception dispatch), `RtlCaptureContext` (abort path)
//! and `GetModuleFileNameW`, which takes the loader lock: a crash while
//! another thread holds it (inside a `LoadLibrary`) can hang the report after
//! its first lines. The stack walk reads the crashed thread's stack; a corrupt
//! stack can fault inside it, which ends the process with what was written so
//! far (the end line is then missing), as on Linux.
//!
//! # What it cannot catch
//!
//! Rust's `std::process::abort` and other `__fastfail` calls (they bypass
//! every handler by design), an exception while a debugger is attached (the
//! debugger sees it first), and a filter some library installs after ours
//! (`OpenVINO` installs none). A stack overflow is reported when the thread
//! still has the few KiB the filter needs (Rust threads reserve them with
//! `SetThreadStackGuarantee`; Rust's own "has overflowed its stack" line
//! prints first).

use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::WriteFile;
use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_POINTERS, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX,
    SEM_NOOPENFILEERRORBOX, SetErrorMode, SetUnhandledExceptionFilter,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

/// Max frames a stack walk writes.
const MAX_FRAMES: usize = 64;

/// `EXCEPTION_CONTINUE_SEARCH`: let Windows' own handling finish the crash.
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

/// Claimed (swap to `true`) by the first report; a second one meanwhile writes only its headline.
static SCRATCH_BUSY: AtomicBool = AtomicBool::new(false);

/// The report's working memory: a line buffer and a module-name buffer (UTF-16). A static, not
/// the stack: a stack overflow leaves the filter very little of it.
struct Scratch {
    line: [u8; 1024],
    len: usize,
    wide: [u16; 520],
    #[cfg(target_arch = "x86_64")]
    ctx: CONTEXT,
}

/// Only touched by the report holding [`SCRATCH_BUSY`].
static mut SCRATCH: Scratch = Scratch {
    line: [0; 1024],
    len: 0,
    wide: [0; 520],
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `CONTEXT` is plain data (integers and arrays of them); all-zero is a valid value.
    ctx: unsafe { std::mem::zeroed() },
};

/// Installs the crash hooks. Call once at startup, before any `OpenVINO` engine thread exists.
pub fn install() {
    // `SIG_ERR` is `(void (*)(int))-1`; the `libc` crate types it as an `int` on Windows.
    const SIG_ERR: libc::sighandler_t = usize::MAX;
    // SAFETY: plain Win32 / CRT calls with valid arguments: an error-mode bit set, a top-level
    // filter with the exact `LPTOP_LEVEL_EXCEPTION_FILTER` signature, and a C `signal` handler
    // with the `void (*)(int)` signature the CRT calls.
    unsafe {
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
        SetUnhandledExceptionFilter(Some(unhandled_exception_filter));
        if libc::signal(libc::SIGABRT, on_abort as *const () as libc::sighandler_t) == SIG_ERR {
            tracing::warn!("failed to install the SIGABRT handler — abort() is not reported");
        }
    }
}

/// Engine threads need no per-thread setup on Windows (the Unix handler gives them an alternate
/// signal stack); kept so the call sites read the same on every platform.
pub fn prepare_engine_thread() {}

/// The top-level SEH filter: report, then `EXCEPTION_CONTINUE_SEARCH`.
unsafe extern "system" fn unhandled_exception_filter(info: *const EXCEPTION_POINTERS) -> i32 {
    // SAFETY: Windows passes a valid `EXCEPTION_POINTERS` (records may be null; checked).
    unsafe { report_exception(info) };
    EXCEPTION_CONTINUE_SEARCH
}

/// The CRT `SIGABRT` handler: report, then return (`abort()` then fast-fails).
extern "C" fn on_abort(_sig: libc::c_int) {
    let err = stderr();
    if SCRATCH_BUSY.swap(true, Ordering::AcqRel) {
        write_raw(
            err,
            b"\n=== RustedVINO: abort() during another crash report ===\n",
        );
        return;
    }
    // SAFETY: SCRATCH is ours until released (claimed just above).
    let s = unsafe { &mut *std::ptr::addr_of_mut!(SCRATCH) };
    s.len = 0;
    push(
        s,
        b"\n=== RustedVINO: abort() called (SIGABRT) ===\nthread ",
    );
    // SAFETY: no preconditions.
    push_dec(s, u64::from(unsafe { GetCurrentThreadId() }));
    push(s, b"\n");
    flush(s, err);
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `s.ctx` is a writable CONTEXT owned by this report.
        unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureContext(&raw mut s.ctx);
        };
        // SAFETY: `s.ctx` now describes this thread at the capture point.
        unsafe { walk_stack(s, err) };
    }
    push(s, b"=== RustedVINO: end of crash report ===\n");
    flush(s, err);
    SCRATCH_BUSY.store(false, Ordering::Release);
}

/// Writes the exception report. Never allocates or panics.
unsafe fn report_exception(info: *const EXCEPTION_POINTERS) {
    let err = stderr();
    if SCRATCH_BUSY.swap(true, Ordering::AcqRel) {
        write_raw(
            err,
            b"\n=== RustedVINO: fatal exception during another crash report ===\n",
        );
        return;
    }
    // SAFETY: SCRATCH is ours until released (claimed just above).
    let s = unsafe { &mut *std::ptr::addr_of_mut!(SCRATCH) };
    s.len = 0;
    push(s, b"\n=== RustedVINO: fatal exception ===\n");
    // SAFETY: `info` comes from the exception dispatcher; null pointers are checked.
    let (record, context) = unsafe {
        if info.is_null() {
            (std::ptr::null(), std::ptr::null())
        } else {
            (
                (*info).ExceptionRecord.cast_const(),
                (*info).ContextRecord.cast_const(),
            )
        }
    };
    if record.is_null() {
        push(s, b"(no exception record)\n");
    } else {
        // SAFETY: non-null record from the dispatcher.
        let rec = unsafe { &*record };
        let code = rec.ExceptionCode.cast_unsigned();
        push(s, b"code ");
        push_hex(s, u64::from(code), 8);
        if let Some(name) = crate::win_status::ntstatus_name(code) {
            push(s, b" ");
            push(s, name.as_bytes());
        }
        push(s, b"\naddress ");
        push_hex(s, rec.ExceptionAddress as u64, 16);
        push(s, b" ");
        push_module(s, rec.ExceptionAddress as usize);
        push(s, b"\n");
        if rec.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && rec.NumberParameters >= 2 {
            push(
                s,
                match rec.ExceptionInformation[0] {
                    0 => b"access violation: read of " as &[u8],
                    1 => b"access violation: write to ",
                    8 => b"access violation: execute (DEP) at ",
                    _ => b"access violation at ",
                },
            );
            push_hex(s, rec.ExceptionInformation[1] as u64, 16);
            push(s, b" ");
            push_module(s, rec.ExceptionInformation[1]);
            push(s, b"\n");
        }
    }
    push(s, b"thread ");
    // SAFETY: no preconditions.
    push_dec(s, u64::from(unsafe { GetCurrentThreadId() }));
    push(s, b"\n");
    flush(s, err);
    #[cfg(target_arch = "x86_64")]
    if !context.is_null() {
        // SAFETY: `context` is the dispatcher's CONTEXT of the faulting thread; copied into the
        // report's own buffer, which the walk then updates frame by frame.
        unsafe {
            s.ctx = *context;
        }
        push(s, b"rip ");
        push_hex(s, s.ctx.Rip, 16);
        push(s, b"  rsp ");
        push_hex(s, s.ctx.Rsp, 16);
        push(s, b"\n");
        flush(s, err);
        // SAFETY: `s.ctx` describes the faulting frame.
        unsafe { walk_stack(s, err) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = context;
    push(s, b"=== RustedVINO: end of crash report ===\n");
    flush(s, err);
    SCRATCH_BUSY.store(false, Ordering::Release);
}

/// Walks the stack from `s.ctx` (x86-64 unwind data), one line per frame, flushed as it goes.
#[cfg(target_arch = "x86_64")]
unsafe fn walk_stack(s: &mut Scratch, err: HANDLE) {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
    };
    push(s, b"backtrace:\n");
    flush(s, err);
    for i in 0..MAX_FRAMES {
        let pc = s.ctx.Rip;
        if pc == 0 {
            break;
        }
        push(s, b"  #");
        push_dec(s, i as u64);
        push(s, b" ");
        push_hex(s, pc, 16);
        push(s, b" ");
        push_module(s, usize::try_from(pc).unwrap_or(0));
        push(s, b"\n");
        flush(s, err);
        let mut image_base = 0_u64;
        // SAFETY: plain lookup in the loaded images' unwind tables.
        let entry =
            unsafe { RtlLookupFunctionEntry(pc, &raw mut image_base, std::ptr::null_mut()) };
        if entry.is_null() {
            // A leaf function: the return address is at RSP.
            let rsp = s.ctx.Rsp;
            if rsp == 0 || !rsp.is_multiple_of(8) {
                break;
            }
            // SAFETY: reads the crashed thread's stack slot at RSP (may fault on a corrupt stack;
            // see the module doc).
            s.ctx.Rip = unsafe { std::ptr::read_volatile(rsp as *const u64) };
            s.ctx.Rsp = rsp + 8;
        } else {
            let mut handler_data = std::ptr::null_mut();
            let mut establisher = 0_u64;
            // SAFETY: `entry` belongs to `image_base` (from the lookup); the context is ours.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image_base,
                    pc,
                    entry,
                    &raw mut s.ctx,
                    &raw mut handler_data,
                    &raw mut establisher,
                    std::ptr::null_mut(),
                );
            }
        }
        if s.ctx.Rip == pc && s.ctx.Rsp == 0 {
            break;
        }
    }
}

/// Appends `module.dll+0xOFFSET` for `addr`, or `(no module)`.
fn push_module(s: &mut Scratch, addr: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlPcToFileHeader;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    let mut base: *mut core::ffi::c_void = std::ptr::null_mut();
    // SAFETY: looks `addr` up in the loaded-image table; writes `base` only.
    unsafe { RtlPcToFileHeader(addr as *const core::ffi::c_void, &raw mut base) };
    if base.is_null() {
        push(s, b"(no module)");
        return;
    }
    // SAFETY: `base` is a loaded module's base address, i.e. its HMODULE; the buffer and its
    // length match. `len` is a u16 count within the buffer.
    let len = unsafe {
        GetModuleFileNameW(
            base.cast(),
            s.wide.as_mut_ptr(),
            u32::try_from(s.wide.len()).unwrap_or(u32::MAX),
        )
    } as usize;
    let len = len.min(s.wide.len());
    let start = s.wide[..len]
        .iter()
        .rposition(|&c| c == u16::from(b'\\') || c == u16::from(b'/'))
        .map_or(0, |p| p + 1);
    if len == 0 {
        push(s, b"(unnamed module)");
    } else {
        let name = s.wide;
        for ch in char::decode_utf16(name[start..len].iter().copied()) {
            let mut utf8 = [0_u8; 4];
            let ch = ch.unwrap_or(char::REPLACEMENT_CHARACTER);
            push(s, ch.encode_utf8(&mut utf8).as_bytes());
        }
    }
    push(s, b"+");
    push_hex(s, (addr - base as usize) as u64, 1);
}

/// The stderr handle (may be invalid when there is no console and no redirect).
fn stderr() -> HANDLE {
    // SAFETY: no preconditions.
    unsafe { GetStdHandle(STD_ERROR_HANDLE) }
}

/// Appends `bytes` to the line buffer, truncating at its end.
fn push(s: &mut Scratch, bytes: &[u8]) {
    let room = s.line.len() - s.len;
    let n = bytes.len().min(room);
    s.line[s.len..s.len + n].copy_from_slice(&bytes[..n]);
    s.len += n;
}

/// Appends `v` in decimal.
fn push_dec(s: &mut Scratch, mut v: u64) {
    let mut digits = [0_u8; 20];
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    push(s, &digits[i..]);
}

/// Appends `0x` and `v` in upper-case hex, zero-padded to at least `width` digits.
fn push_hex(s: &mut Scratch, v: u64, width: usize) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut digits = [b'0'; 16];
    let mut n = 0;
    let mut x = v;
    while x != 0 {
        digits[15 - n] = HEX[(x & 0xF) as usize];
        x >>= 4;
        n += 1;
    }
    let n = n.max(width.clamp(1, 16));
    push(s, b"0x");
    push(s, &digits[16 - n..]);
}

/// Writes the line buffer out and empties it.
fn flush(s: &mut Scratch, err: HANDLE) {
    let len = s.len;
    s.len = 0;
    let line = s.line;
    write_raw(err, &line[..len]);
}

/// One `WriteFile` of `bytes` to `err`; errors are ignored (nowhere left to report them).
fn write_raw(err: HANDLE, bytes: &[u8]) {
    if err.is_null() || err == INVALID_HANDLE_VALUE || bytes.is_empty() {
        return;
    }
    let mut written = 0_u32;
    // SAFETY: `bytes` is valid for its length (≤ 1 KiB, fits u32); synchronous write, no
    // OVERLAPPED.
    unsafe {
        WriteFile(
            err,
            bytes.as_ptr(),
            u32::try_from(bytes.len()).unwrap_or(u32::MAX),
            &raw mut written,
            std::ptr::null_mut(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rendered(f: impl FnOnce(&mut Scratch)) -> String {
        let mut s = Scratch {
            line: [0; 1024],
            len: 0,
            wide: [0; 520],
            #[cfg(target_arch = "x86_64")]
            // SAFETY: CONTEXT is plain data; all-zero is valid.
            ctx: unsafe { std::mem::zeroed() },
        };
        f(&mut s);
        String::from_utf8_lossy(&s.line[..s.len]).into_owned()
    }

    #[test]
    fn numbers_format_without_allocating_helpers() {
        assert_eq!(rendered(|s| push_dec(s, 0)), "0");
        assert_eq!(
            rendered(|s| push_dec(s, 18_446_744_073_709_551_615)),
            "18446744073709551615"
        );
        assert_eq!(rendered(|s| push_hex(s, 0xC000_0005, 8)), "0xC0000005");
        assert_eq!(rendered(|s| push_hex(s, 0x1F, 1)), "0x1F");
        assert_eq!(rendered(|s| push_hex(s, 0, 4)), "0x0000");
    }

    #[test]
    fn a_long_line_is_truncated_not_overflowed() {
        let text = rendered(|s| {
            for _ in 0..200 {
                push(s, b"0123456789");
            }
        });
        assert_eq!(text.len(), 1024);
    }

    #[test]
    fn module_of_own_code_is_this_exe() {
        let here = module_of_own_code_is_this_exe as fn() as usize;
        let text = rendered(|s| push_module(s, here));
        assert!(text.to_ascii_lowercase().contains(".exe+0x"), "{text}");
        assert_eq!(rendered(|s| push_module(s, 16)), "(no module)");
    }
}
