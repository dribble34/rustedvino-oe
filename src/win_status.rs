// ============================================================
// src/win_status.rs — naming Windows crash exit codes
// ============================================================
//! A Windows process that dies on an unhandled exception exits with the
//! exception's NTSTATUS as its exit code — the counterpart of "killed by
//! SIGSEGV" on Unix. These are the codes a native crash (or a broken install:
//! a missing or mismatched DLL) leaves behind, named so the supervisor's log
//! line and the crash report say what happened instead of `-1073741819`.
//!
//! Pure functions, compiled everywhere, so they are tested on every platform.

/// The symbolic name and a short meaning of a well-known failure NTSTATUS.
#[must_use]
pub fn ntstatus_name(code: u32) -> Option<&'static str> {
    Some(match code {
        0xC000_0005 => "STATUS_ACCESS_VIOLATION (segmentation fault)",
        0xC000_0006 => "STATUS_IN_PAGE_ERROR (a mapped file page could not be read)",
        0xC000_0017 => "STATUS_NO_MEMORY",
        0xC000_001D => "STATUS_ILLEGAL_INSTRUCTION",
        0xC000_0025 => "STATUS_NONCONTINUABLE_EXCEPTION",
        0xC000_008C => "STATUS_ARRAY_BOUNDS_EXCEEDED",
        0xC000_0094 => "STATUS_INTEGER_DIVIDE_BY_ZERO",
        0xC000_0096 => "STATUS_PRIVILEGED_INSTRUCTION",
        0xC000_00FD => "STATUS_STACK_OVERFLOW",
        0xC000_007B => "STATUS_INVALID_IMAGE_FORMAT (a DLL of the wrong architecture)",
        0xC000_0135 => {
            "STATUS_DLL_NOT_FOUND (a required DLL is missing: is the OpenVINO runtime next to the exe or on PATH?)"
        }
        0xC000_0139 => {
            "STATUS_ENTRYPOINT_NOT_FOUND (a DLL of another version: mixed OpenVINO / GenAI releases?)"
        }
        0xC000_0142 => "STATUS_DLL_INIT_FAILED",
        0xC000_013A => "STATUS_CONTROL_C_EXIT",
        0xC000_0374 => "STATUS_HEAP_CORRUPTION",
        0xC000_0409 => {
            "STATUS_STACK_BUFFER_OVERRUN (a fail-fast: abort(), std::terminate, a /GS check)"
        }
        0xC000_0420 => "STATUS_ASSERTION_FAILURE",
        0xC000_0602 => "STATUS_FAIL_FAST_EXCEPTION",
        0xE06D_7363 => "unhandled C++ exception",
        0x8000_0003 => "STATUS_BREAKPOINT",
        _ => return None,
    })
}

/// Whether `code` (an exit code read as `u32`) is an NTSTATUS error value — severity bits `11`,
/// the range every exception-terminated process exits in. Ordinary exit codes (0, 1, 75, ...)
/// never reach it.
#[must_use]
pub fn is_failure_status(code: u32) -> bool {
    code >> 30 == 0b11
}

/// `code` as the supervisor sees it (`ExitStatus::code`, an `i32`): `Some("0xC0000005
/// STATUS_ACCESS_VIOLATION (...)")` when it is an NTSTATUS error value, `None` for an ordinary
/// exit code.
#[must_use]
pub fn describe_failure(code: i32) -> Option<String> {
    let code = code.cast_unsigned();
    is_failure_status(code).then(|| match ntstatus_name(code) {
        Some(name) => format!("{code:#010X} {name}"),
        None => format!("{code:#010X}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crash_codes_are_named_and_ordinary_exits_are_not_failures() {
        // -1073741819 is how an access violation shows up as an i32 exit code.
        let av = describe_failure(-1_073_741_819).unwrap_or_default();
        assert!(av.starts_with("0xC0000005 STATUS_ACCESS_VIOLATION"), "{av}");
        let fast_fail = describe_failure(0xC000_0409_u32.cast_signed()).unwrap_or_default();
        assert!(fast_fail.contains("fail-fast"), "{fast_fail}");
        for ordinary in [0, 1, 2, 3, 64, 75, 76, 78, 101] {
            assert_eq!(describe_failure(ordinary), None, "exit {ordinary}");
        }
        // An unknown error value is still a failure, just unnamed.
        assert_eq!(
            describe_failure(0xC0FF_EE00_u32.cast_signed()).as_deref(),
            Some("0xC0FFEE00")
        );
    }
}
