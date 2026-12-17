//! Which process is the server? Port of `Ctx.process_state` in `scripts/rv`.
//!
//! The server now reports its own PID and uptime on the admin `server` block
//! (`GET /v1/admin/models`), which is authoritative and identical on every OS.
//! The OS probes below are the fallback for servers that do not report it, and
//! for "something holds the port but is not answering". They exist on Linux
//! (`/proc`) and Windows (Toolhelp and the TCP table, see `crate::win`);
//! elsewhere the fallback honestly says it cannot tell.

use std::path::Path;

/// How the process was identified; the caller reports it, because the weaker
/// sources are guesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The server told us (`pid` in the admin `server` block). Authoritative:
    /// this is the process that just answered the request.
    Server,
    /// The process holding the port (confirmed to be the right instance).
    Port,
    /// Named by the PID file, NOT confirmed against the port.
    PidFile,
    /// Found by scanning command lines; the PID file is stale or absent.
    Scan,
}

/// What `rv status` knows about the server process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcState {
    /// A server process was identified.
    pub alive: bool,
    /// The supervisor PID, or the sole process when not supervised.
    pub main_pid: Option<u32>,
    /// The worker PID, only when a supervisor sits above it.
    pub worker_pid: Option<u32>,
    /// How it was identified.
    pub source: Source,
    /// Seconds up, when known.
    pub uptime_secs: Option<u64>,
}

impl ProcState {
    /// "Nothing identified."
    #[must_use]
    pub const fn not_found() -> Self {
        Self {
            alive: false,
            main_pid: None,
            worker_pid: None,
            source: Source::Scan,
            uptime_secs: None,
        }
    }
}

/// Pulls `(pid, uptime_secs)` out of a `GET /v1/admin/models` body: the
/// `server.pid` / `server.uptime_secs` fields (valid-key callers only; absent on
/// servers older than 0.8.0). The server crate pins the same field names in
/// `server_info_with_auth_reports_pid_and_uptime`.
#[must_use]
pub fn server_report(admin_models: &serde_json::Value) -> Option<(u32, Option<u64>)> {
    let server = admin_models.get("server")?;
    let pid = u32::try_from(server.get("pid")?.as_u64()?).ok()?;
    Some((
        pid,
        server
            .get("uptime_secs")
            .and_then(serde_json::Value::as_u64),
    ))
}

/// Builds the state from what the server reported. Under a supervisor the
/// reported PID is the worker's and its parent is the supervisor (Linux can see
/// that; elsewhere the process is reported as a single process).
#[must_use]
pub fn from_server_report(pid: u32, uptime_secs: Option<u64>) -> ProcState {
    let parent = platform::parent_pid(pid).filter(|p| platform::is_server_pid(*p));
    ProcState {
        alive: true,
        main_pid: Some(parent.unwrap_or(pid)),
        worker_pid: parent.map(|_| pid),
        source: Source::Server,
        uptime_secs,
    }
}

/// OS-probe fallback: port holder, then the PID file, then a command-line scan.
#[must_use]
pub fn probe(port: u16, pid_file: &Path) -> ProcState {
    platform::probe(port, pid_file)
}

/// Whether `pid` was started with `RUSTEDVINO_CONFIG` equal to `config` (which
/// `rv start` always sets). Tells "my server, still loading models" apart from
/// another server on the same machine. `false` when it cannot be read. Linux
/// reads the process's environment; Windows cannot read another process's
/// environment, so there it is the config `rv start` recorded under the PID in
/// `pid_file` ([`pid_file_text`]).
#[must_use]
pub fn runs_config(pid: u32, config: &Path, pid_file: &Path) -> bool {
    platform::runs_config(pid, config, pid_file)
}

/// What `rv start` writes to the PID file: the PID, and on Windows the config
/// on a second line (see [`runs_config`]). Elsewhere the PID alone, the format
/// every earlier rv and `scripts/rv` read.
#[must_use]
pub fn pid_file_text(pid: u32, config: &Path) -> String {
    if cfg!(windows) {
        format!("{pid}\n{}\n", canonical(config).display())
    } else {
        pid.to_string()
    }
}

/// `(pid, config)` from a PID file [`pid_file_text`] wrote; the config is
/// `None` in a PID-only file.
#[cfg_attr(not(windows), allow(dead_code))]
fn read_pid_file(pid_file: &Path) -> Option<(u32, Option<std::path::PathBuf>)> {
    let text = std::fs::read_to_string(pid_file).ok()?;
    let mut lines = text.lines();
    let pid = lines.next()?.trim().parse().ok()?;
    let config = lines
        .next()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(std::path::PathBuf::from);
    Some((pid, config))
}

/// `path` with symlinks and `.`/`..` resolved when it exists, else as given.
fn canonical(path: &Path) -> std::path::PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Windows: whether `pid` is one of a `--supervise` pair: a server process
/// whose child is a server (the supervisor) or whose parent is one (its
/// worker). Windows cannot read another process's command line without
/// reading its memory, so the process tree stands in for `--supervise`.
#[cfg(windows)]
#[must_use]
pub fn in_supervised_pair(pid: u32) -> bool {
    platform::in_supervised_pair(pid)
}

/// Windows: whether `name` is the server's executable file name.
#[cfg(windows)]
#[must_use]
pub fn is_server_exe_name(name: &str) -> bool {
    platform::is_server_name(name)
}

#[cfg(target_os = "linux")]
mod platform {
    use std::collections::HashSet;
    use std::fs;
    use std::path::Path;
    use std::process::Command;

    use super::{ProcState, Source};

    /// argv[0] basenames of the server binary: a source build runs
    /// `rustedvino`, a release bundle runs `rustedvino-bin`.
    const SERVER_NAMES: [&str; 2] = ["rustedvino", "rustedvino-bin"];

    pub fn parent_pid(pid: u32) -> Option<u32> {
        let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        status
            .lines()
            .find_map(|l| l.strip_prefix("PPid:"))
            .and_then(|v| v.trim().parse().ok())
    }

    /// True when `pid` is a live process whose argv[0] basename is the server
    /// binary. Guards against PID reuse: a stale PID file can name a PID the
    /// kernel has since handed to something unrelated.
    pub fn is_server_pid(pid: u32) -> bool {
        let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) else {
            return false;
        };
        let argv0 = raw.split(|b| *b == 0).next().unwrap_or(&[]);
        let argv0 = String::from_utf8_lossy(argv0);
        let base = argv0.rsplit('/').next().unwrap_or("");
        SERVER_NAMES.contains(&base)
    }

    pub fn runs_config(pid: u32, config: &Path, _pid_file: &Path) -> bool {
        let Ok(raw) = fs::read(format!("/proc/{pid}/environ")) else {
            return false;
        };
        raw.split(|b| *b == 0).any(|kv| {
            kv.strip_prefix(b"RUSTEDVINO_CONFIG=")
                .is_some_and(|v| Path::new(&*String::from_utf8_lossy(v)) == config)
        })
    }

    /// PID holding a LISTEN socket on `port`, via `/proc/net/tcp{,6}` then the
    /// `/proc/<pid>/fd` links. `None` means "unknown" (notably another user's
    /// socket: its fd directory is unreadable), never "not running".
    pub(super) fn pid_listening_on(port: u16) -> Option<u32> {
        let mut inodes: HashSet<String> = HashSet::new();
        for table in ["/proc/net/tcp", "/proc/net/tcp6"] {
            let Ok(text) = fs::read_to_string(table) else {
                continue;
            };
            for line in text.lines().skip(1) {
                let f: Vec<&str> = line.split_whitespace().collect();
                // st == 0A is TCP_LISTEN; local_address is HEXIP:HEXPORT.
                if f.len() < 10 || f[3] != "0A" {
                    continue;
                }
                let local_port = f[1]
                    .rsplit(':')
                    .next()
                    .and_then(|h| u16::from_str_radix(h, 16).ok());
                if local_port == Some(port) {
                    inodes.insert(f[9].to_owned());
                }
            }
        }
        if inodes.is_empty() {
            return None;
        }
        let targets: HashSet<String> = inodes.iter().map(|i| format!("socket:[{i}]")).collect();
        for entry in fs::read_dir("/proc").ok()?.flatten() {
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.parse::<u32>().ok())
            else {
                continue;
            };
            let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) else {
                continue;
            };
            for fd in fds.flatten() {
                if let Ok(link) = fs::read_link(fd.path())
                    && targets.contains(&link.to_string_lossy().into_owned())
                {
                    return Some(pid);
                }
            }
        }
        None
    }

    /// Top of the server process tree found by command line, for when the PID
    /// file is absent or stale (the server may have been started by systemd or
    /// by hand, neither of which writes it).
    fn discover_main_pid() -> Option<u32> {
        let mut pids: Vec<u32> = Vec::new();
        for entry in fs::read_dir("/proc").ok()?.flatten() {
            if let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.parse::<u32>().ok())
                && is_server_pid(pid)
            {
                pids.push(pid);
            }
        }
        let known: HashSet<u32> = pids.iter().copied().collect();
        pids.iter()
            .copied()
            .find(|p| parent_pid(*p).is_some_and(|pp| !known.contains(&pp)))
            .or_else(|| pids.iter().copied().min())
    }

    fn children_of(pid: u32) -> Option<u32> {
        let mut kids: Vec<u32> = Vec::new();
        for entry in fs::read_dir("/proc").ok()?.flatten() {
            if let Some(c) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.parse::<u32>().ok())
                && parent_pid(c) == Some(pid)
                && is_server_pid(c)
            {
                kids.push(c);
            }
        }
        kids.into_iter().min()
    }

    /// `ps -o etimes=` — the one remaining subprocess; /proc would need the
    /// kernel tick rate, which means `sysconf` and `unsafe`.
    fn uptime_secs(pid: u32) -> Option<u64> {
        let out = Command::new("ps")
            .args(["-o", "etimes=", "-p", &pid.to_string()])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }

    pub fn probe(port: u16, pid_file: &Path) -> ProcState {
        // The listening socket belongs to the worker; a supervisor is its parent.
        if let Some(port_pid) = pid_listening_on(port).filter(|p| is_server_pid(*p)) {
            let parent = parent_pid(port_pid).filter(|p| is_server_pid(*p));
            return ProcState {
                alive: true,
                main_pid: Some(parent.unwrap_or(port_pid)),
                worker_pid: parent.map(|_| port_pid),
                source: Source::Port,
                uptime_secs: uptime_secs(parent.unwrap_or(port_pid)),
            };
        }
        let from_file = fs::read_to_string(pid_file)
            .ok()
            .and_then(|t| t.trim().parse::<u32>().ok())
            .filter(|p| is_server_pid(*p));
        let (pid, source) = match from_file {
            Some(p) => (p, Source::PidFile),
            None => match discover_main_pid() {
                Some(p) => (p, Source::Scan),
                None => return ProcState::not_found(),
            },
        };
        ProcState {
            alive: true,
            main_pid: Some(pid),
            worker_pid: children_of(pid),
            source,
            uptime_secs: uptime_secs(pid),
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::path::Path;

    use super::{ProcState, Source};
    use crate::win::{self, Process};

    /// Slack between the server's start and `rv start` writing the PID file
    /// (whole seconds on both sides, so one second of rounding each).
    const PID_FILE_SLACK_SECS: u64 = 2;

    /// The server's executable file names: `rustedvino.exe` (a source build or
    /// a Windows bundle) or `rustedvino-bin.exe`. Windows file names compare
    /// without regard to case.
    pub fn is_server_name(exe: &str) -> bool {
        ["rustedvino.exe", "rustedvino-bin.exe"]
            .iter()
            .any(|n| exe.eq_ignore_ascii_case(n))
    }

    fn server_in(procs: &[Process], pid: u32) -> bool {
        procs
            .iter()
            .any(|p| p.pid == pid && is_server_name(&p.exe_name))
    }

    fn parent_in(procs: &[Process], pid: u32) -> Option<u32> {
        procs.iter().find(|p| p.pid == pid).map(|p| p.parent)
    }

    /// The supervisor above `pid`: its parent, when that is a server too.
    fn server_parent(procs: &[Process], pid: u32) -> Option<u32> {
        parent_in(procs, pid).filter(|pp| *pp != pid && server_in(procs, *pp))
    }

    /// The worker below `pid`: a server process `pid` created.
    fn server_child(procs: &[Process], pid: u32) -> Option<u32> {
        procs
            .iter()
            .filter(|p| p.parent == pid && p.pid != pid && is_server_name(&p.exe_name))
            .map(|p| p.pid)
            .min()
    }

    pub fn parent_pid(pid: u32) -> Option<u32> {
        parent_in(&win::processes(), pid)
    }

    pub fn is_server_pid(pid: u32) -> bool {
        server_in(&win::processes(), pid)
    }

    pub fn in_supervised_pair(pid: u32) -> bool {
        let procs = win::processes();
        server_in(&procs, pid)
            && (server_parent(&procs, pid).is_some() || server_child(&procs, pid).is_some())
    }

    /// The config `rv start` recorded for `pid` in the PID file is `config`, and
    /// `pid` is not younger than the file (a younger process reuses a PID of a
    /// server that has exited since: Windows hands PIDs out again quickly).
    pub fn runs_config(pid: u32, config: &Path, pid_file: &Path) -> bool {
        let Some((recorded_pid, Some(recorded))) = super::read_pid_file(pid_file) else {
            return false;
        };
        if recorded_pid != pid || recorded != super::canonical(config) {
            return false;
        }
        let file_age = std::fs::metadata(pid_file)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .map_or(0, |d| d.as_secs());
        win::uptime_secs(pid).is_some_and(|up| up + PID_FILE_SLACK_SECS >= file_age)
    }

    /// The top server process when the PID file is absent or stale: one
    /// without a server above it (a supervisor, or an unsupervised server).
    fn discover_main_pid(procs: &[Process]) -> Option<u32> {
        let servers: Vec<u32> = procs
            .iter()
            .filter(|p| is_server_name(&p.exe_name))
            .map(|p| p.pid)
            .collect();
        servers
            .iter()
            .copied()
            .find(|p| server_parent(procs, *p).is_none())
            .or_else(|| servers.iter().copied().min())
    }

    pub fn probe(port: u16, pid_file: &Path) -> ProcState {
        let procs = win::processes();
        // The listening socket belongs to the worker; a supervisor is its parent.
        if let Some(port_pid) = win::pid_listening_on(port).filter(|p| server_in(&procs, *p)) {
            let parent = server_parent(&procs, port_pid);
            let main = parent.unwrap_or(port_pid);
            return ProcState {
                alive: true,
                main_pid: Some(main),
                worker_pid: parent.map(|_| port_pid),
                source: Source::Port,
                uptime_secs: win::uptime_secs(main),
            };
        }
        let from_file = super::read_pid_file(pid_file)
            .map(|(pid, _)| pid)
            .filter(|p| server_in(&procs, *p));
        let (pid, source) = match from_file {
            Some(p) => (p, Source::PidFile),
            None => match discover_main_pid(&procs) {
                Some(p) => (p, Source::Scan),
                None => return ProcState::not_found(),
            },
        };
        ProcState {
            alive: true,
            main_pid: Some(pid),
            worker_pid: server_child(&procs, pid),
            source,
            uptime_secs: win::uptime_secs(pid),
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod platform {
    use std::path::Path;

    use super::ProcState;

    pub fn parent_pid(_pid: u32) -> Option<u32> {
        None
    }

    pub fn is_server_pid(_pid: u32) -> bool {
        false
    }

    pub fn runs_config(_pid: u32, _config: &Path, _pid_file: &Path) -> bool {
        false
    }

    /// No OS probe off Linux yet: a server that does not report its own PID is
    /// reported as "PID unknown" by the caller, not as "not running".
    pub fn probe(_port: u16, _pid_file: &Path) -> ProcState {
        ProcState::not_found()
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)] // fixtures: a failed setup should fail the test loudly
mod tests {
    use super::*;

    #[test]
    fn server_report_without_a_supervisor_is_a_single_process() {
        // PID 1 is never the rustedvino binary, so nothing above it counts.
        let s = from_server_report(1, Some(42));
        assert!(s.alive);
        assert_eq!(s.main_pid, Some(1));
        assert_eq!(s.worker_pid, None);
        assert_eq!(s.source, Source::Server);
        assert_eq!(s.uptime_secs, Some(42));
    }

    #[test]
    fn server_report_reads_pid_and_uptime_and_tolerates_old_servers() {
        let j = serde_json::json!({"models": [], "server": {"pid": 4321, "uptime_secs": 99}});
        assert_eq!(server_report(&j), Some((4321, Some(99))));
        let no_uptime = serde_json::json!({"server": {"pid": 7}});
        assert_eq!(server_report(&no_uptime), Some((7, None)));
        // A pre-0.8.0 server, or a keyless one: no pid in the block.
        assert_eq!(
            server_report(&serde_json::json!({"server": {"host": "h"}})),
            None
        );
        assert_eq!(server_report(&serde_json::json!({"models": []})), None);
        assert_eq!(
            server_report(&serde_json::json!({"server": {"pid": -1}})),
            None
        );
    }

    #[test]
    fn the_pid_file_holds_the_pid_and_on_windows_the_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = dir.path().join("config.json");
        std::fs::write(&config, "{}").expect("config");
        let pid_file = dir.path().join("rv.pid");
        std::fs::write(&pid_file, pid_file_text(4242, &config)).expect("pid file");
        let (pid, recorded) = read_pid_file(&pid_file).expect("parses");
        assert_eq!(pid, 4242);
        if cfg!(windows) {
            assert_eq!(recorded, Some(canonical(&config)));
        } else {
            // Unchanged format: the PID alone, as earlier rv and scripts/rv write and read it.
            assert_eq!(std::fs::read_to_string(&pid_file).expect("read"), "4242");
            assert_eq!(recorded, None);
        }
        std::fs::write(&pid_file, "not a pid\n").expect("pid file");
        assert_eq!(read_pid_file(&pid_file), None);
    }

    #[cfg(windows)]
    #[test]
    fn the_windows_probe_sees_the_port_holder_and_the_recorded_config() {
        // This test process is not a server, so the port scan must not take it for one.
        let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = l.local_addr().expect("addr").port();
        assert_eq!(crate::win::pid_listening_on(port), Some(std::process::id()));
        assert!(!platform::is_server_pid(std::process::id()));
        assert!(platform::is_server_name("RustedVINO.EXE"));
        assert!(!platform::is_server_name("rustedvino-x.exe"));
        // runs_config: the recorded config and a process at least as old as the file.
        let dir = tempfile::tempdir().expect("tempdir");
        let config = dir.path().join("config.json");
        std::fs::write(&config, "{}").expect("config");
        let pid_file = dir.path().join("rv.pid");
        let me = std::process::id();
        std::fs::write(&pid_file, pid_file_text(me, &config)).expect("pid file");
        assert!(runs_config(me, &config, &pid_file));
        assert!(!runs_config(me, &dir.path().join("other.json"), &pid_file));
        assert!(!runs_config(me + 4, &config, &pid_file));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_port_scan_finds_this_very_process() {
        // Bind a listener, then ask the /proc scan who holds the port.
        let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = l.local_addr().expect("addr").port();
        assert_eq!(platform::pid_listening_on(port), Some(std::process::id()));
        drop(l);
        assert_eq!(platform::pid_listening_on(port), None);
    }
}
