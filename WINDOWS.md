# Windows

RustedVINO builds and runs natively on 64-bit Windows 10/11 (`x86_64-pc-windows-msvc`): the
server, the `--supervise` crash-restart wrapper, `rv` (including `rv start` / `rv stop` /
`rv restart`) and `rv pull`. Every device OpenVINO offers on Windows works the same way as on
Linux — CPU, Intel GPU (Arc, Iris Xe, integrated), Intel NPU — and NVIDIA GPUs through the
OpenVINO NVIDIA plugin ([NVIDIA.md](NVIDIA.md)).

This page lists what to install, how to build and run, and where Windows differs from Linux.

> **Status.** The Windows port type-checks and lints clean for the MSVC target, and the CI
> workflow (`.github/workflows/windows.yml`) builds, tests and packages it on a hosted
> Windows runner. It has not been run against Windows GPU/NPU hardware yet; Intel GPU and NPU
> behaviour comes from OpenVINO's own Windows drivers, which Intel ships and supports.

## 1. Prerequisites

* **Rust** ≥ 1.91 (`rustup`, the default `stable-x86_64-pc-windows-msvc` toolchain).
* **Visual Studio 2022 Build Tools** with "Desktop development with C++" (MSVC v143 and a
  Windows SDK). Cargo finds them by itself; no Developer Prompt is needed. MinGW (`-gnu`
  targets) cannot link OpenVINO's MSVC-built DLLs, and the build says so.
* **Python** (a version the wheels support) and the OpenVINO 2026.4.1 wheels (the vendored GenAI headers are
  2026.4.1; the C++ API has no cross-version ABI guarantee):

  ```powershell
  py -3 -m venv C:\ov
  C:\ov\Scripts\Activate.ps1
  pip install openvino==2026.4.1 openvino-genai==2026.4.1 openvino-tokenizers==2026.4.1.0
  ```

  The extracted **OpenVINO GenAI Windows archive** works instead: set `OV_WIN_DIR` to the
  directory that holds `runtime\`.
* GPU / NPU drivers: Intel's Arc & Iris Xe graphics driver and the Intel NPU driver, as for any
  OpenVINO app; for NVIDIA see [NVIDIA.md](NVIDIA.md).
* Text-to-speech with Piper or Kokoro voices needs **espeak-ng** (its Windows installer from the
  espeak-ng releases). The server runs `espeak-ng` from `PATH`, and finds the installer's
  `%ProgramFiles%\eSpeak NG\espeak-ng.exe` without it.

## 2. Build

From the repository, in the venv above (or with `RV_OV_VENV` pointing at its
`Lib\site-packages`):

```powershell
scripts\rv-cargo.ps1 build --release --workspace     # server + rv + rv-pull
scripts\rv-cargo.ps1 test                            # server tests
scripts\rv-cargo.ps1 clippy --all-targets '--' -D warnings
```

`scripts\rv-cargo.ps1` is the twin of `scripts/rv-cargo.sh`: it finds the wheels and sets
`OV_GENAI_DIR`, `OV_DIR`, `OV_TOKENIZERS_DIR` and `OV_INCLUDE_DIR` for `build.rs`. (PowerShell
swallows a bare `--` on a script's command line, so quote it: `'--'`.)

What `build.rs` does differently on Windows:

* compiles the C++ bridge with MSVC (`/EHsc /utf-8 /bigobj /Zc:__cplusplus`, `NOMINMAX`);
* generates `openvino_genai.lib` from `openvino_genai.dll`'s export table, because the GenAI wheel
  ships the DLL without an import library (the archive ships both);
* **stages the runtime**: copies the OpenVINO, GenAI and tokenizers DLLs, `plugins.xml` and
  `cache.json` into one directory under `target\`, which cargo puts on `PATH` for `cargo run`
  and `cargo test`. There is no rpath on Windows; this is what replaces it. `RV_STAGE_DLLS=0`
  skips it. A `plugins.xml` registered later (the NVIDIA plugin) triggers a restage on the next
  build.

## 3. Package a folder that runs anywhere

```powershell
scripts\stage-windows.ps1 -Dest C:\rustedvino
```

copies `rustedvino.exe`, `rv.exe`, `rv-pull.exe`, the staged runtime, `config.example.json`,
`config.keys.example.json`, `templates\` and the docs into one folder. Windows loads DLLs from
the executable's own directory first, so the folder needs nothing on `PATH` (except the CUDA
libraries, for NVIDIA). The CI workflow uploads exactly this folder as an artifact.

## 4. Run

```powershell
cd C:\rustedvino
copy config.example.json config.json      # then edit: models_dir, device, models
.\rv start                                # or: .\rustedvino.exe in a console
.\rv status
.\rv stop
```

* **Config lookup** (the server): `RUSTEDVINO_CONFIG`, then `%LOCALAPPDATA%\RustedVINO\config.json`,
  then `config.json` next to `rustedvino.exe`. `rv` looks at `RUSTEDVINO_CONFIG`, `config.json`
  next to `rv.exe`, then `%LOCALAPPDATA%\RustedVINO\config.json`, and `rv start` passes the one it
  found to the server.
* **Keys file**: `rv start` creates `config.keys.json` with a random admin key if there is none
  (from the system RNG). Windows has no mode `0600`: the file inherits its folder's ACL — keep
  the install under your user profile (or a folder only you can read) rather than a shared one.
* **Log**: `rv start` appends to `rustedvino.log` next to the config, as on Linux.
* **`models_dir`**: plain Windows paths work (`"C:\\models"` in JSON, or `"C:/models"`).
  A relative one (`"./models"`) means the bundle folder: `rv start` runs the server there,
  as the Linux launcher does, wherever you ran `rv` from.

## 5. Stopping, crashes, supervision — how Windows differs

Windows has no `SIGTERM`, so the server listens for these instead; each one starts the same
graceful drain (finish or cut in-flight requests at the drain deadline, tear engines down,
release the devices):

| Stop request | How |
|---|---|
| Ctrl-C / Ctrl-Break | in the server's console |
| `rv stop` | sets the server's named event `Local\RustedVINO-stop-<pid>` (the server creates it at start; rv finds the PID through the port, its PID file or the process list) |
| closing the console window, logoff, shutdown | handled too, but Windows ends the process ~5 s later whatever happens: prefer the two above |

* `rv start` launches the server **detached**: its own hidden console and process group, so
  closing the terminal or pressing Ctrl-C there does not touch it. `rv stop` waits for the drain
  like on Linux (up to 10 min when a model load has to finish first).
* `rustedvino.exe --supervise` works: the supervisor runs the worker and respawns it after a
  crash (with the same backoff and cap); a stop request to the supervisor reaches the worker
  through its stdin pipe (end-of-file = stop). `rv restart` keeps `--supervise` when the old
  server had it.
* **Crashes**: an access violation or other unhandled exception in OpenVINO's C++ code, or an
  `abort()`, writes a report to stderr (into `rustedvino.log` under `rv start`) — exception name
  and code, faulting module + offset, accessed address, and a stack walk as `module.dll+0xOFFSET`
  frames — then the crash proceeds, so Windows Error Reporting / `LocalDumps` still get their
  dump. The "has stopped working" dialog is turned off so a supervised server is respawned
  instead of waiting for a click. Exit codes are NTSTATUS values (`0xC0000005` access violation,
  `0xC0000409` abort / fast-fail) and are named in the supervisor's log.
* **Memory figures** come from `GlobalMemoryStatusEx` / `GetProcessMemoryInfo` (system RAM,
  process private and working set) instead of `/proc`.

## 6. Not on Windows (yet)

* The systemd unit example and `rv stop`'s systemd check are Linux-only; run the server under a
  service wrapper of your choice if you need it as a service. The named stop event lives in the
  session namespace (`Local\`), so `rv stop` reaches a server in the same logon session only — not
  one running as a service in session 0.
* The GPU driver-version readout (OpenCL, shown in the startup log and `rv status`) is Linux-only
  for now: on Windows the list is empty. The supervisor's GPU readiness probe runs on both; a hung
  GPU on Windows is otherwise left to the driver's own TDR recovery.
* The Linux release-bundle scripts are not used on Windows; `scripts\stage-windows.ps1` is the
  Windows bundle.
