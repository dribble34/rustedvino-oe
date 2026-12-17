<#
.SYNOPSIS
    rv-cargo.ps1 - run any cargo command with the OpenVINO build env wired in
    (the Windows twin of scripts/rv-cargo.sh).

.DESCRIPTION
    build.rs links the C++ bridge against OpenVINO, OpenVINO GenAI and the
    tokenizers library, so every LINKING cargo command (build, test, clippy
    --all-targets, build --release) needs to know where they are: OV_GENAI_DIR,
    OV_DIR, OV_TOKENIZERS_DIR and OV_INCLUDE_DIR. This script finds the pip
    wheels, sets all four and runs cargo with your arguments.

    REQUIRES the 2026.4.1 wheels (the vendored GenAI headers are 2026.4.1):
        pip install openvino==2026.4.1 openvino-genai==2026.4.1 openvino-tokenizers==2026.4.1.0
    and the MSVC build tools (Visual Studio 2022 "Desktop development with C++"),
    which cargo finds on its own - no Developer Prompt needed.

    The wheels are found in, in order: RV_OV_VENV (a site-packages directory
    holding openvino_genai\), the active venv (VIRTUAL_ENV), or whatever
    `python` / `py -3` imports. An extracted OpenVINO GenAI archive works too:
    set OV_WIN_DIR to it and this script only runs cargo.

    Nothing has to go on PATH to run what you build: build.rs stages the
    runtime DLLs (and plugins.xml, if one is registered) under target\, and
    cargo puts that directory on PATH for `cargo run` and `cargo test`. For a
    folder you can copy elsewhere, run scripts\stage-windows.ps1 after a
    release build.

.EXAMPLE
    scripts\rv-cargo.ps1 build --release

.EXAMPLE
    scripts\rv-cargo.ps1 test

.EXAMPLE
    scripts\rv-cargo.ps1 clippy --all-targets '--' -D warnings

    PowerShell itself swallows a bare -- on a script's command line: quote it.
#>
$ErrorActionPreference = 'Stop'

# A site-packages directory that holds the GenAI wheel's DLL.
function Test-GenaiSite([string]$Dir) {
    return [bool]$Dir -and (Test-Path -LiteralPath (Join-Path $Dir 'openvino_genai\openvino_genai.dll'))
}

if (-not $env:OV_WIN_DIR) {
    $site = $env:RV_OV_VENV
    if ($site -and -not (Test-GenaiSite $site)) {
        Write-Error "RV_OV_VENV=$site has no openvino_genai\openvino_genai.dll - point it at the site-packages directory that holds openvino_genai\"
    }
    if (-not $site -and $env:VIRTUAL_ENV) {
        $candidate = Join-Path $env:VIRTUAL_ENV 'Lib\site-packages'
        if (Test-GenaiSite $candidate) { $site = $candidate }
    }
    if (-not $site) {
        # `python3` is skipped on purpose: on Windows it is often the Microsoft Store stub.
        $probe = 'import openvino_genai, os; print(os.path.dirname(os.path.dirname(openvino_genai.__file__)))'
        foreach ($python in @(, @('python')) + @(, @('py', '-3'))) {
            if (-not (Get-Command $python[0] -ErrorAction SilentlyContinue)) { continue }
            $pyArgs = @($python | Select-Object -Skip 1) + @('-c', $probe)
            $found = & $python[0] @pyArgs 2>$null
            if ($LASTEXITCODE -eq 0 -and (Test-GenaiSite "$found".Trim())) {
                $site = "$found".Trim()
                break
            }
        }
    }
    if (-not $site) {
        [Console]::Error.WriteLine(@'
error: cannot find an OpenVINO GenAI install.
  Install the wheels:  pip install openvino==2026.4.1 openvino-genai==2026.4.1 openvino-tokenizers==2026.4.1.0
  then activate that venv, or set RV_OV_VENV to its Lib\site-packages directory
  (the one holding openvino_genai\). An extracted OpenVINO GenAI archive works
  too: set OV_WIN_DIR to it.
'@)
        exit 1
    }
    $env:OV_GENAI_DIR = Join-Path $site 'openvino_genai'
    $env:OV_DIR = Join-Path $site 'openvino\libs'
    $env:OV_TOKENIZERS_DIR = Join-Path $site 'openvino_tokenizers\lib'
    # Base OpenVINO headers live in the openvino wheel; override with OV_INCLUDE_DIR if they move.
    if (-not $env:OV_INCLUDE_DIR) { $env:OV_INCLUDE_DIR = Join-Path $site 'openvino\include' }
}

& cargo @args
exit $LASTEXITCODE
