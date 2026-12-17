<#
.SYNOPSIS
    stage-windows.ps1 - turn a Windows release build into a folder that runs on
    its own (the Windows bundle).

.DESCRIPTION
    Copies into one folder:
      * rustedvino.exe, and rv.exe / rv-pull.exe when they were built
        (`scripts\rv-cargo.ps1 build --release --workspace`);
      * the OpenVINO, GenAI and tokenizers DLLs, plugins.xml and cache.json
        that build.rs staged (target\<profile>\build\rustedvino-*\out\ov-runtime):
        Windows looks for DLLs next to the .exe first, so nothing goes on PATH;
      * config.example.json, config.keys.example.json, templates\ and the docs.

    Then, in that folder: copy config.example.json to config.json, edit it, and
    run `rv start` (or rustedvino.exe in a console; Ctrl-C stops it cleanly).

    NVIDIA GPUs: register the OpenVINO NVIDIA plugin BEFORE the release build
    (scripts\register-nvidia-plugin.py --copy), so the plugin and its
    plugins.xml entry are staged with the rest. The CUDA, cuDNN and cuTENSOR
    DLLs it loads are NOT copied: install them and put their bin directories on
    PATH (see NVIDIA.md).

.PARAMETER Dest
    The folder to create or refresh. Default: dist\rustedvino-windows.

.PARAMETER Profile
    The cargo profile that was built. Default: release.

.PARAMETER TargetDir
    Cargo's target directory. Default: $env:CARGO_TARGET_DIR, else target.

.EXAMPLE
    scripts\rv-cargo.ps1 build --release --workspace
    scripts\stage-windows.ps1 -Dest C:\rustedvino
#>
param(
    [string]$Dest = 'dist\rustedvino-windows',
    [string]$Profile = 'release',
    [string]$TargetDir = $(if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { 'target' })
)
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
if (-not [System.IO.Path]::IsPathRooted($TargetDir)) { $TargetDir = Join-Path $repo $TargetDir }
$out = Join-Path $TargetDir $Profile

$server = Join-Path $out 'rustedvino.exe'
if (-not (Test-Path -LiteralPath $server)) {
    [Console]::Error.WriteLine("error: no $server - build first: scripts\rv-cargo.ps1 build --release --workspace")
    exit 1
}

# The runtime build.rs staged for this profile. Several build directories can exist (one per
# build-script hash); the most recently written one belongs to the build that made the .exe.
# Cargo's layout: build\rustedvino-<hash>\out, or build\rustedvino\<hash>\out since Rust 1.100.
$buildDir = Join-Path $out 'build'
$outDirs = @(
    Get-ChildItem -Path $buildDir -Directory -Filter 'rustedvino-*' -ErrorAction SilentlyContinue
    Get-ChildItem -Path (Join-Path $buildDir 'rustedvino') -Directory -ErrorAction SilentlyContinue
)
$runtime = $outDirs |
    ForEach-Object { Join-Path $_.FullName 'out\ov-runtime' } |
    Where-Object { Test-Path -LiteralPath (Join-Path $_ 'openvino.dll') } |
    Sort-Object { (Get-Item -LiteralPath (Join-Path $_ 'openvino.dll')).LastWriteTimeUtc } -Descending |
    Select-Object -First 1
if (-not $runtime) {
    [Console]::Error.WriteLine("error: no staged OpenVINO runtime under $buildDir (rustedvino-*\out\ov-runtime or rustedvino\*\out\ov-runtime) - was the build run with RV_STAGE_DLLS=0?")
    exit 1
}

New-Item -ItemType Directory -Force -Path $Dest | Out-Null

Copy-Item -LiteralPath $server -Destination $Dest -Force
foreach ($tool in 'rv.exe', 'rv-pull.exe') {
    $path = Join-Path $out $tool
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination $Dest -Force
    } else {
        Write-Warning "$tool was not built - build with --workspace to ship it"
    }
}

$runtimeFiles = Get-ChildItem -LiteralPath $runtime -File
$runtimeFiles | Copy-Item -Destination $Dest -Force

$scripts = Join-Path $repo 'scripts'
Copy-Item -LiteralPath (Join-Path $scripts 'dist.example.config.json') -Destination (Join-Path $Dest 'config.example.json') -Force
Copy-Item -LiteralPath (Join-Path $scripts 'dist.example-keys.json') -Destination (Join-Path $Dest 'config.keys.example.json') -Force
Copy-Item -LiteralPath (Join-Path $scripts 'register-nvidia-plugin.py') -Destination $Dest -Force
Copy-Item -LiteralPath (Join-Path $repo 'templates') -Destination $Dest -Recurse -Force
foreach ($doc in 'README.md', 'CONFIG.md', 'WINDOWS.md', 'NVIDIA.md', 'LICENSE', 'THIRD-PARTY.md') {
    $path = Join-Path $repo $doc
    if (Test-Path -LiteralPath $path) { Copy-Item -LiteralPath $path -Destination $Dest -Force }
}

$nvidia = $runtimeFiles | Where-Object { $_.Name -like 'openvino_nvidia_gpu_plugin*.dll' }
Write-Host "staged $Dest"
Write-Host "  server   : rustedvino.exe ($((Get-Item -LiteralPath $server).Length / 1MB -as [int]) MB)"
Write-Host "  runtime  : $($runtimeFiles.Count) files from $runtime"
if ($nvidia) {
    Write-Host "  NVIDIA   : $($nvidia.Name) (needs the CUDA, cuDNN and cuTENSOR DLLs on PATH)"
} else {
    Write-Host "  NVIDIA   : no plugin staged (scripts\register-nvidia-plugin.py --copy, then rebuild)"
}
Write-Host "next: copy config.example.json to config.json in $Dest, edit it, then run rv start there"
