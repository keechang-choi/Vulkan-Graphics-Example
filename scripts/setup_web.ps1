<#
.SYNOPSIS
  Gets the tools of the web build (docs/10_web.md): Emscripten, and Tint, the
  WGSL compiler of Dawn. Nothing is changed outside of -Directory, apart from
  cmake/WebTools.local.cmake, which tells CMake where they are.

.EXAMPLE
  .\scripts\setup_web.ps1
  .\scripts\setup_web.ps1 -Directory D:\tools\vge-web
#>
param(
    [string] $Directory = (Join-Path ($env:LOCALAPPDATA ?? "$HOME/.local/share") 'vge-web')
)

$ErrorActionPreference = 'Stop'
$emscripten = '7.0.5'
$dawn = 'v20261221.172529'
$dawnCommit = '3cc310ee3f687b57d306d3d855551654abbf1a77'
$system, $sha256 = $IsWindows ? @('windows', 'cb07459011721180887166f912a82487d837a59b9e52838f5f1c2377cad2b310') :
                                @('ubuntu', '1d651b6b26762f310b1585aa91e04f7b19a8b9907745eb22f7ef207c99ef0e74')

$Directory = (New-Item -ItemType Directory -Force $Directory).FullName
$emsdk = Join-Path $Directory 'emsdk'
$tint = Join-Path $Directory "dawn-$dawn"

if (-not (Test-Path $emsdk)) {
    git clone --depth 1 https://github.com/emscripten-core/emsdk.git $emsdk
    if ($LASTEXITCODE -ne 0) { throw 'Could not get emsdk' }
}
$tool = Join-Path $emsdk ($IsWindows ? 'emsdk.bat' : 'emsdk')
foreach ($step in 'install', 'activate') {
    & $tool $step $emscripten
    if ($LASTEXITCODE -ne 0) { throw "emsdk $step failed" }
}

$name = "Dawn-$dawnCommit-$system-latest-Release"
$program = $IsWindows ? 'tint.exe' : 'tint'
if (-not (Test-Path "$tint/bin/$program")) {
    New-Item -ItemType Directory -Force $tint | Out-Null
    $archive = Join-Path $tint "$name.tar.gz"
    Invoke-WebRequest "https://github.com/google/dawn/releases/download/$dawn/$name.tar.gz" -OutFile $archive
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $sha256) { throw "Wrong checksum: $archive" }
    # Only this one program is needed.
    $tar = $IsWindows ? "$env:SystemRoot/System32/tar.exe" : 'tar'
    & $tar -xzf $archive -C $tint --strip-components=1 "$name/bin/$program"
    if ($LASTEXITCODE -ne 0) { throw "Could not unpack $archive" }
    Remove-Item $archive
}

# For scripts/web_assets.py
$venv = Join-Path $Directory 'python'
if (-not (Test-Path $venv)) { python -m venv $venv }
$python = Join-Path $venv ($IsWindows ? 'Scripts/python.exe' : 'bin/python')
& $python -m pip install --quiet pillow numpy
if ($LASTEXITCODE -ne 0) { throw 'Could not install pillow and numpy' }

$cmake = { param($path) $path.Replace('\', '/') }
@"
set(VGE_EMSDK "$(& $cmake $emsdk)")
set(VGE_TINT_DIR "$(& $cmake $tint)/bin")
set(VGE_PYTHON "$(& $cmake $python)")
"@ | Set-Content "$PSScriptRoot/../cmake/WebTools.local.cmake"
"Done. Next: .\dev web triangle"
