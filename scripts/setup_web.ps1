<#
.SYNOPSIS
  Gets the tools of the web build (docs/10_web.md): Emscripten, Tint, the WGSL
  compiler of Dawn, and slangc for the Slang shaders. Nothing is changed outside of -Directory, apart from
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
$system, $dawnHash = $IsWindows ? @('windows', 'cb07459011721180887166f912a82487d837a59b9e52838f5f1c2377cad2b310') :
                                  @('ubuntu', '1d651b6b26762f310b1585aa91e04f7b19a8b9907745eb22f7ef207c99ef0e74')
$slang = '2026.24.2'
$slangSystem, $slangHash = $IsWindows ? @('windows', 'b02d0ed88d9268734266d41f42b9b813aa55df7aef0d7356bce8f27eaf14bf60') :
                                        @('linux', '3f44ec49175057f46ec4391d632c0ee32088e44c84b621694f744684cf39bafc')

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

# Unpacks a .tar.gz into $to, unless $program is already there.
function Get-Archive($url, $sha256, $to, $program, $tarArguments) {
    if (Test-Path "$to/$program") { return }
    New-Item -ItemType Directory -Force $to | Out-Null
    $archive = Join-Path $to 'download.tar.gz'
    Invoke-WebRequest $url -OutFile $archive
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $sha256) { throw "Wrong checksum: $archive" }
    $tar = $IsWindows ? "$env:SystemRoot/System32/tar.exe" : 'tar'
    & $tar -xzf $archive -C $to @tarArguments
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$to/$program")) { throw "Could not unpack $archive" }
    Remove-Item $archive
}
$exe = $IsWindows ? '.exe' : ''
$name = "Dawn-$dawnCommit-$system-latest-Release"
# Only this one program is needed.
Get-Archive "https://github.com/google/dawn/releases/download/$dawn/$name.tar.gz" $dawnHash `
    $tint "bin/tint$exe" @('--strip-components=1', "$name/bin/tint$exe")
$slangDirectory = Join-Path $Directory "slang-$slang"
Get-Archive "https://github.com/shader-slang/slang/releases/download/v$slang/slang-$slang-$slangSystem-x86_64.tar.gz" $slangHash `
    $slangDirectory "bin/slangc$exe" @()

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
set(VGE_SLANG_DIR "$(& $cmake $slangDirectory)/bin")
"@ | Set-Content "$PSScriptRoot/../cmake/WebTools.local.cmake"
"Done. Next: .\dev web triangle"
