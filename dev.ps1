<#
.SYNOPSIS
  Shortcuts for the usual CMake commands. All settings live in CMakePresets.json.

.EXAMPLE
  .\dev build                          # all examples, clang-windows Debug
  .\dev build pbr -Toolchain msvc         # one example
  .\dev run cloth --width 800          # build and run, the rest goes to the example
  .\dev run cloth -Config Release
  .\dev shot pbr --frames 120          # render without a window to screenshots/pbr.png
  .\dev shot particle --preset ship --frames 900  # screenshots/particle_ship.png
  .\dev web cloth                      # build for the browser and open it, see docs/10_web.md
  .\dev web particle --preset ship
  .\dev list                           # examples and presets
  .\dev clean -Toolchain msvc             # delete build/msvc

  Set $env:VGE_TOOLCHAIN to change the default toolchain (a configure preset name).
#>
param(
    [Parameter(Position = 0)] [ValidateSet('build', 'run', 'shot', 'web', 'list', 'clean', 'help')]
    [string] $Command = 'help',
    [Parameter(Position = 1)] [string] $Example,
    [string] $Toolchain = ($env:VGE_TOOLCHAIN ? $env:VGE_TOOLCHAIN : 'clang-windows'),
    [ValidateSet('Debug', 'Release')] [string] $Config = ($Command -eq 'web' ? 'Release' : 'Debug'),
    [Parameter(ValueFromRemainingArguments)] [string[]] $ExampleArgs = @()
)

$ErrorActionPreference = 'Stop'

function Invoke-CMake {
    Write-Host "> cmake $args" -ForegroundColor DarkGray
    & cmake @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Invoke-Build {
    # The build itself re-runs CMake when its files change.
    if (-not (Get-ChildItem "build/$Toolchain/*" -Include build.ninja, *.sln -ErrorAction Ignore)) {
        Invoke-CMake --preset $Toolchain
    }
    $target = $Example ? @('--target', $Example) : @()
    Invoke-CMake --build --preset "$Toolchain-$($Config.ToLower())" @target
}

$examples = (Get-ChildItem "$PSScriptRoot/src/examples" -Directory).Name
Push-Location $PSScriptRoot
try {
    if ($Example -and $Example -notin $examples) {
        throw "Unknown example '$Example'. Available: $($examples -join ', ')"
    }
    switch ($Command) {
        'build' { Invoke-Build }
        'run' {
            if (-not $Example) { throw "Usage: .\dev run <example>. Available: $($examples -join ', ')" }
            Invoke-Build
            $exe = Resolve-Path "build/$Toolchain/bin/$Config/$Example.exe"
            Set-Location build  # imgui.ini is written to the working directory
            & $exe @ExampleArgs
            exit $LASTEXITCODE
        }
        'shot' {
            if (-not $Example) { throw "Usage: .\dev shot <example>. Available: $($examples -join ', ')" }
            Invoke-Build
            New-Item -ItemType Directory -Force screenshots | Out-Null
            # A preset gets its own file: screenshots/particle_ship.png
            $at = [array]::IndexOf($ExampleArgs, '--preset')
            $suffix = $at -ge 0 ? "_$($ExampleArgs[$at + 1])" : ''
            $png = "screenshots/$Example$suffix.png"
            & "build/$Toolchain/bin/$Config/$Example.exe" --headless --screenshot $png @ExampleArgs
            if ($LASTEXITCODE -eq 2) { Write-Warning 'Validation errors, see above' }
            elseif ($LASTEXITCODE -eq 0) { "Saved $png" }
            exit $LASTEXITCODE
        }
        'web' {
            if (-not $Example) { throw "Usage: .\dev web <example>. Available: $($examples -join ', ')" }
            $Toolchain = 'web'
            Invoke-Build
            $query = "example=$Example&args=$([uri]::EscapeDataString($ExampleArgs -join ' '))"
            Start-Process "http://localhost:8092/index.html?$query"
            & python scripts/serve_web.py "build/web/bin/$Config" 8092
        }
        'list' {
            "Examples: $($examples -join ', ')"
            & cmake --list-presets
        }
        'clean' {
            $known = (Get-Content CMakePresets.json -Raw | ConvertFrom-Json).configurePresets |
                Where-Object { -not $_.hidden } | ForEach-Object name
            if ($Toolchain -notin $known) { throw "Unknown preset '$Toolchain'" }
            if (Test-Path "build/$Toolchain") { Remove-Item -Recurse -Force "build/$Toolchain" }
        }
        'help' { Get-Help $PSCommandPath -Examples }
    }
}
finally { Pop-Location }
