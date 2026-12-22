<#
.SYNOPSIS
  Shortcuts for the usual CMake commands. All settings live in CMakePresets.json.

.EXAMPLE
  .\dev build                          # all examples, mingw Debug
  .\dev build pbr -Preset msvc         # one example
  .\dev run cloth --width 800          # build and run, the rest goes to the example
  .\dev run cloth -Config Release
  .\dev list                           # examples and presets
  .\dev clean -Preset msvc             # delete build/msvc

  Set $env:VGE_PRESET to change the default preset.
#>
param(
    [Parameter(Position = 0)] [ValidateSet('build', 'run', 'list', 'clean', 'help')]
    [string] $Command = 'help',
    [Parameter(Position = 1)] [string] $Example,
    [string] $Preset = ($env:VGE_PRESET ? $env:VGE_PRESET : 'mingw'),
    [ValidateSet('Debug', 'Release')] [string] $Config = 'Debug',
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
    if (-not (Get-ChildItem "build/$Preset/*" -Include build.ninja, *.sln -ErrorAction Ignore)) {
        Invoke-CMake --preset $Preset
    }
    $target = $Example ? @('--target', $Example) : @()
    Invoke-CMake --build --preset "$Preset-$($Config.ToLower())" @target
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
            $exe = Resolve-Path "build/$Preset/bin/$Config/$Example.exe"
            Set-Location build  # imgui.ini is written to the working directory
            & $exe @ExampleArgs
            exit $LASTEXITCODE
        }
        'list' {
            "Examples: $($examples -join ', ')"
            & cmake --list-presets
        }
        'clean' {
            $known = (Get-Content CMakePresets.json -Raw | ConvertFrom-Json).configurePresets |
                Where-Object { -not $_.hidden } | ForEach-Object name
            if ($Preset -notin $known) { throw "Unknown preset '$Preset'" }
            if (Test-Path "build/$Preset") { Remove-Item -Recurse -Force "build/$Preset" }
        }
        'help' { Get-Help $PSCommandPath -Examples }
    }
}
finally { Pop-Location }
