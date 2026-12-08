# Windows test runner.
# Configures (if needed), builds and runs ctest with the MSVC toolchain.
# Windows code paths only. The Linux equivalent is scripts/test.sh, which is
# meant to run on the target machines (written, never executed yet).
# Usage (from the repo root, fresh shell):
#   .\scripts\test.ps1            # windows-release preset
#   .\scripts\test.ps1 windows-debug
param([string]$Preset = "windows-release")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $repo "scripts\env.ps1")
$valid = @("windows-release", "windows-debug")
if ($valid -notcontains $Preset) {
    Write-Error "unknown preset '$Preset' (valid: $($valid -join ', '))"
    exit 1
}
& cmake --preset $Preset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$build = Join-Path $repo ("build\" + $Preset)
& cmake --build $build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& ctest --test-dir $build --output-on-failure
exit $LASTEXITCODE
