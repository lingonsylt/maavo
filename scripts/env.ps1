# Windows development environment for maavo.
# User-level only: no installs, no admin, no system settings. Loads the
# existing VS 2019 Build Tools compiler environment and puts the CMake/Ninja
# that ship with those Build Tools on PATH. Run from a fresh shell:
#   . .\scripts\env.ps1
$ErrorActionPreference = "Stop"

$vsRoot = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
if (-not (Test-Path $vsRoot)) {
    Write-Error "VS Build Tools not found at $vsRoot - report 'unavailable', do not install anything system-wide."
    return
}
$vcvars = Join-Path $vsRoot "VC\Auxiliary\Build\vcvars64.bat"
$cmakeDir = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
$ninjaDir = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
if (-not (Test-Path $vcvars)) {
    Write-Error "vcvars64.bat not found at $vcvars"
    return
}

$bat = @"
@echo off
call "$vcvars" >nul 2>&1
set
"@
$batFile = Join-Path $env:TEMP "maavo_vcvars_env.bat"
Set-Content -Path $batFile -Value $bat -Encoding ASCII
$lines = & cmd.exe /c "`"$batFile`""
foreach ($line in $lines) {
    if ($line -match "^([^=]+)=(.*)$") {
        Set-Item -Path ("Env:" + $matches[1]) -Value $matches[2]
    }
}
Remove-Item $batFile -Force -ErrorAction SilentlyContinue
$env:PATH = "$cmakeDir;$ninjaDir;" + $env:PATH

Write-Output "maavo dev environment ready."
foreach ($tool in @("cmake", "ninja", "cl")) {
    $cmd = Get-Command $tool -ErrorAction SilentlyContinue
    if ($cmd) { Write-Output ("  {0,-6} {1}" -f $tool, $cmd.Source) }
    else      { Write-Output ("  {0,-6} unavailable: not on PATH" -f $tool) }
}
