# One-command doctor wrapper for Windows targets.
# Idle checking is done by doctor itself: --require-clean makes doctor run
# its contention probes first and abort (exit code 2) when the machine is
# not clean. This wrapper then zips the JSON + readable summary + raw
# captures into one file named with the machine profile id.
#
# NOTE: written on the development system, never executed on a target. [UNVERIFIED]
param(
    [string]$Doctor = "",
    [string]$ScratchDir = "",
    [long]$ScratchSizeMb = 0
)

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent

if ($Doctor -eq "") {
    $candidates = @(
        (Join-Path $repo "build\windows-release\doctor.exe"),
        (Join-Path $repo "build\windows-release\Release\doctor.exe"),
        (Join-Path $repo "build\windows-debug\doctor.exe")
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) { $Doctor = $cand; break }
    }
    if ($Doctor -eq "") {
        Write-Error ("doctor.exe not found. Build it first:`n" +
            "  . .\scripts\env.ps1`n" +
            "  cmake --preset windows-release`n" +
            "  cmake --build build\windows-release")
    }
}

$outDir = Join-Path $repo "doctor_out"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$jsonPath = Join-Path $outDir ("run_" + $stamp + ".json")
$rawDir = Join-Path $outDir ("run_" + $stamp + "_raw")

$doctorArgs = @("--require-clean", "--json", $jsonPath, "--save-raw", $rawDir)
if ($ScratchDir -ne "") { $doctorArgs += @("--scratch-dir", $ScratchDir) }
if ($ScratchSizeMb -gt 0) { $doctorArgs += @("--scratch-size-mb", "$ScratchSizeMb") }

Write-Host "Running: $Doctor $($doctorArgs -join ' ')"
$output = & $Doctor @doctorArgs
$output | ForEach-Object { Write-Host $_ }
$exit = $LASTEXITCODE
if ($exit -ne 0) {
    Write-Host ""
    Write-Host "doctor exited with code $exit."
    if ($exit -eq 2) {
        Write-Host "The machine was not CLEAN (contaminated or unknown)."
        Write-Host "Stop whatever is using the GPU/CPU (see the reasons above), then run this script again."
    }
    exit $exit
}

# Machine profile id from doctor's line: "doctor: profile id <id>, target tags: ..."
$id = "unknown_id"
foreach ($line in $output) {
    if ($line -match "profile id ([0-9a-f]{16})") { $id = $Matches[1]; break }
}

$base = [System.IO.Path]::GetFileNameWithoutExtension($jsonPath)
$summaryPath = Join-Path $outDir ($base + ".txt")
$zipPath = Join-Path $outDir ("maavo_profile_" + $id + ".zip")
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }

$toZip = @($jsonPath)
if (Test-Path $summaryPath) { $toZip += $summaryPath }
else { Write-Warning "summary file not found: $summaryPath" }
if (Test-Path $rawDir) { $toZip += $rawDir }
else { Write-Warning "raw dir not found: $rawDir" }

Compress-Archive -Path $toZip -DestinationPath $zipPath
Write-Host ""
Write-Host "RESULT ZIP: $zipPath"
Write-Host "Review the archive for private data before sharing."