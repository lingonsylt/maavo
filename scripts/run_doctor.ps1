# One-command doctor wrapper for Windows targets (second target, Windows 11).
#
# Modes:
#   (default)   real run, with -RequireClean kept: doctor refuses (exit 2)
#               unless the machine is idle.
#   -DryRun     passed through to doctor (no measurements). --require-clean
#               is kept, so on a busy machine this exits 2 with the refusal.
#   -Test       dry run WITHOUT --require-clean: proves the whole plumbing
#               (JSON, summary, raw dir, zip) in any machine state.
#
# The wrapper takes every output path from doctor's machine-readable
# RESULT_JSON= / RESULT_SUMMARY= / RESULT_RAW= lines, checks each path
# exists, and prints RESULT ZIP only after the archive exists, is
# non-empty, and its contents have been listed. Any failure exits
# non-zero with a clear message.
#
# Unverified on Windows. Keep the logic in sync with scripts/run_doctor.sh.
param(
    [string]$Doctor = "",
    [string]$ScratchDir = "",
    [long]$ScratchSizeMb = 0,
    [switch]$DryRun,
    [switch]$Test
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
        exit 1
    }
}

$outDir = Join-Path $repo "doctor_out"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd'T'HHmmss'Z'")
$doctorArgs = @()
if (-not $Test) { $doctorArgs += "--require-clean" }
if ($DryRun -or $Test) { $doctorArgs += "--dry-run" }
$doctorArgs += @("--json", (Join-Path $outDir ("doctor_" + $stamp + ".json")),
                 "--save-raw", (Join-Path $outDir ("doctor_" + $stamp + "_raw")))
if ($ScratchDir -ne "") { $doctorArgs += @("--scratch-dir", $ScratchDir) }
if ($ScratchSizeMb -gt 0) { $doctorArgs += @("--scratch-size-mb", "$ScratchSizeMb") }

Write-Host "Running: $Doctor $($doctorArgs -join ' ')"
# 2>&1 folds doctor's stderr into the captured lines so ErrorActionPreference
# "Stop" does not abort on a native-command stderr write; $LASTEXITCODE still
# carries doctor's real exit code.
$output = & $Doctor @doctorArgs 2>&1
$exit = $LASTEXITCODE
$output | ForEach-Object { Write-Host $_ }
if ($exit -ne 0) {
    Write-Host ""
    if ($exit -eq 2) {
        Write-Host "error: doctor exited 2: the machine was not CLEAN (contaminated or unknown)."
        Write-Host "Stop whatever is using the GPU/CPU (see the reasons above), then run again."
    } else {
        Write-Host "error: doctor exited with code $exit."
    }
    exit $exit
}

function Pick-Result([string]$key, $lines) {
    $value = ""
    foreach ($line in $lines) {
        if ($line -is [string] -and $line.StartsWith($key + "=")) { $value = $line.Substring($key.Length + 1) }
    }
    return $value
}
$jsonPath    = Pick-Result "RESULT_JSON" $output
$summaryPath = Pick-Result "RESULT_SUMMARY" $output
$rawDir      = Pick-Result "RESULT_RAW" $output

if ($jsonPath -eq "")    { Write-Error "doctor printed no RESULT_JSON line; cannot continue."; exit 1 }
if ($summaryPath -eq "") { Write-Error "doctor printed no RESULT_SUMMARY line; cannot continue."; exit 1 }
if ($rawDir -eq "")      { Write-Error "doctor printed no RESULT_RAW line; cannot continue."; exit 1 }
if (-not (Test-Path -LiteralPath $jsonPath -PathType Leaf))    { Write-Error "RESULT_JSON path is not a file: $jsonPath"; exit 1 }
if (-not (Test-Path -LiteralPath $summaryPath -PathType Leaf)) { Write-Error "RESULT_SUMMARY path is not a file: $summaryPath"; exit 1 }
if (-not (Test-Path -LiteralPath $rawDir -PathType Container)) { Write-Error "RESULT_RAW path is not a directory: $rawDir"; exit 1 }

$id = ""
try {
    $profile = Get-Content -LiteralPath $jsonPath -Raw | ConvertFrom-Json
    if ($profile.PSObject.Properties.Name -contains "machine_profile_id") { $id = [string]$profile.machine_profile_id }
} catch {
    Write-Error "cannot read machine_profile_id from $jsonPath : $_"
    exit 1
}
if ($id -notmatch '^[0-9a-f]{16}$') {
    Write-Error "no 16-hex machine_profile_id in $jsonPath (got '$id'); cannot name the zip."
    exit 1
}

$zipDir = Split-Path -Parent $jsonPath
$zipName = "maavo_profile_" + $id + ".zip"
$zipPath = Join-Path $zipDir $zipName
if (Test-Path -LiteralPath $zipPath) {
    Write-Error "$zipPath already exists; remove it first (a run is not overwritten)."
    exit 1
}

# Zip from inside the output directory with relative paths so the archive
# holds the JSON, the summary and the raw tree, not absolute paths.
$items = @()
foreach ($p in @($jsonPath, $summaryPath, $rawDir)) {
    $rel = [System.IO.Path]::GetRelativePath($zipDir, $p)
    if (-not (Test-Path -LiteralPath (Join-Path $zipDir $rel))) {
        Write-Error "zip item vanished before zipping: $p"
        exit 1
    }
    $items += $rel
}

Push-Location $zipDir
try {
    Compress-Archive -Path $items -DestinationPath $zipName
} catch {
    Write-Error "Compress-Archive failed for $zipName : $_"
    exit 1
}
finally {
    Pop-Location
}

$zipItem = Get-Item -LiteralPath $zipPath -ErrorAction SilentlyContinue
if ($null -eq $zipItem -or $zipItem.Length -le 0) {
    Write-Error "$zipPath is missing or empty; not reporting success."
    exit 1
}

Write-Host ""
Write-Host "ZIP contents:"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zipArchive = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
try {
    foreach ($entry in $zipArchive.Entries) { Write-Host $entry.FullName }
} finally {
    $zipArchive.Dispose()
}
Write-Host ""
Write-Host "RESULT ZIP: $zipPath"
Write-Host "Review the archive for private data before sharing."
