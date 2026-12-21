# Proves the packed zip works on its own.
#
#   pwsh tools/verify_package.ps1 [-Zip build/Tessera-windows.zip]
#
# Unzips it into a new empty folder outside the repo and runs the packaged
# Tessera.exe from there with PATH cut down to Windows' own folders, so no
# installed Python can be used:
#   1. check                         must exit 0 and say "check: ok"
#   2. no arguments, TESSERA_HEADLESS everything the double-click start does
#                                    except open the window (that can't be
#                                    shown on a build machine)
#   3. mosaic of the sample          must write a real PNG
#   4. frames --scene build          must write 3 real PNG frames
# Any failure, or a run that hangs, ends this script with a non-zero code.
#
# Copyright (c) 2026 Tiny Moosh Games Inc. All rights reserved.

param([string]$Zip = 'build/Tessera-windows.zip')

$ErrorActionPreference = 'Stop'
$Zip = (Resolve-Path $Zip).Path
$folder = Join-Path ([IO.Path]::GetTempPath()) ("tessera-verify-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $folder | Out-Null
Write-Host "Unzipping $Zip into $folder"
Expand-Archive -Path $Zip -DestinationPath $folder

$app = Join-Path $folder 'Tessera'
$exe = Join-Path $app 'Tessera.exe'
if (-not (Test-Path $exe)) { throw 'The zip does not contain Tessera/Tessera.exe' }
foreach ($needed in 'pictures/macaw.jpg', 'photos') {
    if (-not (Test-Path (Join-Path $app $needed))) { throw "The zip does not contain Tessera/$needed" }
}

$env:PATH = "$env:SystemRoot\system32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"

function Invoke-Packaged([string[]]$Arguments, [string]$WorkingDirectory, [int]$TimeoutSeconds = 300) {
    $out = Join-Path $folder 'stdout.txt'
    $err = Join-Path $folder 'stderr.txt'
    Write-Host "Running Tessera.exe $($Arguments -join ' ')  (in $WorkingDirectory)"
    $start = @{ FilePath = $exe; WorkingDirectory = $WorkingDirectory; PassThru = $true; NoNewWindow = $true
                RedirectStandardOutput = $out; RedirectStandardError = $err }
    if ($Arguments.Count) { $start.ArgumentList = $Arguments }
    $process = Start-Process @start
    $null = $process.Handle     # keeps the exit code readable after it ends
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        $process.Kill()
        throw "Tessera.exe was still running after $TimeoutSeconds seconds"
    }
    $output = (Get-Content $out -Raw -ErrorAction SilentlyContinue) + (Get-Content $err -Raw -ErrorAction SilentlyContinue)
    if ($output) { Write-Host $output.TrimEnd() }
    if ($process.ExitCode -ne 0) { throw "Tessera.exe exited with code $($process.ExitCode)" }
    return "$output"
}

function Assert-Png([string]$Path) {
    if (-not (Test-Path $Path)) { throw "$Path was not written" }
    $bytes = [IO.File]::ReadAllBytes($Path)
    $signature = [byte[]](0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)
    if ($bytes.Length -lt 1000 -or (Compare-Object $bytes[0..7] $signature)) { throw "$Path is not a PNG image" }
}

# 1. check, run from the unpacked app folder.
$output = Invoke-Packaged @('check') $app
if ($output -notmatch 'check: ok' -or $output -notmatch '800 photos') { throw 'check did not report ok with the 800 sample photos' }

# 2. The no-arguments start, from a different folder, without the window.
$env:TESSERA_HEADLESS = '1'
$output = Invoke-Packaged @() $folder
Remove-Item Env:TESSERA_HEADLESS
if ($output -notmatch 'viewer ready' -or $output -notmatch 'Tk library found') { throw 'The no-arguments start did not get the viewer ready' }

# 3. A mosaic of the sample.
$png = Join-Path $folder 'mosaic.png'
$null = Invoke-Packaged @('mosaic', (Join-Path $app 'pictures/macaw.jpg'), (Join-Path $app 'photos'), '--out', $png) $folder
Assert-Png $png

# 4. A few frames of the build scene.
$frames = Join-Path $folder 'frames'
$null = Invoke-Packaged @('frames', $frames, '--scene', 'build', '--max-frames', '3') $folder
$written = @(Get-ChildItem $frames -Filter 'frame_*.png')
if ($written.Count -ne 3) { throw "Expected 3 frames, found $($written.Count)" }
foreach ($frame in $written) { Assert-Png $frame.FullName }

Remove-Item -Recurse -Force $folder
Write-Host 'Package OK: check, the headless start, a mosaic and 3 frames all ran from the unzipped copy without Python'
