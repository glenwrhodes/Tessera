# Builds the Windows version of Tessera and packs it into one zip.
#
#   pwsh tools/build_windows.ps1 [-Python .venv\Scripts\python.exe]
#
# Needs a Python with the packages in requirements.txt and requirements-build.txt
# (PyInstaller). Output: build/Tessera-windows.zip, holding a Tessera folder with
# Tessera.exe, everything it needs, the sample macaw and the 800 sample photos.
# No Python is needed to run it. Started with no arguments, Tessera.exe opens
# the viewer on the sample.
#
# Copyright (c) 2026 Tiny Moosh Games Inc. All rights reserved.

param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$work = 'build/work'
$dist = 'build/dist'
$zip = 'build/Tessera-windows.zip'
foreach ($old in $work, $dist, $zip) {
    if (Test-Path $old) { Remove-Item -Recurse -Force $old }
}

# A console program: commands print their results. When Tessera.exe is
# double-clicked it shows its progress while loading, then closes that
# console once the viewer window is up.
& $Python -m PyInstaller --noconfirm --clean --console --name Tessera `
    --distpath $dist --workpath $work --specpath $work run_tessera.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

$app = Join-Path $dist 'Tessera'
if (-not (Test-Path (Join-Path $app 'Tessera.exe'))) { throw "PyInstaller did not produce $app/Tessera.exe" }

Copy-Item -Recurse pictures (Join-Path $app 'pictures')
Copy-Item -Recurse photos (Join-Path $app 'photos')
Copy-Item tools/README-windows.txt (Join-Path $app 'README.txt')

Compress-Archive -Path $app -DestinationPath $zip
$size = [math]::Round((Get-Item $zip).Length / 1MB, 1)
Write-Host "Built $zip ($size MB)"
