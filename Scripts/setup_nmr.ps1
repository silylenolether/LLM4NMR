param([Parameter(Mandatory=$true)][string]$Python, [switch]$Reports)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$checkPython = 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)'
& $Python -c $checkPython
if ($LASTEXITCODE -ne 0) { throw 'Supply a 64-bit Python 3.12 executable.' }
$environmentPath = Join-Path $projectRoot '.venv'
if (-not (Test-Path -LiteralPath $environmentPath)) {
    & $Python -m venv $environmentPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project environment.' }
}
$environmentPython = Join-Path $environmentPath 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $environmentPython)) {
    throw 'The existing .venv has no Windows Python executable. Move it aside and rerun setup.'
}
& $environmentPython -c $checkPython
if ($LASTEXITCODE -ne 0) { throw 'The existing .venv needs 64-bit Python 3.12. Move it aside and rerun setup.' }
& $environmentPython -m pip install -r (Join-Path $projectRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$installTarget = if ($Reports) { "${projectRoot}[reports]" } else { $projectRoot }
# Setuptools interprets braces in some Windows temp paths as format fields.
# Build inside the environment and restore the caller's temp settings afterwards.
$previousTempDir = $env:TMPDIR
try {
    $env:TMPDIR = $environmentPath
    & $environmentPython -m pip install -e $installTarget
    if ($LASTEXITCODE -ne 0) { throw 'Toolkit installation failed.' }
} finally {
    $env:TMPDIR = $previousTempDir
}
& $environmentPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
Write-Output 'Ready. Use .venv\Scripts\python.exe -m nmrtoolkit --help from the project root.'
