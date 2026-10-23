param([Parameter(Mandatory=$true)][string]$Python)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonVersion = & $Python -c 'import sys; print("%s.%s" % sys.version_info[:2])'
if ($LASTEXITCODE -ne 0 -or $pythonVersion -ne '3.12') { throw 'Supply a Python 3.12 executable.' }
$environmentPath = Join-Path $projectRoot '.venv'
if (-not (Test-Path -LiteralPath $environmentPath)) {
    & $Python -m venv $environmentPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project environment.' }
}
$environmentPython = Join-Path $environmentPath 'Scripts\python.exe'
& $environmentPython -m pip install -r (Join-Path $projectRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $environmentPython -m pip install --no-deps -e $projectRoot
if ($LASTEXITCODE -ne 0) { throw 'Toolkit installation failed.' }
& $environmentPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
Write-Output 'Ready. Use .venv\Scripts\python.exe -m nmrtoolkit --help from the project root.'
