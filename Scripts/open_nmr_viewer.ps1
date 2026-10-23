param([string]$Spectrum, [string]$State)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$environmentPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $environmentPython)) { throw 'Run setup_nmr.ps1 first.' }
if (-not $Spectrum) {
    $Spectrum = Join-Path $projectRoot 'Analysis\CL-000\Toolkit\runs\CL-000-092426-gammalactone_PROTON-2-1\validated\spectrum.npz'
    if (-not $State) {
        $defaultState = Join-Path $projectRoot 'Scripts\nmrtoolkit_validation\reference_view.json'
        if (Test-Path -LiteralPath $defaultState) { $State = $defaultState }
    }
}
$arguments = @('-m', 'nmrtoolkit', 'view', $Spectrum)
$annotations = Join-Path (Split-Path -Parent $Spectrum) 'annotations.json'
if (Test-Path -LiteralPath $annotations) { $arguments += @('--annotations', $annotations) }
if ($State) { $arguments += @('--state', $State) }
& $environmentPython @arguments
if ($LASTEXITCODE -ne 0) { throw 'The viewer could not open this spectrum. See the message above.' }
