param([string]$Spectrum, [string]$State)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$environmentPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $environmentPython)) { throw 'Run Scripts\setup_nmr.ps1 first. See the project README for setup.' }
if (-not $Spectrum) {
    $reference = Join-Path $projectRoot 'Analysis\CL-000\Toolkit\runs\CL-000-092426-gammalactone_PROTON-2-1\validated\spectrum.npz'
    if (Test-Path -LiteralPath $reference -PathType Leaf) {
        $Spectrum = $reference
        if (-not $State) {
            $defaultState = Join-Path $projectRoot 'Scripts\nmrtoolkit_validation\reference_view.json'
            if (Test-Path -LiteralPath $defaultState -PathType Leaf) { $State = $defaultState }
        }
    }
}
$arguments = @('-m', 'nmrtoolkit', 'view')
if ($Spectrum) {
    $file = Get-Item -LiteralPath $Spectrum
    $arguments += $file.FullName
    $annotations = Join-Path $file.DirectoryName 'annotations.json'
    if (Test-Path -LiteralPath $annotations -PathType Leaf) { $arguments += @('--annotations', $annotations) }
}
if ($State) { $arguments += @('--state', $State) }
& $environmentPython @arguments
if ($LASTEXITCODE -ne 0) { throw 'The viewer could not open this spectrum. See the message above.' }
