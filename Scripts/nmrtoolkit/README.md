# LLM4NMR toolkit

Small independent Python tools for JEOL proton FIDs, magnitude COSY/HMBC,
multiplicity-edited HSQC, measurements, figures, and an interactive spectrum viewer.

For signed HSQC, add a `phase` block to the processing recipe and calibrate the
sign against known peaks. See the [processing guide](../../Docs/nmrtoolkit/HSQC_PROCESSING.md)
and [mathematical and acquisition basis](../../Docs/nmrtoolkit/HSQC_THEORY.md).

For detailed numerical workflows and the division between analysis decisions
and code, see the [¹H/2D workflow, function guide and code review](../../Docs/nmrtoolkit/PROTON_PROCESSING.md).
It includes a [worked apodization comparison](../../Docs/nmrtoolkit/PROTON_PROCESSING.md#apodization-comparison-before-selecting-a-recipe)
before selecting 1D line broadening, with saved trials, noise/width/J/area checks
and distinct assistant/code responsibilities.

See the [2D workflow section](../../Docs/nmrtoolkit/PROTON_PROCESSING.md#6-typical-2d-workflows-in-this-project)
for COSY/HSQC/HMBC processing, reference choices, and correlation/strip extraction.

The lab workspace holds the acquisition files, recipes, validation records
and viewer states for the experimental examples below. A fresh clone can
run the [signed HSQC tests with generated data](../../Docs/nmrtoolkit/HSQC_PROCESSING.md#verification-with-generated-data).
See [Environment and verification](#environment-and-verification) for setup.

## Start here

Run commands from `C:\CodexLocalProjects\LLM4NMR` in PowerShell. The project
environment is already installed; activation is unnecessary.

For the shortest start, run `.\Scripts\open_nmr_viewer.ps1`. It opens the
validated reference at the useful 1.9–4.6 ppm region, with labels. Pass
`-Spectrum PATH_TO_SPECTRUM.npz` to open another processed spectrum.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit --help
.\.venv\Scripts\python.exe -m nmrtoolkit inspect RawSpectra\CL-000-092426-gammalactone_PROTON-2-1.jdf

# Open the validated reference with its labels.
$spectrum = 'Analysis\CL-000\Toolkit\runs\CL-000-092426-gammalactone_PROTON-2-1\validated\spectrum.npz'
$labels = 'Analysis\CL-000\Toolkit\runs\CL-000-092426-gammalactone_PROTON-2-1\validated\annotations.json'
.\.venv\Scripts\python.exe -m nmrtoolkit view $spectrum --annotations $labels
```

Supply several spectrum paths to `view` for 1D overlays. Use a COSY spectrum path
or an HSQC/HMBC spectrum path alone for the 2D viewer. `--state saved_view.json` restores saved labels and display
settings after verifying that the numerical spectra match.

## Processing and measurement

Six example recipes live in the reaction `Toolkit` directories:
gamma-butyrolactone, IntendedCrude2, AqInMeOD2, OrgExtract2InMeOD, and the two
companion COSY acquisitions. Recipe source paths are relative to the recipe file,
so they are independent of the command's working directory.

```powershell
# Creates a fresh timestamped run; prints its directory.
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe Analysis\CL-000\Toolkit\gammalactone.json
.\.venv\Scripts\python.exe -m nmrtoolkit measure "$run\spectrum.npz" --recipe Analysis\CL-000\Toolkit\gammalactone.json
.\.venv\Scripts\python.exe -m nmrtoolkit plot "$run\spectrum.npz" --region 1.9 4.6 --annotations "$run\annotations.json" --out gamma_region.pdf
```

Recipes are checked strictly: an unknown or misspelled key at any level raises an
error naming it. `measure` and `correlate` read the `measurements` / `correlations`
block of a processing recipe (required there) or of a file containing only that
block; a file with neither `mode` nor that key is read as the block itself.

`--run NAME` names a processing run; `--out NEW_DIRECTORY` selects an explicit
destination. Existing run directories and output files are refused, including
viewer state files. Choose a new name to retain alternative processing choices.
`failed.json` marks interrupted/failed processing, and `completed.json` marks a
fully exported run. A failed run must not be treated as a completed result.

Each run contains the processed spectrum, complex intermediate stages, source
hash/acquisition metadata, complete processing recipe, dependency versions,
annotations, and inspection figures. 1D CSV intensity is always arbitrary units;
normalized proton counts are separate measurement columns. Measurement outputs
include raw, baseline, and net areas, integration-background figures, sensitivity
results, fit components/residuals, and peak tables.

## Absolute qNMR calibration

Use `calibrate_qnmr` with analyte and standard areas measured on the same
scale. Enter the mass of standard delivered to the sample in **grams**.
In this example, the analyte has three times the TMB aromatic area per proton.

```python
from nmrtoolkit.quantification import calibrate_qnmr

result = calibrate_qnmr(
    area=60, protons=2, molecular_weight_g_mol=200,
    standard_mass_g=0.001, standard_mw_g_mol=168.19, purity=1.0,
    standard_signals={"TMB Ar": {"area": 30, "protons": 3},
                      "TMB OMe": {"area": 90, "protons": 9}},
    reference="TMB Ar", standard_name="TMB",
    dose_source="Example dose of 0.001 g TMB delivered in solution",
    sample_basis="Entire aliquot in tube A",
)
print(result["mg"], result["umol"])  # Approximately 3.57 mg (17.84 µmol).
```

The selected resonance supplies the reported amount. `per_standard` gives the
amount from each standard resonance so you can check their agreement. For a
signal with an unknown proton count, use `quantity_basis="proton_equivalents"`
and `protons=1`, and omit the molecular weight.

## Local phase and line-shape comparison

Profile fits and complex phase anchors accept `td`, `dt`, and `tt`. Enter the
couplings in the order of the letters. For a triplet of doublets split by
7.8 Hz and 1.7 Hz, use `multiplicity="td"` and `j_hz=[7.8, 1.7]`.

Use `compare_lineshapes` to see how choosing a Lorentzian or Voigt profile
affects a fitted area. For example, given a processed `spectrum` with an
isolated triplet near 2.00 ppm:

```python
from nmrtoolkit.measurements import compare_lineshapes

comparison = compare_lineshapes(spectrum, {
    "region": [1.96, 2.04],
    "components": [{"label": "triplet", "center_ppm": 2.00,
                    "center_bounds_ppm": [1.996, 2.004],
                    "multiplicity": "t", "j_hz": [7.0],
                    "fwhm_hz": 1.0, "gaussian_fwhm_hz": 0.4}],
}, phase_anchor={"center": 2.00, "width": 0.035,
                 "kind": "t", "j_hz": [7.0]})
print(comparison["comparison"])
```

Both fits use the same phase correction, fit window, and exclusions. The
comparison gives the percent change from Lorentzian to Voigt for the full
model area and the area inside the included window. Inspect the residuals and
warnings in `fits` and the anchor diagnostics in `local_phase` before using
the area. Use `fit_local_lineshape` to fit a single model.

## Viewer controls

- Use the normal toolbar to zoom, pan, return Home, move Back/Forward, or export.
- Drag on the small overview to focus a region, or enter exact ppm limits.
- Fit Y rescales the visible 1D region. In overlays, click legend entries to hide
  traces; choose an area-normalization region and a vertical offset explicitly.
- Add point labels with Text and Place/move, or use Label view to label the
  focused region. Use the label number to edit or delete it. Save/Load retains
  the display session, including optional confidence metadata from JSON.
- In 2D, select a rectangle, set independent F2/F1 limits, change contour level,
  or switch between the schedule-expanded and reconstructed maps.
- Axes display high ppm on the left; the inverted 2D F1 axis increases downward. Changes to labels, scale,
  or view limits never modify the numerical spectra used for measurement.

The inspected COSY runs are named `validated-display`. Their recipes record
lower contour thresholds and a starting ring-region view because strong solvent
diagonals overwhelm the weak ring correlations at a generic 2% threshold.
The fraction is always relative to the full map maximum and is stated on the
figure; it stays fixed during zooming. `plot --contour-fraction NUMBER` overrides
it explicitly. `plot_options` in a recipe supplies `map_name`,
`contour_fraction`, and the viewer's initial `region` without changing data.

Viewer normalization divides by the **raw signed regional area**, without local
baseline subtraction. This is a display convenience, not quantitative analysis;
use `measure` with declared baseline flanks for reported ratios. Full resolution
is retained. Long filenames identify acquisitions; labels describe observations
or hypotheses and do not automatically establish identity.

## Recipe choices and scientific limits

- `skip`, broadening in Hz, FFT size, and reference windows must be checked for
  the acquisition. The current examples' skip of 20 is not a universal JEOL rule.
- `phase.method` is `acme` or `manual` (`p0_deg`, `p1_deg`). Automatic phasing is
  an initial estimate. Configured complex multiplet fits refine phase; bad fits
  and disagreeing phase anchors fail with a review message. Anchor coordinates
  use the final referenced ppm axis; the reference fit's center uses the raw axis.
- Reference `kind` supports `s`, `d`, `t`, `q`, `q5`, `dd`, `td`, `dt`, and `tt`. `q5` is the residual
  MeOD/DMSO **1:2:3:2:1** pattern. It is distinct from a proton quintet's binomial
  pattern. The MeOD regression deliberately excludes ordinary methanol.
- Optional polynomial baseline correction fits only declared quiet regions.
  Integration needs two explicit bracketing baseline regions. Excluded overlaps
  are recorded and plotted. Boundary sensitivity changes the integration and
  normalization-reference windows together while retaining baseline anchors.
- Fits use first-order Lorentzian/Voigt components and a local linear baseline.
  J values vary unless `fixed_j` is true. Fitted model areas extrapolate tails and
  are not interchangeable with window integrals. Fit quality is not identity
  confirmation; overlapping or broadened lines can admit competing models.
- COSY validates storage planes, padded rows, physical sampling times, and axis
  signs. It keeps the grid FFT and two FISTA reconstructions with no symmetry
  imposed. Reconstruction and zero filling do not improve native resolution.
  Weak one-sided spots and solvent streaks are not automatically assigned.
- Edited P/N HSQC supports NUS and uniform sampling with `mode: "hsqc"`
  and a calibrated `phase` block. The processor checks the pulse encoding,
  applies the specified receiver-delay correction, and retains signed absorption
  and quadrature-norm comparison maps. NUS recipes that omit `phase` select
  legacy magnitude processing. Two-plane HMBC NUS (`mode: "hmbc"`) produces
  magnitude maps. All paths record the axis references. Withdrawn
  `CL-022-090926-1Col11to12` datasets are excluded from command processing.
  Reference/unknown labels retain the project's confidence language.

## Report figures and Python helpers

`plotting.report_spectrum` draws one continuous-axis 1D panel scaled so a named
reference peak is 100, states that reference on the plot, and marks vertical
clipping. Use the same reference for detail panels so they share one scale:

```python
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nmrtoolkit.plotting import report_spectrum
from nmrtoolkit.storage import load_spectrum

s = load_spectrum("processed/final/spectrum.npz")
labels = [{"ppm": 3.767, "text": "TMB OMe"}, {"ppm": 0.911, "text": "U1"}]
fig, axes = plt.subplots(2, 1, figsize=(14, 9), layout="constrained")
_, full = report_spectrum(s, [3.75, 3.78], "TMB OMe", region=[-0.2, 8.2], labels=labels, ax=axes[0])
_, detail = report_spectrum(s, [3.75, 3.78], "TMB OMe", region=[3.3, 5.2], ymax=15, ax=axes[1])
fig.savefig("figures/overview.png", dpi=200)
open("figures/normalization.json", "x").write(json.dumps([full, detail], indent=2))
```

Lower-level helpers for reaction scripts: `reading.parse_jdf` (raw bytes and
nmrglue header), `cosy.find_reference_peak`, `measurements.integrate_region`,
`measurements.flank_baseline`, `measurements.included_segments` and
`measurements.fit_lineshape` (one `fits` entry of a measurement recipe).

## Importing other processed data

Construct a spectrum explicitly, then save it in the toolkit format. No old
script, automatic guessing of axis units, or pickle object is required:

```python
import numpy as np
from nmrtoolkit import Spectrum1D, Spectrum2D
from nmrtoolkit.storage import save_spectrum

# All axes below are ppm; observation frequencies are MHz.
one = Spectrum1D(ppm, real + 1j*imag, obs_mhz=500.13,
                 metadata={"source": "explicit processed array export"})
save_spectrum("new_1d.npz", one)

# HSQC rows are F1/carbon, columns F2/proton. Signed data stays signed.
two = Spectrum2D(proton_ppm, carbon_ppm, {"processed": intensity},
                 500.13, 125.77, "1H", "13C",
                 metadata={"source": "vendor processed HSQC", "processing": "record actual settings here"})
save_spectrum("new_hsqc.npz", two)
```

The constructors validate finite values, array sizes, and monotonic axes. They
reorder descending input axes together with their data into ascending storage;
plotting reverses the displayed axes. NPZ uses `allow_pickle=False`.

## Environment and verification

Python 3.12; dependency versions are pinned in the project metadata and the full
`requirements-lock.txt`. QtAgg uses PySide6-Essentials because the bundled Python's
Tcl/Tk initialization was unusable. Processing and headless plots do not import Qt.

```powershell
# To rebuild, supply a Python 3.12 executable; no global packages are changed.
.\Scripts\setup_nmr.ps1 -Python 'C:\path\to\Python312\python.exe'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover numerical primitives, malformed input, integrals and fits,
storage, display-only state, and Qt rendering. The signed HSQC tests generate
FIDs and metadata in memory. Additional decoder comparisons run when their
local source spectra and audit arrays are available.

Libraries: [nmrglue](https://github.com/jjhelmus/nmrglue),
[SciPy](https://docs.scipy.org/doc/scipy/),
[Matplotlib](https://matplotlib.org/stable/users/explain/figure/backends.html).
The small COSY solver minimizes measured-row error plus complex L1 sparsity;
nmrglue's NUS grid expansion is not a reconstruction solver for this acquisition.
