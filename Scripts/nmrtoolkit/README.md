# LLM4NMR toolkit

Small independent Python tools for JEOL proton FIDs, magnitude COSY/HMBC,
multiplicity-edited HSQC, measurements, figures, and an interactive spectrum viewer.

Use [forward prediction](../../Docs/nmrtoolkit/SHIFT_PREDICTION.md) to generate
¹H/¹³C shifts and a shift-labelled 2D structure (`nmrtoolkit.structure_figure.draw_shift_structures`)
for a proposed structure from SMILES or MOL/SDF.

For signed HSQC, add a `phase` block to the processing recipe and calibrate the
sign against known peaks. See the [signed HSQC processing guide](../../Docs/nmrtoolkit/HSQC_PROCESSING.md).

For agent-facing processing workflows, recipe schemas, and review checks:
- [1D ¹H processing and measurement](../../Docs/nmrtoolkit/PROTON_PROCESSING.md)
- [2D COSY, HMBC, legacy HSQC, and correlation extraction](../../Docs/nmrtoolkit/2D_PROCESSING.md)

The lab workspace holds the acquisition files, recipes, validation records
and viewer states for the experimental examples below. A fresh clone can
run the [signed HSQC verification tests](../../Docs/nmrtoolkit/HSQC_PROCESSING.md#3-outputs-and-review-checks).
See [Environment and verification](#environment-and-verification) for setup.

## Start here

From the repository root in PowerShell, complete the
[environment setup](#environment-and-verification) once. To see the commands
and open the viewer on a fresh clone, run:

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit --help
.\Scripts\open_nmr_viewer.ps1
```

The viewer requires a graphical desktop. The launcher opens a synthetic ¹H
demo on a fresh clone and uses the saved GBL reference when present in the lab
workspace. To open your own processed spectrum, pass `-Spectrum 'path\to\spectrum.npz'`
to the launcher. For a headless example, run the [qNMR calculation](#absolute-qnmr-calibration).

Supply several spectrum paths to `view` for 1D overlays. Use a COSY spectrum path
or an HSQC/HMBC spectrum path alone for the 2D viewer. `--state saved_view.json` restores saved labels and display
settings after verifying that the numerical spectra match.

## Processing and measurement

For your own ¹H JDF, create a JSON recipe with `source`, `mode`, and `processing`.
The source path is relative to the recipe file. For example, save this as
`recipe.json` beside your acquisition, replace `sample.jdf` with its filename,
and choose settings for that acquisition. The example uses zero manual phase
and an FFT size that must be at least as large as the retained FID.

```json
{
  "source": "sample.jdf",
  "mode": "1d",
  "processing": {
    "lb_hz": 0.3,
    "nfft": 65536,
    "phase": {"method": "manual", "p0_deg": 0, "p1_deg": 0}
  }
}
```

From the directory containing the recipe, use your environment's Python. With
the recipe in the repository root, the PowerShell commands are:

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit inspect sample.jdf
.\.venv\Scripts\python.exe -m nmrtoolkit apodize --recipe recipe.json --lb 0 0.1 0.3 0.5 --reference-window 4.30 4.38 --reference-name "OCH2"
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe recipe.json
.\.venv\Scripts\python.exe -m nmrtoolkit plot "$run\spectrum.npz" --out "$run\proton.pdf"
```

`skip` defaults to `"digital_filter"` (reading audited JEOL FIR `orders`/`factors`
to skip `ceil(D)` points and apply the carrier-pivoted `360*(D - ceil(D))`
fractional-dwell phase ramp); pass an explicit nonnegative integer `skip` when
FIR metadata is inactive or unverified. `apodize`
(`apodization.compare_apodization` + `plotting.plot_apodization`) compares
candidate line broadenings into a new directory (`comparison.json`,
`comparison.csv`, `lb_<val>/spectrum.npz`, plus common-scale `comparison.png`
when `reference_window` or `--reference-window` is supplied) under locked phase
and chemical-shift calibration from `reference_lb_hz` (default `processing.lb_hz`).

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

Profile fits and complex phase anchors share the unified 16-pattern
`MULTIPLICITIES` registry: `s`, `d`, `t`, `q`, `quintet`, `sextet`, `septet`,
`d3` (1:1:1 spin-1 deuteron), `q5` (5-line 1:2:3:2:1 for two equivalent
deuterons in CHD₂OD/DMSO-d₅), `dd`, `dt`, `td`, `tt`, `ddd`, `dq`, and `qd`.
Enter couplings in the order of the letters (e.g. `multiplicity="td"` and
`j_hz=[7.8, 1.7]`).

Use `compare_lineshapes` to see how choosing a Lorentzian or Voigt profile
affects a fitted area. This example generates an isolated triplet at 2.00 ppm
with a 7.0 Hz splitting at 500 MHz:

```python
import numpy as np
from nmrtoolkit import Spectrum1D
from nmrtoolkit.lineshape import compare_lineshapes

ppm = np.linspace(1.95, 2.05, 2001)
width = 0.001  # Lorentzian half-width in ppm
signal = sum(weight / (width + 1j * (ppm - center))
             for center, weight in [(1.986, 0.25), (2.000, 0.5), (2.014, 0.25)])
spectrum = Spectrum1D(ppm, signal, obs_mhz=500)
comparison = compare_lineshapes(spectrum, {
    "region": [1.96, 2.04],
    "gaussian_fwhm_hz": 0.4,
    "components": [{"label": "triplet", "center_ppm": 2.00,
                    "center_bounds_ppm": [1.996, 2.004],
                    "multiplicity": "t", "j_hz": [7.0], "fwhm_hz": 1.0}],
}, phase_anchor={"center": 2.00, "width": 0.035,
                 "kind": "t", "j_hz": [7.0]})
print(comparison["comparison"])
```

Both fits use the same phase correction, fit window, and exclusions. The
comparison gives the percent change from Lorentzian to Voigt for the full
model area and the area inside the included window. Inspect the residuals and
warnings in `fits` and the anchor diagnostics in `local_phase` before using
the area. Use `fit_local_lineshape` to fit a single model.

`lineshape.fit_lineshape` (also re-exported from `measurements`) defaults to
`shape="voigt"` with one shared tube-wide Gaussian shim width across all free
Voigt components (`gaussian_fwhm_hz`, `gaussian_fwhm_bounds_hz`, `fixed_gaussian`;
override with `shape="lorentzian"` at the fit level or on broad/exchangeable
components). It also supports `baseline_degree` in `{0, 1, 2}` with
column-normalized SVD parameter-correlation warnings, `fixed=True` frozen
out-of-window templates (requiring explicit `gaussian_fwhm_hz` when Voigt and
held invariant in `compare_lineshapes`), and coupled multi-isotope `satellites`
(`{"j_hz", "total_fraction", "isotope_shift_ppm", "j_bounds_hz"}`, modeled as
mutually exclusive first-order branches, omitting O(f₁·f₂) ~ 0.05% doubly
labeled isotopologues). `area` reports the central parent full area,
`included_area` integrates the continuous fitted parent profile over the
included intervals, and `satellite_area`, `total_area`, and
`total_included_area` report isotopomer branches and combined sums.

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

- `skip` (default `"digital_filter"`, or explicit integer >= 0), broadening in Hz,
  FFT size, and reference windows must be checked for the acquisition. Automatic
  FIR compensation requires active `digital_filter="TRUE"` and audited status `"Np"`.
- `phase.method` is `acme` or `manual` (`p0_deg`, `p1_deg`), or pass
  `calibration` from `processing.locked_calibration` to replay locked phase and
  reference shifts across broadenings or zero-fill sizes. Configured complex
  multiplet fits refine phase via inverse-variance WLS (`anchor_sigma_sys_deg`
  default `0.3` deg; statistical anchor SE uses the first-order
  rectangular-window `nfft / N_retained` correction, which can underestimate
  error substantially under `lb_hz > 0`, so retain a `0.3`–`0.5` deg systematic
  floor in mixtures); bad fits and disagreeing anchors fail with a review
  message. Anchor coordinates use the referenced ppm axis; the reference fit's
  center uses the raw axis.
- Reference/anchor `kind` and fit `multiplicity` support all 16 patterns in
  `MULTIPLICITIES` (`s`..`septet`, `d3`, `q5`, `dd`, `dt`, `td`, `tt`, `ddd`,
  `dq`, `qd`). `q5` is the 5-line residual CHD₂OD/DMSO-d₅ **1:2:3:2:1** pattern,
  distinct from a binomial proton `quintet`.
- Optional polynomial baseline correction fits only declared quiet regions.
  Integration needs two explicit bracketing baseline regions. Excluded overlaps
  are recorded and plotted. Boundary sensitivity changes the integration and
  normalization-reference windows together while retaining baseline anchors.
- Fits default to shared-shim `voigt` components (or `lorentzian`) and a local
  polynomial baseline (`baseline_degree` 0–2). J values vary unless `fixed_j` is
  true. Coupled `satellites` apply first-order isotopic copies (routine CH₃,
  OCH₃, SiMe₃, CH, and non-degenerate CH₂; magnetically equivalent A₂A′₂ spin
  systems where ¹³C lifts silent J_AA couplings are out of scope). Fitted model
  areas extrapolate tails and are not interchangeable with window integrals; fit
  quality does not confirm chemical identity.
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
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nmrtoolkit import Spectrum1D
from nmrtoolkit.plotting import report_spectrum

ppm = np.linspace(-0.2, 8.2, 16385)
signal = np.exp(-((ppm - 3.767) / 0.01)**2) + 0.25 * np.exp(-((ppm - 0.911) / 0.01)**2)
s = Spectrum1D(ppm, signal, obs_mhz=500)
labels = [{"ppm": 3.767, "text": "reference"}, {"ppm": 0.911, "text": "peak A"}]
fig, axes = plt.subplots(2, 1, figsize=(14, 9), layout="constrained")
_, full = report_spectrum(s, [3.75, 3.78], "reference", region=[-0.2, 8.2], labels=labels, ax=axes[0])
_, detail = report_spectrum(s, [3.75, 3.78], "reference", region=[3.3, 5.2], ymax=15, ax=axes[1])
output = Path(mkdtemp(prefix="nmr-figure-", dir="."))
fig.savefig(output / "overview.png", dpi=200)
(output / "normalization.json").write_text(json.dumps([full, detail], indent=2), encoding="utf-8")
plt.close(fig)
print(output.resolve())
```

Lower-level helpers for reaction scripts: `reading.parse_jdf` (raw bytes and
nmrglue header), `processing.locked_calibration`,
`apodization.compare_apodization`, `plotting.plot_apodization`,
`cosy.find_reference_peak`, `lineshape.fit_lineshape` / `lineshape.compare_lineshapes`,
`measurements.noise_mad`, `measurements.integrate_region`,
`measurements.flank_baseline`, and `measurements.included_segments`.
For the JEOL `sat_recovery.jxp` series, `relaxation.read_saturation_recovery(path)`
returns the complex FID rows, their recovery delays in seconds, and the acquisition parameters;
Fourier-transform each row along the proton axis on a common intensity scale.

## Importing other processed data

Given exported arrays, construct a spectrum and save it in the toolkit format.
Supply 1D `ppm`, `real`, and `imag` arrays of equal length. For HSQC, supply
`proton_ppm`, `carbon_ppm`, and a real `intensity` matrix with one row per
carbon shift and one column per proton shift. Replace the example observation
frequencies below with the values from the acquisition:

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
                 metadata={"source": "vendor processed HSQC", "processing": "record actual settings here",
                           "map_kinds": {"processed": "signed absorption"}})
save_spectrum("new_hsqc.npz", two)
```

The constructors validate finite values, array sizes, and monotonic axes. They
reorder descending input axes together with their data into ascending storage;
plotting reverses the displayed axes. NPZ uses `allow_pickle=False`.

## Environment and verification

The Windows setup uses 64-bit Python 3.12 and the versions in `requirements-lock.txt`.
The first installation downloads packages and build dependencies. The viewer uses
Qt through PySide6-Essentials. Processing and figure export can run headless.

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
