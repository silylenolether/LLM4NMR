# 1D ¹H NMR processing and measurement workflow

Agent workflow for processing JEOL ¹H FIDs, comparing exponential apodizations, and extracting integrals, peaks, and line-shape fits with `nmrtoolkit`. Recipes are validated strictly: any unknown key raises an error. Existing run directories and output files are never overwritten; use a new `--run` name or `--out` directory for every trial or revision.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit inspect sample.jdf
.\.venv\Scripts\python.exe -m nmrtoolkit apodize --recipe recipe.json --lb 0 0.1 0.3 0.5 --reference-window 4.30 4.38 --reference-name "OCH2"
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe recipe.json --run trial1
.\.venv\Scripts\python.exe -m nmrtoolkit measure "$run\spectrum.npz" --recipe recipe.json
```

## 1. Pre-flight: context and raw metadata

1. Tie the JDF filename to experimental notes (sample stage, solvent, storage/workup history, repeat status, internal standard mass in grams). Never guess solvent, `skip`, or identity from the filename.
2. Run `nmrtoolkit inspect <file.jdf>` to confirm `mode: "1d_fid"`, valid point count, sweep width (`x_sweep`), carrier (`x_offset`), observation frequency (`x_freq`), and `digital_filter` metadata (`digital_filter: "TRUE"`, audited `digital_filter_status: "Np"`, raw FIR `orders`/`factors`, and `delay_points`).
3. Choose `skip` (`"digital_filter"` when active/audited, or an explicit integer >= 0) and `nfft` (`nfft >= len(fid) - skip`; zero-filling refines the plotted grid without adding acquired resolution). Do not copy numerical settings blindly across datasets.

## 2. Processing pipeline (`process_1d`)

`process_1d()` executes all configured stages in one pass and retains intermediate complex arrays. Inspect outputs after each run and iterate via new runs.

| Stage | Recipe block / keys | Behavior and pitfalls |
|---|---|---|
| Decode | `source` (relative to recipe) | Reads JEOL FID as `fid = real - 1j*imag`; records source SHA-256 and raw FIR metadata. |
| Transform & FIR | `skip` (`"digital_filter"` or int >= 0), `lb_hz`, `nfft` (all required) | Drops `skip` startup points, applies `exp(-pi*lb_hz*t)`, and FFTs to `nfft`. With `skip: "digital_filter"`, requires `digital_filter == "TRUE"` and `digital_filter_status == "Np"`, computes group delay D from raw FIR `orders`/`factors`, skips `ceil(D)` points, and applies the **carrier-pivoted** corrective ramp `p1_deg = 360*(D - ceil(D)) <= 0` (`exp(1j * deg2rad(p1_deg * fftshift(fftfreq(nfft))))`) before initial phasing. For standard JEOL ¹H filters (`orders="2 28 73"`, `factors="4 2"` -> D = 19.6875, `ceil(D) = 20`), integer `skip: 20` leaves a +112.5 deg residual ramp across the sweep, whereas `skip: "digital_filter"` applies -112.5 deg so ACME `p1_deg` shifts by +112.5 deg while anchor-refined spectra match. |
| Locked replay | `calibration` (replaces `phase`, `reference`, `anchors`) | Replays a dict from `locked_calibration(spectrum)` after verifying `source_sha256`, `skip`, and `digital_filter`. Transfers `p0_deg` exactly across even/odd `nfft` pivots, applies `shift_ppm`, and applies `phase_line_rad_per_ppm`. Cannot be combined with `phase`, `reference`, or `anchors`. |
| Initial phase | `phase`: `method` (`acme` or `manual`), `p0_deg`, `p1_deg` | Omitting `phase` defaults to manual 0 deg / 0 deg (`nmrglue` edge-pivoted `index/N` convention). ACME is only a starting estimate—check peak symmetry and imaginary shapes. |
| Reference | `reference`: `center`, `width`, `target_ppm`, optional `kind`, `j_hz`, `center_bounds`, `j_bounds_hz`, `gamma_ppm`, `max_rms`, `source` | Fits complex multiplet + complex linear baseline on the **raw instrument ppm axis**. Adds `target_ppm - fitted_center` to `x` without changing phase. `width` is a **half-width** in ppm. |
| Phase refinement | `anchors` (>= 2 dicts); optional `max_anchor_residual_deg` (default 10), `anchor_sigma_sys_deg` | Fits complex multiplets on the **referenced ppm axis** (centers separated by > 0.02 ppm), unwraps phases, fits linear `phase(x)`, and applies `z *= exp(-1j*phase(x))`. Use **>= 3 anchors** spanning the spectrum (`consistency_degrees_of_freedom = count - 2`). Omitting `anchor_sigma_sys_deg` uses uniform `polyfit` weights; setting `anchor_sigma_sys_deg >= 0` uses inverse-variance WLS `1 / (sigma_stat^2 + sigma_sys^2)`. Here `sigma_stat` uses `oversampling = nfft / N_retained` (stored in `diagnostics["oversampling_factor"]`), a first-order rectangular-window (`lb_hz = 0`) correction whose underestimate under `lb_hz > 0` can be substantial (e.g. ~50% of the linearized noise-covariance SE at `lb_hz = 0.3` Hz), making a physical `anchor_sigma_sys_deg` floor (`0.3`–`0.5` deg in mixtures) essential to bound strong anchors. |
| Global baseline | `baseline`: `degree` (0–3), `regions` (explicit quiet `[lo, hi]` pairs) | Optional. Degree 0 uses median; 1–3 fit a polynomial on quiet regions and subtract from **real only**. Verify broad real signals are excluded from quiet regions. |

**Unified multiplet patterns (`MULTIPLICITIES`):** Both anchor `kind` and line-shape `multiplicity` accept all 16 patterns in `nmrtoolkit._multiplets.MULTIPLICITIES`:
`s`, `d`, `t`, `q`, `quintet`, `sextet`, `septet`, `d3`, `q5`, `dd`, `dt`, `td`, `tt`, `ddd`, `dq`, `qd`.
- `d3` is one spin-1 deuteron (1:1:1, e.g. CHDCl₂); `q5` is two equivalent deuterons (5-line 1:2:3:2:1 with 1 coupling, e.g. CHD₂OD or DMSO-d₅—distinct from a 1:4:6:4:1 proton `quintet`).
- In mixed patterns (`dt`, `td`, `dq`, `qd`), `j_hz` follows the letter order; all patterns return ascending line offsets (`dd` sorts ascending even when J₁ < J₂). `j_bounds_hz` accepts `[lo, hi]` or one `[lo, hi]` pair per coupling (anchors default to `[0.1, 5.0]` Hz for `d3`/`q5` and `[0.1, 30.0]` Hz otherwise).

**Hard failure checks:** `fit_complex_anchor` raises (writing `failed.json` in CLI runs) if the fit fails to converge, `normalized_rms > max_rms` (default 0.08), a parameter hits or comes within 0.1% of center/J bounds, or any anchor residual exceeds `max_anchor_residual_deg` (default 10 deg). Fix the window, initial phase, or multiplet model rather than loosening limits.

## 3. Iterative tuning and apodization comparison

1. **Exploratory pass (when raw shifts/phase are unknown):** Run `acme` with `skip: "digital_filter"` and `lb_hz: 0.3` (no `reference`/`anchors`) to read raw marker centers and choose clean anchor windows.
2. **Apodization comparison (`compare_apodization` / `nmrtoolkit apodize`):** Real-valued exponential weighting `exp(-pi*lb_hz*t)` adds `lb_hz` to Lorentzian FWHM without altering oscillation frequencies or physical phase. Re-running ACME and anchor fits independently at `lb_hz = 0` mixes autophase jitter with late-FID noise and can trip `max_rms` on minor anchors:
   - By default (`lock_calibration=True`), `compare_apodization` calibrates phase and reference once at `reference_lb_hz` (default `processing.lb_hz`) and replays `locked_calibration` across candidate broadenings (start with `0, 0.1, 0.3, 0.5` Hz). Pass `check_rephase=True` (`--rephase-check`) to record unlocked phase/shift drift or quality-check failures without aborting, or `lock_calibration=False` (`--unlocked`) to re-phase each trial independently.
   - Pass `resolution_regions` (`[{"label": "...", "region": [lo, hi], "baseline_regions": ..., "min_prominence": ..., "min_distance_hz": ...}]`) to track resolved `peak_count`, `valley_to_peak = valley / min(h1, h2)` (0 = baseline-resolved, 1 = merged), and `dip_depth_to_noise`.
   - `plot_apodization` overlays all trials on **one common scale** (`100` = tallest peak inside `reference` at the **minimum** numerical `lb_hz`), preserving peak attenuation and marking vertical clipping when `ymax` is set. Retain a 0 or 0.1 Hz spectrum alongside your qNMR broadening when close multiplets merge at 0.3 Hz.
3. **Inspect before measuring:** Confirm `completed.json` exists, then check `processing.json` (`digital_filter_phase`, reference shift, `sorted_anchors`, DOF), `overview.png` / `region_*.png`, and `intermediates.npz` before trusting integrals or fits.

## 4. Measurements, line-shape fits, and qNMR

`measure` operates on `spectrum.real` without re-running FFT. Pass a full recipe (uses its `measurements` block), a `{"measurements": ...}` file, or a bare measurements dict.

- **Integrals (`integrals`) & noise (`noise_mad`):** Each integral requires `label`, `region`, and **two exterior `baseline_regions`** bracketing `region` (linear baseline through median flank levels), plus optional `exclude_regions` and `protons`. Add `normalization: {"reference": "<label>", "protons": N}` for `normalized_H` and boundary `sensitivity` (default `boundary_shift_ppm: 0.004`). `measurements.noise_mad(spectrum, noise_regions)` computes the detrended-MAD noise standard deviation used by `peaks` and `compare_apodization`.
- **Peaks (`peaks`) & couplings (`couplings`):** `peaks` picks maxima above `snr * noise_std_mad` (default `snr: 5`) or explicit `prominence` with `min_distance_hz` (default 1 Hz). `couplings` converts sorted `peaks_ppm` into apparent `adjacent_spacings_hz`.
- **Line-shape fits (`fits` / `fit_lineshape`):** Fits first-order `lorentzian` or `voigt` components (any pattern in `MULTIPLICITIES`; `j_hz` optimized unless `fixed_j: true`) plus an orthogonal local polynomial baseline:
  - **Shared shim width (`shared_gaussian`):** Fit-level `{"fwhm_hz": ..., "bounds_hz": [lo, hi], "fixed": false}` models one tube-wide Gaussian inhomogeneity width across participating Voigt components. When `shared_gaussian` is set, components omitting `shape` default to `"voigt"` (`gaussian_source: "shared"`); set `shape: "lorentzian"` on broad/exchangeable signals (explicit `shape: "lorentzian"` always rejects `gaussian_fwhm_hz` / `gaussian_fwhm_bounds_hz`) or `share_gaussian: false` for a private Voigt width. Optional fit-level `fwhm_bounds_hz` sets default Lorentzian bounds (otherwise `[0.1, 30.0]` Hz).
  - **Local baseline & conditioning (`baseline_degree` in `{0, 1, 2}`, default `1`):** Degree 2 adds a shifted Legendre P₂ quadratic term over `region` for peaks sitting on curved solvent/reagent wings. Column-normalized SVD `diagnostics` report `condition_number`, `active_bounds`, and `max_baseline_area_correlation`, appending a warning to `warnings` if the Jacobian is rank-deficient or a component area correlates strongly with baseline/`shared.gaussian_fwhm_hz` (`|r| >= 0.90` against `baseline.quad`, `>= 0.95` otherwise; legacy fits retain identical parameter values while surfacing correlation warnings). Always inspect `warnings` and residual plots.
  - **Coupled satellites (`satellites`):** Nonempty list of isotopomer dicts `{"j_hz": ..., "total_fraction": ..., "isotope_shift_ppm": 0.0, "fixed_j": true, "fixed_isotope_shift": true}` (e.g. ¹³C `total_fraction: 0.0107`–`0.011`, ²⁹Si `total_fraction: 0.0468`; setting `fixed_j: false` or `fixed_isotope_shift: false` requires explicit `j_bounds_hz` or `isotope_shift_bounds_ppm`). Listed satellite populations are modeled as mutually exclusive first-order branches (`branch_area = area * f_i / (2 * (1 - sum_f))`, omitting doubly labeled O(f₁·f₂) ~ 0.05% isotopologues), placing two branches at `center_ppm + isotope_shift_ppm ± 0.5 * j_hz / obs_mhz` with the parent's ¹H–¹H multiplicity, `j_hz`, and widths.
    - **Area semantics:** `area` reports the **central parent** full model area, while `included_area` integrates the **continuous fitted parent profile** over the included intervals (`region` minus `exclude_regions`, bounded <= `area` even on coarse grids); `satellite_area`, `total_area` (`area + satellite_area`), and `total_included_area` (continuous parent + satellite integral over included intervals) report isotopomer branches and combined sums (`curves["components"][label]` includes parent + satellites so `fitted == baseline + sum(components)`).
    - **Scope limit:** First-order isotopic copy applies to routine CH₃, OCH₃, SiMe₃, CH, and non-degenerate CH₂ groups (including symmetry-equivalent methyls like TMB OCH₃ by per-proton linearity); magnetically equivalent A₂A′₂ systems where ¹³C lifts silent J_AA couplings are out of scope.
  - **Frozen templates (`fixed: true`):** Holds `center_ppm` (allowed **outside** `region`), `area` (required >= 0), `fwhm_hz`, `j_hz`, `gaussian_fwhm_hz` (explicitly required when `shape: "voigt"`; `share_gaussian` defaults to `false` and rejects `true`), and `satellites` fixed with zero free parameters—enabling two-step subtraction of an out-of-window parent's satellite/wing inside an adjacent window.
- **Local phase & shape sensitivity:** Use `fit_local_lineshape` or `compare_lineshapes(spectrum, fit_cfg, phase_rad=... | phase_anchor=...)` (reusing `diagnostics["oversampling_factor"]` or saved `nfft`/`valid_points`/`skip` metadata when `phase_anchor` is fitted) to compare Lorentzian vs Voigt areas (`(V/L - 1) * 100`) on identical locally phased data (`shared_gaussian` is preserved on the Voigt trial and stripped on the Lorentzian trial, while `fixed: true` templates remain unchanged across both trials).
- **Absolute qNMR:** Pass same-scale analyte and standard areas plus standard mass in **grams** to `nmrtoolkit.quantification.calibrate_qnmr(...)`. Use `quantity_basis="proton_equivalents"` and `protons=1` (omit MW) when proton count is unknown.

```python
from nmrtoolkit.apodization import compare_apodization
from nmrtoolkit.measurements import fit_lineshape
from nmrtoolkit.plotting import plot_apodization, plot_fit

apod = compare_apodization(
    "sample.jdf", recipe["processing"], [0.0, 0.1, 0.3, 0.5],
    measurement_settings=recipe["measurements"], reference_lb_hz=0.3,
    check_rephase=True, resolution_regions=[{"label": "pair", "region": [3.720, 3.742]}],
)
fig_apod, scale = plot_apodization(apod["spectra"], apod["lb_hz_values"], [3.720, 3.742], "N1-Me", regions=[[3.723, 3.739]])

spec = apod["spectra"][2]  # 0.3 Hz spectrum
tmb = fit_lineshape(spec, {
    "region": [3.71, 3.82], "shared_gaussian": {"fwhm_hz": 0.5},
    "components": [{"label": "TMB_OMe", "center_ppm": 3.763, "fwhm_hz": 0.9,
                    "satellites": [{"j_hz": 144.2, "total_fraction": 0.011}]}],
})["components"][0]
och2 = fit_lineshape(spec, {
    "region": [3.56, 3.66], "shared_gaussian": {"fwhm_hz": 0.5},
    "components": [
        {"label": "P_OCH2", "center_ppm": 3.606, "multiplicity": "t", "j_hz": [6.1], "fwhm_hz": 0.9},
        {"label": "TMB_sat_template", "shape": "voigt", "fixed": True, "center_ppm": tmb["center_ppm"],
         "area": tmb["area"], "fwhm_hz": tmb["fwhm_hz"], "gaussian_fwhm_hz": tmb["gaussian_fwhm_hz"],
         "satellites": [{"j_hz": 144.2, "total_fraction": 0.011}]},
    ],
})
```

## 5. Minimal recipe template

```json
{
  "source": "../../RawSpectra/sample.jdf",
  "mode": "1d",
  "sample": {"id": "CL-XXX-aliquot", "solvent": "CDCl3"},
  "processing": {
    "skip": "digital_filter", "lb_hz": 0.3, "nfft": 262144,
    "phase": {"method": "acme"},
    "reference": {"center": 7.25, "width": 0.04, "target_ppm": 7.26, "kind": "s", "source": "CHCl3"},
    "anchors": [
      {"center": 7.26, "width": 0.04, "kind": "s"},
      {"center": 4.35, "width": 0.06, "kind": "t", "j_hz": [7.1]},
      {"center": 0.88, "width": 0.02, "kind": "s"}
    ],
    "anchor_sigma_sys_deg": 0.4,
    "baseline": {"degree": 1, "regions": [[9.0, 10.5], [-0.5, 0.2]]}
  },
  "apodization": {
    "lb_hz": [0.0, 0.1, 0.3, 0.5], "reference_lb_hz": 0.3,
    "reference_window": [4.30, 4.40], "reference_name": "OCH2", "check_rephase": true
  },
  "plot_regions": [[0.5, 5.0], [6.5, 8.5]],
  "measurements": {
    "peaks": {"noise_regions": [[10.0, 11.5]], "snr": 5},
    "integrals": [
      {"label": "TMB_Ar", "region": [6.05, 6.13], "baseline_regions": [[5.95, 6.02], [6.16, 6.23]], "protons": 3}
    ],
    "normalization": {"reference": "TMB_Ar", "protons": 3}
  }
}
```

## 6. Saved run files and module map

| Output | Contents / what to check |
|---|---|
| `completed.json` / `failed.json` | Run status; never use outputs from a failed run. |
| `recipe.json`, `processing.json` | Exact settings, source hash, acquisition/FIR metadata, `digital_filter_phase`, reference shift, `sorted_anchors` / WLS weights / DOF, baseline or `calibration` diagnostics. |
| `intermediates.npz` | `fid`, `windowed_fid`, `fft_ppm`/`fft_complex`, optional `dsp_corrected_complex`, `initial_phased_complex`, `referenced_ppm`, `phase_refined_complex`, `reference_*`/`anchor_*` fit curves, `baseline_real`. |
| `spectrum.npz`, `spectrum.csv` | Processed complex `Spectrum1D` (stored ascending; CSV columns are `ppm,real_arbitrary_units,imaginary_arbitrary_units`). |
| `overview.png`, `region_XX.png`, `annotations.json` | Visual QC for phase, referencing, and overlaps. |
| `measurements/` | `measurements.json`, `settings.json`, `integrals.csv`, `peaks.csv`, `couplings.csv`, `integrals.png`, `fit_XX.png`. |
| `apodize_*` (from `apodize`) | `comparison.json` (rows, locked `calibration`, `scale`), flat `comparison.csv`, common-scale `comparison.png` (written when `reference_window` / `--reference-window` is supplied), and `lb_<val>/spectrum.npz`. |

**Modules:** `_multiplets.py` (`MULTIPLICITIES`, `COUPLINGS`, `line_pattern`), `jeol_metadata.py` (`digital_filter_metadata`, `fir_correction`), `processing.py` (`transform_fid`, `apply_phase`, `fit_complex_anchor`, `polynomial_baseline`, `locked_calibration`, `process_1d`), `apodization.py` (`compare_apodization`), `measurements.py` (`measure`, `noise_mad`, `flank_baseline`, `integrate_region`, `included_segments`, `fit_lineshape`, `fit_local_lineshape`, `compare_lineshapes`), `quantification.py` (`calibrate_qnmr`), `plotting.py` (`plot_spectrum`, `report_spectrum`, `plot_apodization`, `plot_integrals`, `plot_fit`), `cli.py` (`run_processing`, `run_apodization`, `run_measurement`).

**Verification:** `.\.venv\Scripts\python.exe -m pytest -q Scripts/nmrtoolkit_tests`
