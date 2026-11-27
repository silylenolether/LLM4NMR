# 1D ¹H NMR processing and measurement workflow

Agent workflow for processing JEOL ¹H FIDs and extracting integrals, peaks, and line-shape fits with `nmrtoolkit`. Recipes are validated strictly: any unknown key raises an error. Existing run directories and output files are never overwritten; use a new `--run` name or `--out` directory for every trial or revision.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit inspect sample.jdf
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe recipe.json --run trial1
.\.venv\Scripts\python.exe -m nmrtoolkit measure "$run\spectrum.npz" --recipe recipe.json
```

## 1. Pre-flight: context and raw metadata

1. Tie the JDF filename to experimental notes (sample stage, solvent, storage/workup history, repeat status, internal standard dose in grams). Never guess solvent, `skip`, or identity from the filename.
2. Run `nmrtoolkit inspect <file.jdf>` to confirm `mode: "1d_fid"`, point count, sweep width (`x_sweep`), carrier (`x_offset`), and observation frequency (`x_freq`).
3. Choose `skip` and `nfft` for the actual acquisition (`nfft >= len(fid) - skip`; zero-filling refines the plotted grid without adding acquired resolution). Do not blindly copy `skip` or `lb_hz` from another dataset.

## 2. Processing pipeline (`process_1d`)

`process_1d()` executes all configured stages in one pass without pausing for visual review. Inspect outputs after each run and iterate via new runs.

| Stage | Recipe block / keys | Behavior and pitfalls |
|---|---|---|
| Decode | `source` (relative to recipe) | Reads JEOL FID as `fid = real - 1j*imag`; records source SHA-256 and metadata. |
| Transform | `skip`, `lb_hz`, `nfft` (required) | Drops `skip` startup points, applies `exp(-pi*lb_hz*t)`, FFTs to `nfft`. `lb_hz=0` is unweighted. |
| Initial phase | `phase`: `method` (`acme` or `manual`), `p0_deg`, `p1_deg` | Omitting `phase` defaults to manual 0°/0°. ACME is only a starting estimate—always check peak symmetry and imaginary shapes. |
| Reference | `reference`: `center`, `width`, `target_ppm`, optional `kind`, `j_hz`, `center_bounds`, `j_bounds_hz`, `gamma_ppm`, `max_rms`, `source` | Fits complex multiplet + linear baseline on the **raw instrument ppm axis**. Adds `target_ppm - fitted_center` to `x`; **does not** change phase. `width` is a **half-width** in ppm. |
| Phase refinement | `anchors`: list of ≥2 anchor dicts (`center`, `width`, plus optional keys above); `max_anchor_residual_deg` (default 10°) | Fits complex multiplets on the **referenced ppm axis** (centers must be separated by >0.02 ppm), unwraps phases (radians), fits linear `phase(x)`, and applies `z *= exp(-1j*phase(x))`. Use **≥3 anchors** spanning the spectrum (`consistency_degrees_of_freedom = count - 2`); 2 anchors have 0 DOF and near-zero residuals by construction. |
| Global baseline | `baseline`: `degree` (0–3), `regions` (explicit quiet `[lo, hi]` pairs) | Optional. Degree 0 uses median; 1–3 fit a polynomial on quiet regions and subtract from **real only**. Verify broad real signals are not included in quiet regions. |

**Supported anchor `kind`:** `s`, `d`, `t`, `q`, `q5`, `dd`, `td`, `dt`, `tt`.
- `q5` is the 1:2:3:2:1 residual MeOD/DMSO pattern (distinct from a binomial proton quintet; avoid ordinary MeOH when fitting MeOD).
- For `td`, `dt`, `tt`, `j_hz` order follows the letters (e.g., `td` → `[J_t, J_d]`).

**Hard failure checks:** `fit_complex_anchor` raises (writing `failed.json`) if the fit fails to converge, `normalized_rms > max_rms` (default 0.08), a parameter hits or comes within 0.1% of center/J bounds, or any phase-anchor residual exceeds `max_anchor_residual_deg` (default 10°). Inspect the fit region, initial phase, and multiplet model rather than loosening limits to force a pass.

## 3. Iterative tuning and apodization check

1. **Exploratory pass (when raw shifts/phase are unknown):** Run `acme` with `lb_hz: 0.3` (or 0) and no `reference`/`anchors` to read raw solvent/marker centers, check startup-point distortion (`skip` sensitivity if baseline rolls), and pick clean anchor windows.
2. **Apodization comparison:** Before locking `lb_hz` on a new sample/series, run full processing trials across candidate values (start with 0, 0.1, 0.3, 0.5 Hz) keeping `skip`, `nfft`, and measurement windows/flanks identical:
   - Overlay trials on **one common intensity scale** (e.g., a 0-Hz reference peak = 100; never height-normalize each trace independently).
   - Compare noise MAD, multiplet separation, fitted J stability, and **both raw net areas and normalized H** (normalization hides drift in the reference integral).
   - Keep a low-broadening (`0` or `0.1` Hz) run when resolving close multiplets or minor overlaps.
3. **Inspect before measuring:** Confirm `completed.json` exists, then check `processing.json` (reference shift, anchor residuals, DOF), `overview.png` / `region_*.png`, and `intermediates.npz` (reference/anchor fits, real/imag symmetry, baseline curve) before trusting the spectrum.

## 4. Measurements, line-shape fits, and qNMR

`measure` operates on the phased **real** signal (`spectrum.real`) without re-running FFT. Pass a full recipe (uses its `measurements` block), a `{"measurements": ...}` file, or a bare measurements block.

- **Integrals (`integrals`):** Each entry requires `label`, `region`, and **two exterior `baseline_regions`** bracketing `region` (linear baseline through median flank levels). Optional: `exclude_regions` (gaps skipped, never bridged) and `protons`.
  - Add `normalization: {"reference": "<label>", "protons": N}` to compute `normalized_H` and `molecule_ratio_to_reference`.
  - Check `integrals.png` and `sensitivity` (default `boundary_shift_ppm: 0.004`, which shifts all signal and reference windows together while holding baseline anchors fixed).
- **Peaks (`peaks`):** Detrended MAD noise in `noise_regions` (`snr` default 5) or explicit `prominence`, with `min_distance_hz` (default 1 Hz) and optional search `regions`.
- **Couplings (`couplings`):** `{"label": "...", "peaks_ppm": [...]}` converts sorted line positions to `adjacent_spacings_hz` (apparent spacings, not automatically J).
- **Line-shape fits (`fits`):** First-order `lorentzian` (default) or `voigt` components (`s`, `d`, `t`, `q`, `quintet`, `dd`, `td`, `dt`, `tt`) plus a local linear baseline. `j_hz` is optimized unless `fixed_j: true`.
  - **No hard failure on poor fits:** Always inspect `warnings` (non-convergence, parameter at/near bound, rank-deficient Jacobian) and `fit_XX.png` residuals.
  - **Area distinction:** component `area` extrapolates full model tails; `included_area` integrates the component only over `region` minus `exclude_regions`. Do not mix full model areas with finite-window integrals without accounting for tail loss.
- **Local phase & Lorentzian vs Voigt check (Python API):** Use `nmrtoolkit.measurements.fit_local_lineshape` or `compare_lineshapes(spectrum, fit_cfg, phase_rad=... | phase_anchor=...)` to apply one local phase correction and compare Lorentzian vs Voigt areas (`(V/L - 1) * 100`) on identical data and masks. `phase_anchor.center` must lie inside `region`.
- **Absolute qNMR (Python API):** Pass analyte and internal-standard net areas (same scale) and standard mass in **grams** to `nmrtoolkit.quantification.calibrate_qnmr(...)`. Inspect `per_standard` agreement across standard peaks; use `quantity_basis="proton_equivalents"` and `protons=1` (omit MW) when proton count is unknown.

## 5. Minimal recipe template

```json
{
  "source": "../../RawSpectra/sample.jdf",
  "mode": "1d",
  "sample": {"id": "CL-XXX-aliquot", "solvent": "CDCl3"},
  "processing": {
    "skip": 20, "lb_hz": 0.3, "nfft": 262144,
    "phase": {"method": "acme"},
    "reference": {"center": 7.25, "width": 0.04, "target_ppm": 7.26, "kind": "s", "source": "CHCl3"},
    "anchors": [
      {"center": 7.26, "width": 0.04, "kind": "s"},
      {"center": 4.35, "width": 0.06, "kind": "t", "j_hz": [7.1]},
      {"center": 2.27, "width": 0.06, "kind": "q", "j_hz": [7.1]}
    ],
    "baseline": {"degree": 1, "regions": [[9.0, 10.5], [-0.5, 0.2]]}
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
| `recipe.json`, `processing.json` | Exact settings, source hash, acquisition metadata, reference shift, anchor residuals/DOF, baseline diagnostics. |
| `intermediates.npz` | `fid`, `windowed_fid`, `fft_ppm`/`fft_complex`, `initial_phased_complex`, `referenced_ppm`, `phase_refined_complex`, `reference_*`/`anchor_*` fit curves, `baseline_real`. |
| `spectrum.npz`, `spectrum.csv` | Processed complex `Spectrum1D` (stored ascending; CSV columns are `ppm,real_arbitrary_units,imaginary_arbitrary_units`). |
| `overview.png`, `region_XX.png`, `annotations.json` | Quick visual QC for phase, referencing, and overlaps. |
| `measurements/` | `measurements.json`, `settings.json`, `integrals.csv`, `peaks.csv`, `couplings.csv`, `integrals.png`, `fit_XX.png`. |

**Modules:** `processing.py` (`transform_fid`, `apply_phase`, `fit_complex_anchor`, `polynomial_baseline`, `process_1d`), `measurements.py` (`measure`, `flank_baseline`, `integrate_region`, `included_segments`, `fit_lineshape`, `fit_local_lineshape`, `compare_lineshapes`), `quantification.py` (`calibrate_qnmr`), `plotting.py` (`plot_spectrum`, `report_spectrum`, `plot_integrals`, `plot_fit`), `cli.py` (`run_processing`, `run_measurement`).

**Verification:** `.\.venv\Scripts\python.exe -m pytest -q Scripts/nmrtoolkit_tests/test_processing.py Scripts/nmrtoolkit_tests/test_measurements.py`
