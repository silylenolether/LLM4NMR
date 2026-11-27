# 2D NMR processing and correlation workflow (COSY, HMBC, legacy HSQC)

Agent workflow for audited JEOL NUS **magnitude COSY** (`mode: "cosy"`), **magnitude HMBC** (`mode: "hmbc"`), **legacy magnitude HSQC** (NUS without `phase`), and H/C correlation extraction (`correlate`).

> For **signed, multiplicity-edited HSQC** (and all uniformly sampled HSQC), use [HSQC_PROCESSING.md](HSQC_PROCESSING.md) with a calibrated `phase` block.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit inspect sample_2d.jdf
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe recipe_2d.json --run trial1
.\.venv\Scripts\python.exe -m nmrtoolkit correlate "$run\spectrum.npz" --recipe corr.json
.\.venv\Scripts\python.exe -m nmrtoolkit plot "$run\spectrum.npz" --map sensitive --contour-fraction 0.01 --out "$run\map.png"
```

## 1. Supported modes and experiment conventions

Run `nmrtoolkit inspect <file.jdf>` first to verify the reader mode (`cosy_nus`, `hmbc_nus`, `hsqc_nus`) and grid sizes. Unsupported encodings raise an error rather than guessing quadrature or phase conventions.

| Feature | COSY (`mode: "cosy"`) | HMBC (`mode: "hmbc"`) | Legacy HSQC (`mode: "hsqc"`, no `phase`) |
|---|---|---|---|
| Processor | `cosy.process_cosy` | `heteronuclear.process_hmbc` | `heteronuclear.process_hsqc` |
| Axes (F2 / F1) | ¹H / ¹H | ¹H / ¹³C | ¹H / ¹³C |
| Windows (F2 / F1) | Sine / sine (fixed) | Sine / sine (fixed) | Exp (`direct_lb_hz`) + end taper / exp (`indirect_decay`) + end taper |
| Referencing | Code finds F2 projection max then F1 max at that column (3-point parabola) near `target_ppm` | Explicit `proton_shift_ppm`, `carbon_shift_ppm`, `source` | Explicit `proton_shift_ppm`, `carbon_shift_ppm`, `source` |
| F1 axis sign | Carrier − freq | Carrier − freq | Echo 0: carrier + freq; echo 1 reflected around actual carbon carrier |
| Saved maps | `schedule_fft`, `conservative`, `sensitive` | `schedule_fft`, `conservative`, `sensitive` | 9 total: those 3 combined (`sqrt(echo0*echo1)`) + 3 per echo (`echo0_*`, `echo1_*`) |

## 2. Processing pipeline and recipe keys

Pipeline: `read_jdf` (validates tiled planes, trims zero padding, maps physical NUS times to unique integer indices) → `direct_skip` + F2 window + F2 FFT → referencing & optional `crop_ppm` (applied on the **referenced** proton axis) → zero-expanded `schedule_fft` control + two complex L1 FISTA reconstructions (`conservative`, `sensitive`) → F1 window + F1 FFT → unsymmetrized magnitude maps.

| Key | Required? | Notes / defaults |
|---|---|---|
| `direct_skip`, `direct_nfft`, `indirect_nfft` | Yes | Must retain ≥2 direct points and never truncate acquired data or physical F1 grid. Legacy magnitude HSQC requires **even** `indirect_nfft`. |
| `reference` | Yes | COSY: `target_ppm`, `source`, optional `search_width_ppm` (0.07), `indirect_search_width_ppm` (0.10); optional top-level `reference_nfft`. HMBC / legacy HSQC: all three of `proton_shift_ppm`, `carbon_shift_ppm`, `source`. |
| `thresholds`, `iterations` | No | Defaults `[0.004, 0.001]` (`conservative`, `sensitive`) and `180`. |
| `crop_ppm` | No | Optional increasing `[lo, hi]` on the **referenced** proton axis (processing crop; display-only limits belong in `plot_options.region` or `--region`). |
| `direct_lb_hz`, `indirect_decay`, `taper_fraction` | Legacy HSQC only | Defaults `2.0`, `0.2`, `0.2`. Indirect window is `exp(-pi*indirect_decay*k/grid_size)` × end taper. Setting `direct_lb_hz: 0` still retains the end taper unless `taper_fraction: 0`. |

**Optional top-level `plot_options`:** `map_name`, `contour_fraction` (fraction of full-map max, fixed during zoom), `region` (initial viewer limits).

## 3. Critical review checks (do not skip)

- **Compare all three maps at the same contour scale:** `thresholds` control FISTA L1 sparsity (`lambda = threshold * max(abs(initial_unitary_fft))` per F2 column), not statistical confidence. Always compare `schedule_fft`, `conservative`, and `sensitive` before calling a weak crosspeak real.
- **Residual is not an acceptance gate:** `measured_data_relative_residual` in `processing.json` is `norm(reconstructed[indices] - acquired) / norm(acquired)` evaluated before the final F1 window across the full matrix; check weak regions visually too.
- **No imposed symmetry:** Verify reciprocal off-diagonal crosspeaks in COSY and check both `echo0_*` and `echo1_*` in legacy HSQC (a feature present in only one echo is suspect).
- **Resolution & carbon folding:** Zero-filling (`direct_nfft`, `indirect_nfft`) does not improve native resolution (check `native_f1_resolution_ppm` / `native_f2_resolution_ppm` in `processing.json`). Carbon peaks outside `carbon_axis_limits_ppm` fold periodically by `carbon_spectral_width_ppm` and are **not** auto-unfolded—verify candidate folded shifts against controls.
- **COSY reference pitfall:** `find_reference_peak` takes the local magnitude maximum (not a complex multiplet fit) and fails if the maximum hits the search-window edge. Confirm the matched peak is the intended reference in both F2 and F1.

## 4. Correlation and strip extraction (`correlate` / `correlations.py`)

`correlate` (`measure_correlations`, `region_maxima`, `strip_profile`) works on **¹H/¹³C (`Spectrum2D`) maps only**—it rejects COSY (¹H/¹H). Analyze COSY crosspeaks directly from its saved `Spectrum2D` arrays in reaction scripts.

- **`regions` (`region_maxima`):** Required: `label`, `proton_region`, `carbon_region`. Optional: `map_names`, `absolute`.
  - Always check `on_boundary`: a maximum on the box edge usually means the peak lies outside the box.
  - Default search: `absolute=True` on maps declared `signed absorption` (largest magnitude, original sign retained); `max` on magnitude maps.
- **`profiles` (`strip_profile`):** Required: `label`, `region`. Optional: `along` (`"carbon"` default = select proton band, return carbon profile; `"proton"` reverses), `map_name` (`"sensitive"`), `reduction` (`"absmax"` default for signed absorption, `"max"` for magnitude, or `"sum"`).
  - Neither `regions` nor `profiles` subtracts local background; `sum` adds sampled bins (not integrated area or concentration). Regions select existing grid points without interpolation.

```json
{
  "regions": [
    {"label": "C1-H1", "proton_region": [4.30, 4.40], "carbon_region": [66.0, 71.0]}
  ],
  "profiles": [
    {"label": "H1_carbon_strip", "region": [4.33, 4.37], "along": "carbon", "map_name": "sensitive"}
  ]
}
```

Outputs in `<run>/correlations/` (new directory required per call): `correlations.json`, `settings.json`, `maxima.csv`, `profile_XX.csv`.

**Verification:** `.\.venv\Scripts\python.exe -m pytest -q Scripts/nmrtoolkit_tests/test_correlations.py`
