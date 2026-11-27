# Signed, multiplicity-edited HSQC processing workflow

Agent workflow for processing audited JEOL P/N edited HSQC acquisitions (both NUS and uniform `sampling=Linear`) into signed absorption spectra with `mode: "hsqc"` and a calibrated `phase` block. Omitting `phase` falls back to legacy magnitude NUS ([2D_PROCESSING.md](2D_PROCESSING.md)) and is rejected for uniform acquisitions.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit inspect sample_hsqc.jdf
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe hsqc_recipe.json --run trial1
.\.venv\Scripts\python.exe -m nmrtoolkit correlate "$run\spectrum.npz" --recipe corr.json
.\.venv\Scripts\python.exe -m nmrtoolkit plot "$run\spectrum.npz" --map sensitive --contour-fraction 0.01 --out "$run\hsqc.png"
```

## 1. Pre-flight and phase calibration workflow

1. **Inspect metadata first:** Run `nmrtoolkit inspect <file.jdf>` to confirm `mode` is `hsqc_nus` or `hsqc_uniform` and `phase_sensitive_encoding.verified` is `true` (other pulse programs fail loudly). Check `digital_filter` (`"TRUE"`) and `digital_filter_status` (`"Np"`) before using `direct_skip: "digital_filter"`.
2. **Understand the phase convention:** Both axes apply `exp(+i * (p0_deg + p1_deg * f / SW))`, where `f = 0` is the acquisition carrier and `p1_deg` spans the **full spectral width** even after `crop_ppm` or referencing. This pivot differs from the 1D `index/N` convention.
3. **Choose `direct_skip` consistently with `phase.direct`:**
   - `direct_skip: "digital_filter"` computes FIR delay `D`, skips `s = ceil(D)` points, and auto-applies `p1_DSP = 360 * (D - s)`. Supply only the **residual** direct phase in `phase.direct` (still may be sizable due to analog/pulse delays).
   - Explicit integer `direct_skip` expects the **total** direct phase in `phase.direct`. To convert from total to `"digital_filter"`, keep `p0_deg` unchanged and set `p1_residual = p1_total - 360 * (D - s)`.
4. **Calibrate phases and sign without positive-only autophasing:**
   - Never run a positive-only autophase objective on multiplicity-edited HSQC. Fit or verify F2 (`direct`) and F1 (`indirect`) phases on slices/complex stages (`intermediates.npz`) of clean calibration crosspeaks.
   - Fix the global 180° sign convention against known peaks (e.g., CH/CH₃ positive → ordinary CH₂ negative). Do not calibrate sign on CHCl₃ alone (large `¹J_CH` and solvent isotopologues distort editing response).
   - **Holdout check:** Verify both signs and absorptive 1D line shapes (no dispersive wings) on independent known CH/CH₃ and CH₂ peaks not used for calibration.
5. **Check `first_point` weighting:** Defaults are `{"direct": 0.5, "indirect": 0.5}` (applied in F1 after NUS reconstruction so measured residuals reflect unweighted data). With `direct_skip: "digital_filter"`, the first retained point lies `s - D` dwell periods after the FIR origin, so compare `first_point.direct` = 0.5 vs 1.0 and record your choice.

## 2. Recipe keys and minimal template

| Key | Required? | Notes / defaults |
|---|---|---|
| `direct_skip` | Yes | `"digital_filter"` or nonnegative integer. |
| `direct_nfft`, `indirect_nfft` | Yes | Must not truncate acquired data or physical F1 grid (no even-size restriction). |
| `reference` | Yes | `proton_shift_ppm`, `carbon_shift_ppm`, `source` (all required). |
| `phase` | Yes | `direct: {p0_deg, p1_deg}`, `indirect: {p0_deg, p1_deg}`, `source` (calibration + holdout record). |
| `direct_lb_hz`, `indirect_decay`, `taper_fraction` | No | Defaults `2.0`, `0.2`, `0.2`. Indirect window is `exp(-pi*indirect_decay*k/grid_size)` × end taper. |
| `first_point` | No | `{"direct": 0.5, "indirect": 0.5}` (values in `[0, 1]`). |
| `thresholds`, `iterations`, `crop_ppm` | No | Defaults `[0.004, 0.001]` and `180`; optional `crop_ppm` on referenced proton axis. |

```json
{
  "source": "../../RawSpectra/sample_hsqc.jdf",
  "mode": "hsqc",
  "processing": {
    "direct_skip": "digital_filter",
    "direct_nfft": 8192,
    "indirect_nfft": 2048,
    "reference": {"proton_shift_ppm": 0.0, "carbon_shift_ppm": 0.0, "source": "Companion 1H / solvent reference"},
    "phase": {
      "direct": {"p0_deg": 0.0, "p1_deg": 0.0},
      "indirect": {"p0_deg": 0.0, "p1_deg": 0.0},
      "source": "Calibrant peaks and held-out CH/CH2 checks"
    },
    "direct_lb_hz": 2.0,
    "indirect_decay": 0.2,
    "taper_fraction": 0.2,
    "first_point": {"direct": 0.5, "indirect": 0.5},
    "thresholds": [0.004, 0.001],
    "iterations": 180
  },
  "plot_options": {"map_name": "sensitive", "contour_fraction": 0.01}
}
```

## 3. Outputs and review checks

- **Maps:** `schedule_fft`, `conservative`, `sensitive` are `signed absorption` (positive blue, negative dashed orange in plots/viewer). `quadrature_norm_*` are phase-invariant diagnostics—use for phasing/artifact comparison, never for multiplicity editing.
- **Uniform vs NUS:** Uniform acquisitions bypass FISTA (`reconstructed: false`; all three signed maps equal the grid FFT). For NUS, compare `schedule_fft`, `conservative`, and `sensitive` plus 1D slices for sidelobes or overlaps; NUS agreement is not replicate proof of a weak crosspeak.
- **No implicit corrections:** No baseline subtraction, symmetrization, peak-specific sign flipping, or positivity constraint is applied. Keep the full passband and carbon window for the main export; check `carbon_axis_limits_ppm` and `carbon_spectral_width_ppm` in `processing.json` for periodic carbon folding.
- **Correlation extraction (`correlate`):** On `signed absorption` maps, `region_maxima` and `strip_profile` automatically search either sign (`absolute=True` / `reduction="absmax"`) while preserving the measured sign (see [2D_PROCESSING.md](2D_PROCESSING.md#4-correlation-and-strip-extraction-correlate--correlationspy)).

**Verification:** `.\.venv\Scripts\python.exe -m pytest -q Scripts/nmrtoolkit_tests/test_hsqc_phase.py Scripts/nmrtoolkit_tests/test_hsqc_independent.py Scripts/nmrtoolkit_tests/test_jeol_metadata.py`
