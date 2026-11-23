# Signed, multiplicity-edited HSQC processing

Add a `phase` block to the HSQC processing recipe to recover signed
absorption spectra with `heteronuclear.process_hsqc()`. For supported NUS
acquisitions, omitting this block selects the historical nine magnitude maps.

The [theory guide](HSQC_THEORY.md) derives the pulse-program conventions,
filter-delay correction and reconstruction used here.

## Acquisition requirements

The reader checks four tiled float64 planes, padding, raw time units and actual
sampling indices. Signed processing additionally requires the audited embedded
`hsqc.jxp` collection, nested carbon phase list, opposite decoding gradients
and two half-dwell evolution increments. Quoted strings and Delta `--` comments
are removed before these checks, so examples and comments cannot satisfy them.
Both listed-time Poisson-gap NUS and
uniform `sampling=Linear` data are supported for this encoding; uniform data
require the signed path, and a recipe without `phase` is rejected. Other pulse
programs fail rather than borrowing this convention.

For the decoded complex channels `b0=R0-iI0`, `b1=R1-iI1`, the pulse program
requires `P=b0`, `N=i*b1`. Form `C=(P+N)/2`, `S=(P-N)/(2i)`; transform and phase
both along proton F2. The carbon F1 input is `Re(C)+i*Re(S)`. Its companion
`Im(C)+i*Im(S)` retains direct dispersion. This is why taking the real part of
the old magnitude pipeline, or simply reflecting an echo, is insufficient.

## Phase settings and receiver delay

Each dimension uses `exp(+i*(p0_deg+p1_deg*f/SW))`, where `f=0` is the
acquisition carrier. `p1_deg` spans the **full spectral width**, even after
cropping. Referencing the ppm axes does not change the phase pivot. This is a
different pivot from the toolkit's existing 1D `index/N` phase convention.

Use `direct_skip: "digital_filter"` to read the original JEOL `orders` and
`factors` lists. It requires active filtering and the audited raw `Np` state.
The FIR delay `D` gives a startup removal `s=ceil(D)` and a correction
`p1_DSP=360*(D-s)`. The processor calculates the delay from each file.
For example, a delay of 19.6875 dwell periods gives a 20-point skip and
a −112.5° correction across the full spectral width. With this option, the direct phase
block contains the **residual** correction after DSP compensation.

An explicit integer `direct_skip` retains a useful manual alternative: the
phase block then contains the **total** correction after that skip. To convert
an empirically fitted total phase to the metadata mode, leave p0 unchanged and
set `p1_residual=p1_total-360*(D-s)`. Acquisition and analog/pulse phase terms
are not included in the FIR calculation, so the calibrated residual need not
be small; it can be comparable to the FIR term itself.

Determine phases from declared calibration signals or an independently checked
processing session. A global 180-degree phase choice fixes which class is
positive. With positive CH/CH3 calibrants, ordinary CH2 peaks should be
negative. Hold out other known signals for sign and shape checks. Avoid a
positive-only automatic phase objective on edited spectra. CHCl3's large
one-bond coupling and solvent isotopologues require special attention to
editing response.

To process your acquisition, set `raw_path` to its JDF file. This Python
fragment also needs your calibrated phase values in degrees
(`h_p0`, `h_p1`, `c_p0`, `c_p1`) and reference shifts in ppm (`dh`, `dc`):

```python
from nmrtoolkit.heteronuclear import process_hsqc

settings = {
    "direct_skip": "digital_filter",
    "direct_nfft": 8192,
    "indirect_nfft": 2048,
    "reference": {"proton_shift_ppm": dh, "carbon_shift_ppm": dc,
                  "source": "Referenced companion spectrum / stated reference"},
    "phase": {
        "direct": {"p0_deg": h_p0, "p1_deg": h_p1},
        "indirect": {"p0_deg": c_p0, "p1_deg": c_p1},
        "source": "Calibration signals and fit record; independent holdouts"
    },
    "direct_lb_hz": 2.0,
    "indirect_decay": 0.2,
    "taper_fraction": 0.2,
    "first_point": {"direct": 0.5, "indirect": 0.5},
    "thresholds": [0.004, 0.001],
    "iterations": 180
}
spectrum, stages = process_hsqc(raw_path, settings)
```

These FFT sizes and windows are examples, not universal acquisition corrections.
The code rejects truncating FFT sizes. Direct broadening is in Hz; indirect
windowing is `exp(-pi*indirect_decay*grid_index/grid_size)`, followed by the
declared end taper. First-point weights are explicit and applied after NUS
reconstruction in F1, so measured-point residuals refer to unweighted data.
The 0.5 default is the endpoint correction for a sample at t=0. With
`direct_skip: "digital_filter"`, the first retained direct sample lies `s-D`
dwell periods after the FIR-delayed origin (0.3125 in the example above),
so compare direct weights 0.5 and 1.0 and state the choice explicitly.
The default is unchanged so validated recipes keep their values. Changing it
adds a constant F2 term before phasing; frequency-dependent phase correction
and nonlinear NUS reconstruction can make the final difference nonconstant.
No baseline correction, symmetry, peak-specific sign changes or positivity
constraint is applied.

## Outputs and use

- `schedule_fft`, `conservative`, `sensitive` are signed absorption maps.
- `quadrature_norm_*` are phase-invariant four-quadrature norms for comparison,
  not edited spectra or the previous geometric-mean magnitude algorithm.
- Saved stages retain the raw acquired channels, schedule, windows,
  direct-transformed cosine/sine channels and complex F1 output for both direct
  quadratures at each reconstruction strength. These contain all four real
  quadratures. Metadata includes raw SHA256, encoding checks, filter delay,
  settings, phase convention, map kinds and reconstruction residuals.
- NUS uses the shared FISTA solver with a group penalty across the two complex
  direct quadratures. Their common shrinkage preserves phase-rotation
  covariance and editing signs. Uniform acquisitions bypass sparse inference:
  all three signed maps equal the grid FFT, and their `reconstruction` entries
  report `reconstructed: false` with no threshold or penalty.
- Existing plots/viewer show positive blue and negative dashed orange contours.
  Use `plot_options: {"map_name": "sensitive", "contour_fraction": 0.01}` in a
  recipe when appropriate; compare the other maps and inspect slices.
- Correlation boxes and strip profiles automatically search either sign for
  maps declared `signed absorption`, retaining the measured sign. Explicit
  `absolute=False` / `reduction="max"` retain their literal meaning.
  `reduction="absmax"` returns the signed value of greatest absolute height.

Preserve the metadata-defined passband and full carbon window for the main
export. Detail crops are optional. Carbon folding remains periodic and is
reported in metadata. The smaller numerical FFT spacing from zero filling is
not improved native resolution. NUS agreement is a processing check within one
acquisition, not a replicate or proof of a weak crosspeak.

## Verification with generated data

From the repository root, use the Python environment installed for the toolkit.
The following tests generate their own FIDs and JEOL parameter records. They
check off-grid positive and negative crosspeaks, all four quadratures against
an independent Fourier transform, phase pivots after cropping and referencing,
sign and phase preservation during NUS reconstruction, and the filter delay.

```shell
python -m pytest -q Scripts/nmrtoolkit_tests/test_hsqc_phase.py Scripts/nmrtoolkit_tests/test_hsqc_independent.py Scripts/nmrtoolkit_tests/test_jeol_metadata.py
```

For an experimental spectrum, set the phases using declared calibration signals,
then inspect the signs and full line shapes of held-out CH₂ and CH/CH₃ signals.
Compare the grid FFT and both reconstructed maps for sidelobes or overlapping peaks.
