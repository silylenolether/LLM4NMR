# Shared-code review and NMR processing: assistant and code roles

Reviewed **23 October 2026**. The shared packages are useful and reasonably compact.
Recommendation 1 below is implemented. The remaining recommendations are proposals;
memory and speed optimizations are deferred while the code runs comfortably on this computer.

**The division of work:** you provide the experimental context; I choose and
review the analysis approach; the Python code performs the numerical operations
and its implemented checks. The recipe connects those decisions to the calculation.
Below, **“I” means the assistant working in this chat**, and **“code” means the
shared toolkit and its numerical libraries**.

Contents: [recommendations](#1-next-code-changes), [roles and detailed workflow](#2-workflow),
[functions](#3-what-each-part-does), [code examples](#4-code-and-small-examples),
[saved files](#5-what-to-inspect), [2D workflows](#6-typical-2d-workflows-in-this-project),
[documentation checks](#7-documentation-checks).

## 1. Next code changes

| Priority | Change | Evidence and intended benefit |
|---|---|---|
| 1 — implemented | Tighten phase-quality validation and reporting | [processing.py](../../Scripts/nmrtoolkit/processing.py) requires finite positive `max_rms` and `max_anchor_residual_deg` limits. Anchor diagnostics record the number of anchors, whether a consistency check is available, and the residual degrees of freedom. Two-anchor recipes remain supported with their existing calculations. |
| 2 | Reduce 2D map memory | [models.py](../../Scripts/nmrtoolkit/models.py) converts float32 maps to float64; [storage.py](../../Scripts/nmrtoolkit/storage.py) loads every map even for a one-map static export. Nine 2048×8192 maps grow from **576 to 1,152 MiB**, before extra copies. Preserve supplied float32 precision and offer selected-map loading for static exports; retain complete saved data and viewer-state checks. |
| 3 | Read and hash each JDF once | [cli.py](../../Scripts/nmrtoolkit/cli.py) pre-inspects, then the processor reads again; each route also rereads for the hash. Currently **four full-file reads**. First hash the bytes already loaded, then reuse the validated acquisition while preserving existing path-based calls. |
| 4 | Make Signals cache writes recoverable | [snapshots.py](../../Scripts/SignalsAPI/snapshots.py) skips unreadable cached manifests during retrieval. [client.py](../../Scripts/SignalsAPI/client.py) writes JSON directly to its destination. Writing to a temporary file before replacement would protect an existing cache entry if the write is interrupted. |
| 5 | Consolidate viewer refreshes | In [viewer.py](../../Scripts/nmrtoolkit/viewer.py), callbacks and explicit calls both redraw labels. Synthetic checks found **2 redraws for Fit Y, 3 for Focus, 5 for Reset**. Finish each action with one refresh while retaining toolbar callbacks. |

Keep the different complex-phase fits, absorptive measurement fits, and 2D
comparison maps: each serves a distinct scientific check. Changes to array
precision or loading should rerun the existing numerical and display regressions.

## 2. Workflow

A **recipe** is the JSON file containing the sample-specific settings.
The **FID** is the recorded time signal. Processing turns it into a phased,
referenced spectrum; measurement then extracts areas, positions and line-shape fits.

### 2.1 Who supplies what?

| Participant | Main responsibility | Concrete example |
|---|---|---|
| **You and the experimental record** | Establish what the tube contains and what question matters: sample stage, solvent/treatment, storage history, standard addition and intended chemistry. | “This is an extracted aliquot taken before the second GBL addition.” |
| **Instrument / JDF file** | Supply the acquired signal and recorded parameters, including observation frequency, sweep width, carrier and stored dimensions. | The GBL file records an observation frequency of approximately 500.134914 MHz. |
| **Me, using the available tools** | Connect notes to files; choose processing and measurement settings; run the tools; examine numbers and figures; compare alternatives; interpret the chemistry and explain the evidence. | Choose a clean solvent reference and a triplet model for a known GBL signal, then review their fitted shapes. |
| **Python toolkit** | Decode data, execute the recipe, estimate numerical parameters, apply checks, and return or save results. | Fit the reference center and calculate the exact ppm shift. |

The shared toolkit has no built-in language-model call. ACME, least-squares
fitting and peak detection are numerical algorithms. My reasoning happens while
I prepare inputs, choose tool calls and assess their outputs. When I report a
fitted number, it should come from a calculation or inspected result file.

### 2.2 The workflow between us and the code

```mermaid
flowchart TD
    U["You / notes: sample history and chemical question"] --> A["Assistant: identify files and inspect context"]
    A --> C["Code: inspect acquisition metadata"]
    C --> D["Assistant: choose trial recipe and apodization candidates"]
    D --> E["Code: process and measure each candidate in a separate run"]
    E --> F["Assistant: inspect spectra, fits and diagnostics"]
    F --> G{"Assistant: select suitable apodization and processing?"}
    G -- "Revise settings with evidence" --> D
    G -- "Experimental fact needed" --> U
    G -- "Yes" --> H["Assistant: choose integration windows, counts and fit models"]
    H --> I["Code: calculate measurements, sensitivities and fit warnings"]
    I --> J["Assistant: review overlaps, stability and chemical consistency"]
    J -- "Revise measurement model" --> H
    J --> K["Assistant: report assignments, evidence and useful follow-up"]
    K --> V["You: use the result to guide experimental work"]
    classDef human fill:#eef6ee,stroke:#47804b;
    classDef assistant fill:#eaf2fb,stroke:#376a9e;
    classDef code fill:#fff4df,stroke:#aa7728;
    class U,V human;
    class A,D,F,G,H,J,K assistant;
    class C,E,I code;
```

**The review loop is performed by me; it is not built into `process_1d()`.**
That function runs all requested processing stages without pausing for visual
approval between them. I can inspect saved intermediate arrays afterward or run
lower-level functions to investigate a particular stage. Measurement is a separate
call, so it can be revised without repeating the FID transformation.

### 2.3 Numerical workflow from processing to measurement

```mermaid
flowchart TD
    A["JDF acquisition + JSON recipe"] --> B["cli.run_processing: check input and create new run"]
    B --> C["reading.read_jdf: decode complex FID"]
    C --> D["transform_fid: skip startup, apply window, FFT and ppm axis"]
    D --> E["Initial phase: ACME or manual p0 / p1"]
    E --> F["Optional reference fit: shift the ppm axis"]
    F --> G["Optional phase anchors: fit and apply a phase line"]
    G --> H["Optional global baseline: subtract from real signal"]
    H --> I["Spectrum1D + intermediate arrays + diagnostics"]
    I --> J["Save run; inspect phase, reference and baseline"]
    J --> K["measure: local baselines, integrals, peaks and fits"]
    J --> L["plot / view: display and annotate"]
    K --> M["Measurement tables, background plots and fit residuals"]
    G -. "failed quality check" .-> X["Stop; CLI records failed.json for an established run"]
```

In plain text: **decode → skip/window/FFT → phase → reference → phase refinement
→ optional baseline → inspect → measure**. Referencing changes horizontal
coordinates; phasing mixes real/imaginary components; baseline correction changes
the real intensity background.

#### Numerical detail: what I choose, what the code calculates

Here `fid` is a complex time-signal array, `x` is its eventual ppm axis, `z` is
the complex frequency-domain signal, and `y = z.real` is the signal used for ¹H
measurements. A complex value retains the two quadrature channels needed for
phase correction. The tables separate choices from calculations within a
single processing run; the review and rerun decisions belong to the outer loop.

| Numerical stage / function | My role: inputs and decisions | Code's role: operation and result |
|---|---|---|
| **1. Decode** — `read_jdf` | Select the acquisition and check its sample context. | Decode metadata and valid samples; form the project convention `fid = real - 1j*imag`; check lengths, finite values and stored zero padding. `process_1d` converts recorded observation frequency from Hz to MHz. |
| **2. Remove startup points** — `transform_fid` | Choose `skip`; compare nearby choices if startup behavior affects phase or line shape. | Retain `fid[skip:]`. With `N` retained points and sweep width `SW`, construct `time = arange(N)/SW` in seconds. The code checks that at least two points remain. |
| **3. Weight the FID** — `transform_fid` | Compare candidate `lb_hz` values before selecting one for the question (Step 2b). | Multiply each retained point by `exp(-pi*lb_hz*time)`. At 1 s, weights for 0, 0.1, 0.3 and 0.5 Hz are approximately 1.000, 0.730, 0.390 and 0.208. Zero broadening retains every point's amplitude. |
| **4. FFT and initial axis** — `transform_fid` | Choose `nfft` large enough to retain the data and provide a useful plotted grid. | Zero-fill if requested, calculate and center the FFT, and form `x = carrier_ppm + frequency_hz/obs_mhz`. The plotted spacing is `SW/(nfft*obs_mhz)` ppm. A finer grid helps locate/display features but adds no acquired time information. |
| **5. Initial phase** — `apply_phase` or `autops` | Select ACME or manual angles; inspect the resulting real/imaginary shapes. | Manual phasing multiplies by `exp(i*phase)`, with a constant term plus a linear ramp. ACME instead searches for the two phase angles using its numerical score. Both return a complex spectrum. |
| **6. Reference fit** — `fit_complex_anchor` | Supply a justified species/model, raw-axis search center, half-width, target ppm and any coupling seed. | Fit both real and imaginary data with a multiplet plus complex linear background. Estimate center, width, amplitude, phase and applicable J values. Compute `shift = target - fitted_center`, then replace `x` by `x + shift`; this step leaves `z` unchanged. |
| **7. Anchor phase refinement** — `process_1d` | Choose clean anchors across the relevant ppm range, with appropriate models and bounds. | Fit their local phases on the referenced axis; unwrap phases; estimate `phase(x) = a*x + b`; calculate residuals and apply `z *= exp(-1j*phase(x))`. The phase values in this calculation are radians. |
| **8. Optional global baseline** — `polynomial_baseline` | Choose genuinely quiet regions and degree 0–3, or omit this correction. | Use their median for degree 0, or fit polynomial coefficients for degrees 1–3. Subtract the resulting real baseline from `z`, retaining the baseline array and diagnostics. |
| **9. Package/export** — `Spectrum1D`, CLI | Review the exported spectrum and diagnostics before selecting measurements. | Validate and package the axis, complex signal and metadata. The CLI saves the spectrum, intermediate stages, recipe, figures and completion/failure records. |

Three common controls therefore change different things: **reference shifts the
axis; phase rotates complex intensity; baseline subtracts a real background**.
For instance, moving a peak to the correct ppm does not itself correct its
dispersive line shape. A phase correction can improve that shape while leaving
the ppm coordinates unchanged.

#### The numerical handoff from spectrum to measurement

`measure()` receives an already processed `Spectrum1D` and a separate measurement
recipe. It has no FFT or automatic reprocessing step.

| Measurement stage / function | My role: inputs and decisions | Code's role: operation and result |
|---|---|---|
| **Select regions** — `_region`, `_exclusions`, `_segments` | Choose the signal window and identify specific overlaps to exclude. | Validate bounds and subtract excluded intervals from the integration window. Excluded gaps remain separate rather than being bridged by integration. |
| **Local background** — `_flank_baseline` | Choose two suitable regions outside and on opposite sides of the signal. | Calculate a median ppm and median intensity in each flank. Join those two anchor points with a straight line `b(x)`. This estimates the local residual background even when global baseline correction was used earlier. |
| **Area calculation** — `_area` | Check that the window includes the intended signal and that any missing/overlapping part is handled explicitly. | Interpolate intensity at interval endpoints and use trapezoidal integration. Return `raw = integral(y dx)`, `background = integral(b dx)`, and `net = raw - background`, in intensity·ppm. |
| **Normalization** — `measure` | Choose the reference integral and its proton count; supply the proton count for each assigned signal. | Calculate `factor = reference_H/reference_net_area`, then `normalized_H = net_area*factor`. Divide by the signal's supplied proton count to obtain its molecule ratio to the reference. |
| **Window sensitivity** — `measure` | Choose a sensible boundary variation and judge whether it changes the conclusion. | Expand and contract both the signal and reference windows by the configured amount. Baseline anchors and exclusions stay fixed. Report each recalculated result and any invalid variation. This tests window choice, not replicate variability. |
| **Line-shape fitting** — `_fit` | Choose components, Lorentzian/Voigt shapes, starting positions, bounds and any fixed J values. | Optimize component parameters and a local linear background against the real data. Return component curves, residuals, full model areas, included-window areas and fit warnings. |
| **Peak/spacing checks** — `_peak_measurements`, `measure` | Supply search/noise regions and decide which picked lines belong together. | Detrend the declared noise regions, estimate noise using median absolute deviation, and detect peaks with the configured prominence/separation rules. Convert specified adjacent ppm spacings to Hz using the observation frequency. |

For a concrete baseline example, suppose a selected window has raw area 12 and
estimated background area 2. The net area is 10. If the reference net area is 20
and represents 2 H, the code reports `10 * 2/20 = 1.0` normalized H. The calculation
is automatic; choosing appropriate baseline regions, reference identity and
proton counts is my responsibility, using the experimental evidence.

The two fit types solve different problems. `fit_complex_anchor()` uses both
channels to estimate phase and/or a reference center. Measurement `_fit()` uses
the phased real spectrum to estimate components and their areas. I choose which
question a fit is intended to answer and assess its model accordingly.

### 2.4 Decisions and calculations, step by step

**Step 1 — Establish the sample and read its acquisition.**

I connect the filename to the experimental notes and previous measurements. I
check whether it is a crude, fraction, aliquot or repeat acquisition of the same
tube, and ask for missing facts when they change the interpretation. The code
reads the JDF and checks its encoding, array lengths, valid points and zero
padding. It obtains the frequency and sweep parameters from the file and computes
a source hash. The hash identifies the file bytes; the tube's experimental
identity comes from the record we attach to those bytes.

**Step 2a — Choose startup removal and FFT size; prepare weighting trials.**

I select `skip`, `lb_hz` and `nfft` based on the acquisition and inspected output,
using earlier validated settings as starting points where appropriate. For
example, a skip sensitivity check can compare nearby choices, while a
no-broadening comparison shows whether a close multiplet is being obscured.
The code removes exactly the requested startup points, applies the exponential
window, performs the FFT and constructs the ppm axis. It checks that the FFT
will not truncate the retained signal. The choice of a suitable skip or degree
of smoothing remains part of my review.

**Step 2b — Compare apodization before accepting a broadening value.**

Apodization means weighting the time signal before the FFT. The current 1D
processor exposes exponential weighting through `lb_hz`; `0` is the unweighted
(rectangular) comparison. Start with **0, 0.1, 0.3 and 0.5 Hz** for a comparison,
then extend the range if the observed noise or overlap warrants it. These are
trial values, not automatic defaults. The current 1D recipe has no Gaussian or
sine-window option; changing window families would require a separate code change.

| Part of the comparison | My role | Code's role |
|---|---|---|
| Set up trials | Choose candidates and useful strong, weak and closely spaced features. Check that the noise region is quiet. | Copy one recipe and change only `lb_hz`; keep the raw file, skip, FFT size, fit models, integration windows and baseline regions fixed. |
| Process each candidate | Inspect the phase and reference fits in each run. | Re-run Steps 3–6, retaining each spectrum, settings and intermediates. ACME and local fits re-estimate their parameters for each weighted spectrum. |
| Measure provisionally | Choose comparable regions and assess whether their models are suitable. | Re-use the same measurement recipe; return noise, line widths, J values, net areas, normalized integrals, fit warnings and boundary sensitivity. |
| Compare and select | Look for useful noise reduction while retaining the separation and area stability needed for the question. Examine weak features and fitted residuals. Record the selected value and reason. | Save a table and overlaid spectra using one common intensity scale. The example code does not rank candidates or select a winner. |

The provisional measurements are a processing check; final measurements follow
the accepted processing recipe. This is an **outer loop over complete runs**,
because the effect of a window should be judged after phasing and referencing.
Since fitted parameters are re-estimated, changes can include the optimizer's
response as well as the direct weighting effect; inspect those diagnostics too.

For a close doublet or overlapping impurity, prioritize retained separation and
stable J/areas. For detecting a weak isolated peak, compare its visibility against
the same quiet-region noise. Smoother appearance alone is insufficient. Compare
both raw net areas and normalized ratios: normalization fixes the reference at
its chosen proton count even when its own area changes. Use wider/narrower-window
sensitivity results to investigate changes near integration edges. Preserve a
low-broadening version when it provides useful resolution evidence.

The runnable [GBL comparison](#apodization-comparison-before-selecting-a-recipe)
below illustrates the complete loop. For a new mixture, replace the reference
recipe, noise region and measurement selections with ones reviewed for that sample.

**Step 3 — Obtain the initial phase.**

I select automatic ACME or a manually specified correction. With ACME, the
algorithm estimates `p0` and `p1`; I do not supply their final values. With
manual phasing, the supplied angles are applied directly. If the recipe omits
`phase`, the current default is manual **0°/0°**. After processing I inspect
peak symmetry, negative lobes and the real/imaginary shapes. A useful automatic
starting estimate can still need the anchor refinement described below.

**Step 4 — Establish the chemical-shift reference.**

I select the reference species, target ppm, search window and line model from
the sample context and observed pattern. For example, a residual-MeOD reference
requires distinguishing its deuterium-coupled pattern from nearby ordinary
methanol. The code fits the specified model within the search window; it
estimates the center, width, phase, amplitude and applicable coupling values.
It then calculates `target_ppm - fitted_center` and shifts the whole axis.
The selected species/target are my inputs; the fitted center and applied shift
are numerical outputs. I check agreement with other known features before using
that axis for assignments.

**Step 5 — Refine phase using selected anchors.**

I choose relatively clean anchor signals, their windows and appropriate
singlet/multiplet models, preferably spread across the region of interest.
The code fits their complex signals, estimates each local phase, and finds a
straight phase-versus-ppm line to apply to the whole spectrum. It checks individual
fit quality and agreement with the line. Two anchors determine a line exactly;
three or more provide an additional consistency check. I examine the anchor
models and other signals afterward, including regions away from the anchors.
The saved `diagnostics["anchors"]` now includes `anchor_count`,
`consistency_check_available` and `consistency_degrees_of_freedom` (count minus two).
With two anchors these are `2`, `False` and `0`: nearly zero line residuals reflect
the construction of the line. With three anchors they are `3`, `True` and `1`.
The extra check tests agreement with a straight phase line; it does not establish
that the selected signal identities or line-shape models are correct.
The reference fit in Step 4 shifts coordinates only; its fitted phase is recorded,
and the later anchor step performs the phase refinement.

**Step 6 — Decide whether a global baseline correction is warranted.**

I inspect the background, choose quiet regions and select a low polynomial
degree if correction is useful. The code estimates the median or polynomial
from those regions, subtracts it from the real signal and retains the correction.
I check that the chosen regions are suitably quiet and that broad signals have
not been treated as background. Global correction is optional; a recipe with no
`baseline` block skips it. Local integration baselines are still handled separately.

**Step 7 — Define and calculate measurements.**

I choose each integration window, its two baseline flanks, any excluded overlap,
the proton count and the normalization reference. The code calculates a line
through the median flank levels, integrates the selected signal and background,
and reports raw, background and net areas. It also expands/contracts the windows
by the specified amount and remeasures the normalization reference for each
variation. I inspect the background plot and judge whether the number is stable
enough for the intended comparison. Excluding an overlap or subtracting a fitted
component must be recorded with the affected region and its effect on the area.

For overlapping line-shape fits, I choose the number of components, model types,
starting positions and plausible bounds. The optimizer estimates their centers,
widths, areas and usually J values; `fixed_j=True` holds the supplied J values
fixed. I compare residuals and alternative models where overlap makes the result
ambiguous. Peak picking similarly returns numerical candidates from selected
noise/search regions; I evaluate their chemical meaning.

**Step 8 — Interpret, report and decide the next experiment.**

I combine measured shifts, couplings, areas and available 2D correlations with
sample history, prior experiments and appropriate references. I evaluate the
intended product alongside meaningful alternatives and retain stable unknown
labels. The report distinguishes confirmed observations, supported assignments,
tentative candidates and unidentified signals. The code supplies the underlying
measurements and plots; my report explains how those observations support the
chemical conclusions. You can then use the result to choose isolation,
remeasurement or another discriminating experiment.

### 2.5 What is automatic, and what happens when something looks wrong?

| Situation | Current code behavior | My next action |
|---|---|---|
| Invalid encoding, truncated data or malformed required settings | Raises an error at the applicable check. | Explain the cause, check the source/recipe, and choose a supported route where available. |
| Reference or phase-anchor fit fails its quality/bound checks | Stops processing. The CLI records the failure after its run has been established. | Inspect the region and model; consider a cleaner anchor, different justified window/model, or a processing comparison. A failed fit is a reason to investigate. |
| Absorptive measurement fit does not converge, approaches bounds or has dependent parameters | Returns fit results with warnings. | Review the warnings, residuals and alternative explanations before using the fitted area or J. |
| `completed.json` exists | Processing and the configured exports completed. | Inspect the scientific suitability of the output. This is the point at which I decide whether to measure, revise or report. |
| An integration window looks reasonable numerically but includes another species | Applies the supplied window and exclusions. | Identify the overlap from the spectrum/context; revise or qualify that measurement and show its handling. |

I preserve alternative runs when a processing choice could change the conclusion.
The usual response is to examine the evidence and revise the relevant choice,
rather than treat looser fit limits as the routine fix. `max_rms` (default 0.08)
and `max_anchor_residual_deg` (default 10 degrees) must be finite positive numbers;
NaN, infinities, zero, negative values and booleans raise a clear error. These
checks cover the reference fit as well as phase-anchor fits where applicable.

## 3. What each part does

| Part / main functions | Role in ¹H processing |
|---|---|
| [Entry point](../../Scripts/nmrtoolkit/__main__.py); [CLI](../../Scripts/nmrtoolkit/cli.py): `main`, `run_processing` | Reads the recipe, resolves its source path, chooses the processor and saves a new run. Existing destinations are refused. |
| [Reader](../../Scripts/nmrtoolkit/reading.py): `parse_jdf`, `_mode`, `read_jdf`; `JDFData` | Uses nmrglue to decode JEOL metadata/binary data, checks encoding, lengths, finite values and zero padding, then returns the valid FID. This project's complex convention is **real − i·imaginary**. Sweep width, carrier and observation frequency come from acquisition metadata. |
| [Transform](../../Scripts/nmrtoolkit/processing.py): `transform_fid` | Checks skip/FFT sizes; removes `skip` startup points; multiplies by an exponential window; Fourier-transforms and centers the frequency bins. `lb_hz` trades sharper lines for stronger attenuation of late FID data. Larger `nfft` zero-fills for a finer grid, without adding acquired resolution. |
| [Initial phase](../../Scripts/nmrtoolkit/processing.py): `apply_phase`; nmrglue `autops` | Manual `p0` rotates all points equally; `p1` adds a linear ramp across the spectrum. ACME searches these angles using a score based on the real spectrum's derivative entropy and negative intensity. It supplies a starting phase estimate. See the primary [manual-phase](https://nmrglue.readthedocs.io/en/latest/reference/generated/nmrglue.process.proc_base.ps.html) and [automatic-phase](https://nmrglue.readthedocs.io/en/latest/reference/generated/nmrglue.process.proc_autophase.autops.html) API documentation. |
| [Local complex fit](../../Scripts/nmrtoolkit/processing.py): `fit_complex_anchor`; [patterns](../../Scripts/nmrtoolkit/_multiplets.py): `line_pattern` | Fits a configured singlet/multiplet plus complex linear background to both channels. Estimates center, width, J and phase; checks convergence, residual and parameter bounds. The configured `width` is a **half-width** in ppm. |
| [Referencing](../../Scripts/nmrtoolkit/processing.py): reference block in `process_1d` | Fits near the reference's **instrument-axis** `center`, then adds `target_ppm − fitted_center` to every ppm coordinate. Example: fitted 7.2477 → target 7.2600 gives +0.0123 ppm. This step records the fitted phase but applies only the coordinate shift. |
| [Phase refinement](../../Scripts/nmrtoolkit/processing.py): anchors block in `process_1d` | Fits anchors on the **referenced** axis, unwraps their phases and fits a straight phase-versus-ppm line. Multiplication by `exp(-i × phase_line)` corrects the whole complex spectrum. Two anchors define a line; three or more can test agreement with that line. Individual anchor-fit checks apply in either case. |
| [Global baseline](../../Scripts/nmrtoolkit/processing.py): `polynomial_baseline` | Optional correction using explicitly chosen quiet regions: degree 0 uses their median; degrees 1–3 fit a polynomial. Subtracts it from the real component and retains the correction separately. |
| [Container](../../Scripts/nmrtoolkit/models.py): `Spectrum1D`; [storage](../../Scripts/nmrtoolkit/storage.py): `save_spectrum`, `load_spectrum` | Packages the ppm axis, complex signal and metadata. Arrays are checked, copied, stored ascending and made read-only; plots display high ppm on the left. `save_spectrum` stores the spectrum and metadata; the CLI saves intermediate arrays separately. |
| [Measurements](../../Scripts/nmrtoolkit/measurements.py): `measure`, `flank_baseline`, `integrate_region`, `fit_lineshape` | Works on the **phased real signal**. Each integral uses its own two baseline flanks, excludes declared overlaps and interpolates window edges. Fits separate configured Lorentzian/Voigt components, including first-order `td`, `dt`, and `tt`, and retain residuals. Coupling order follows the pattern letters. A full fitted-model area differs from a finite-window integral. |
| [Local fitting](../../Scripts/nmrtoolkit/measurements.py): `fit_local_lineshape`, `compare_lineshapes` | Applies a supplied scalar phase or estimates it once with a checked complex Lorentzian anchor, then fits the corrected real profile. The comparison retains both Lorentzian/Voigt fits on identical data and masks, with full/included area differences and fit warnings. See the [example](../../Scripts/nmrtoolkit/README.md#local-phase-and-line-shape-comparison). |
| [Plots](../../Scripts/nmrtoolkit/plotting.py): `plot_spectrum`, `plot_integrals`, `plot_fit`; [viewer](../../Scripts/nmrtoolkit/viewer.py): `Viewer`, `launch` | Show spectra, backgrounds, fits and labels. Viewer area normalization uses raw signed regional area; reported measurements use the explicitly baseline-corrected areas. Display edits leave the stored numerical spectrum unchanged. |

`cosy.py`, `heteronuclear.py` and `correlations.py` handle 2D work. `SignalsAPI`
retrieves experimental records. They are separate from this basic ¹H route.

## 4. Code and small examples

The numerical core below is the actual calculation in `transform_fid`:

```python
time = np.arange(len(fid) - skip) / sw_hz
windowed = fid[skip:] * np.exp(-np.pi * lb_hz * time)
z = np.fft.fftshift(np.fft.fft(windowed, nfft))
x = offset_ppm + np.fft.fftshift(np.fft.fftfreq(nfft, 1 / sw_hz)) / obs_mhz
```

`time` is seconds, `sw_hz`/`lb_hz` are Hz, `obs_mhz` is MHz and `x` is ppm.
Thus **250 Hz / 500 MHz = 0.5 ppm**: a signal 250 Hz above a 4.0 ppm carrier
appears at 4.5 ppm under this project's convention. Here is a runnable example
containing one frequency, followed by a phase correction:

```python
import numpy as np
from nmrtoolkit.processing import transform_fid, apply_phase

t = np.arange(2000) / 2000.0                 # 1 s of synthetic time data
fid = np.exp(2j * np.pi * 250.0 * t)         # one frequency, +250 Hz
ppm, z, _ = transform_fid(fid, sw_hz=2000, obs_mhz=500,
                         offset_ppm=4, skip=0, lb_hz=0, nfft=2000)
print(ppm[np.argmax(abs(z))])                # 4.5
rotated = z * np.exp(1j * np.deg2rad(30))    # introduce a +30 degree phase
corrected = apply_phase(rotated, p0_deg=-30)
np.testing.assert_allclose(corrected, z, atol=1e-12)
```

Here `abs(z)` only locates the synthetic peak. Routine ¹H integration uses
`spectrum.real`. Manual phase arguments are degrees; fitted anchor phases are
stored in radians.

### Apodization comparison before selecting a recipe

Run this Python example from the project root with the project environment. It
uses the existing GBL reference and creates a fresh `apodization_*` directory
beside its recipe. For example, save the block as a temporary `.py` file and run
`.\.venv\Scripts\python.exe path_to_example.py`. It retains all four processing
runs and measurement/background/fit plots. If a trial fails a quality check,
inspect its `failed.json` and fit region before continuing; do not relax the
limits merely to complete a table.

The full-spectrum overlay and additional continuous OCH₂ detail use **one scale**:
the largest GBL peak in 1.9–4.6 ppm in the 0-Hz trial is set to 100. No independent
height normalization hides the changes between trials. Numerical measurement
normalization remains OCH₂ = 2 H, as specified by the reference recipe.

```python
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nmrtoolkit.cli import run_processing, run_measurement
from nmrtoolkit.storage import read_json, write_json, load_spectrum

# My choices: source, candidate windows, noise/measurement regions and models.
recipe_path = Path("Analysis/CL-000/Toolkit/gammalactone.json").resolve()
base = read_json(recipe_path)
base["source"] = str((recipe_path.parent / base["source"]).resolve())
choices_hz = [0.0, 0.1, 0.3, 0.5]
out = Path(mkdtemp(prefix="apodization_", dir=recipe_path.parent))
spectra, rows = [], []

# Code repeats the entire recipe, changing only lb_hz. Each trial is retained.
for lb in choices_hz:
    recipe = deepcopy(base)
    recipe["processing"]["lb_hz"] = lb
    trial_recipe = out / f"lb_{lb:g}.json"
    write_json(trial_recipe, recipe)
    run = run_processing(trial_recipe, output=out / f"lb_{lb:g}")
    measured = run_measurement(run / "spectrum.npz", trial_recipe)
    s = load_spectrum(run / "spectrum.npz")
    result = read_json(measured / "measurements.json")
    integral = {v["label"]: v for v in result["integrals"]}
    fit = next(v for v in result["fits"] if v["label"] == "OCH2")
    component = fit["components"][0]
    noise = result["peaks"]["noise_std_mad"]
    # Peak height above the fitted local baseline, divided by MAD noise.
    height = max(np.asarray(fit["curves"]["observed"]) - fit["curves"]["baseline"])
    rows.append(dict(lb_hz=lb, noise_mad=noise, och2_height_to_noise=height/noise,
                     och2_fwhm_hz=component["fwhm_hz"], och2_j_hz=component["j_hz"][0],
                     och2_net_area=integral["OCH2"]["net_area"],
                     coch2_H=integral["COCH2"]["normalized_H"],
                     central_ch2_H=integral["central CH2"]["normalized_H"],
                     och2_fit_warnings=fit["warnings"], measurement_warnings=result["warnings"],
                     max_anchor_residual_deg=max(abs(np.array(
                         s.metadata["diagnostics"]["anchors"]["residual_degrees"])))))
    spectra.append(s)
write_json(out / "comparison.json", rows)

# One common display scale: largest GBL peak in 1.9-4.6 ppm in the 0-Hz trial = 100.
# Each variant keeps its actual relative height; each panel has a continuous axis.
s0 = spectra[0]
mask = (s0.ppm >= 1.9) & (s0.ppm <= 4.6)
ref_index = np.flatnonzero(mask)[np.argmax(s0.real[mask])]
scale = 100.0 / s0.real[ref_index]
fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
for ax, limits in zip(axes, [None, (4.28, 4.40)]):
    shown = []
    for lb, s in zip(choices_hz, spectra):
        ax.plot(s.ppm, scale*s.real, label=f"{lb:g} Hz", linewidth=0.8)
        visible = np.ones(len(s.ppm), dtype=bool) if limits is None else (
            (s.ppm >= limits[0]) & (s.ppm <= limits[1]))
        shown.extend([min(scale*s.real[visible]), max(scale*s.real[visible])])
    lo, hi = min(shown), max(shown)
    ax.set_ylim(lo - 0.08*(hi-lo), hi + 0.18*(hi-lo))
    ax.set_xlim((s0.ppm[-1], s0.ppm[0]) if limits is None else limits[::-1])
    ax.set_xlabel("1H chemical shift / ppm")
    ax.set_ylabel("Common intensity scale")
    ax.legend(title="Exponential broadening")
    labels = base["annotations"] if limits is None else [base["annotations"][0]]
    for i, label in enumerate(labels):
        ax.text(label["ppm"], hi + (0.04 + 0.07*(i % 2))*(hi-lo),
                label["text"], ha="center", fontsize=9)
axes[0].set_title(f"Full spectrum; 0-Hz GBL peak at {s0.ppm[ref_index]:.4f} ppm = 100; no vertical clipping")
axes[1].set_title("Additional OCH2 detail; same scale, no vertical clipping")
fig.savefig(out / "comparison.png", dpi=150)
plt.close(fig)
for row in rows:
    print(row)
print("Review spectra, backgrounds, residuals and comparison table in", out)
```

Results from the local reference, rerun on 23 October 2026:

| Exponential LB / Hz | Noise MAD / a.u. | OCH₂ fitted line FWHM / Hz | OCH₂ fitted J / Hz | OCH₂ net area / a.u.·ppm | COCH₂ / normalized H | Central CH₂ / normalized H |
|---|---|---|---|---|---|---|
| 0.0 | 4.698 | 0.7645 | 7.06508 | 439.743 | 2.00230 | 1.98864 |
| 0.1 | 2.796 | 0.8526 | 7.06510 | 438.340 | 2.00243 | 1.99089 |
| 0.3 | 1.699 | 1.0340 | 7.06507 | 435.613 | 2.00338 | 1.99349 |
| 0.5 | 1.369 | 1.2200 | 7.06494 | 432.736 | 2.00477 | 1.99507 |

Here FWHM is the Lorentzian width of each fitted triplet line, not the width of
the whole multiplet. Noise is the code's detrended MAD estimate in the recipe's
11.5–12.1 ppm region. Adjacent zero-filled samples are correlated; the height/noise
ratio is a display/processing comparison, not a count of independent measurements.
Across these candidates, J changes by less than 0.0002 Hz, while the finite-window
OCH₂ area falls by about 1.6%. This tiny J spread describes processing sensitivity
for this reference; it is not an uncertainty estimate for J. All four runs passed
anchor checks and returned no measurement-fit warnings.
The OCH₂ fit still has visible structured residuals, so its fitted width and J
describe the chosen triplet model; the saved residual plots remain part of review.

**My assessment:** this reference has ample signal for checking the lower-broadening
versions. Stronger weighting produces broader lines and lower noise; 0.3 Hz remains
a workable historical reference setting, but these numbers alone do not establish
an optimum for a weak or overlapping signal in another sample. I would choose a
mixture's setting after comparing its relevant peaks and integration backgrounds.
The code supplies the comparison; I document the final choice and evidence in
that experiment's report. Existing experiment recipes are unchanged.

The local [comparison table](../../Analysis/CL-000/Toolkit/apodization_emgywej5/comparison.json)
and [full spectrum plus OCH₂ detail](../../Analysis/CL-000/Toolkit/apodization_emgywej5/comparison.png)
retain this example's numerical and visual evidence. These local analysis files,
like the raw reference, are not part of the code-only Git repository.

### Run the previously validated GBL recipe

For a real worked example, the local [GBL recipe](../../Analysis/CL-000/Toolkit/gammalactone.json)
contains the processing settings, reference, three phase anchors and integration
windows. Its `skip=20`, `lb_hz=0.3` and `nfft=262144` are acquisition-specific.
From the project root:

```powershell
$recipe = 'Analysis\CL-000\Toolkit\gammalactone.json'
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe $recipe
# Inspect the new run's spectrum and diagnostics before measuring.
.\.venv\Scripts\python.exe -m nmrtoolkit measure "$run\spectrum.npz" --recipe $recipe
.\.venv\Scripts\python.exe -m nmrtoolkit view "$run\spectrum.npz" --annotations "$run\annotations.json"
```

The rechecked GBL normalized integrals are **2.00000 : 2.00338 : 1.99349**.
For example, with the OCH₂ reference set to 2 H:
`COCH₂ normalized H = 2 × 436.349414 / 435.613008 = 2.00338`.
The denominator and numerator are net areas in intensity·ppm. Per-proton
division then allows molecule-ratio comparisons for explicitly assigned signals.

### Worked GBL example: selected inputs versus calculated outputs

This is a real re-run of the existing recipe, not a set of suggested defaults
for other samples. GBL identity and the two-proton groups come from the established
reference sample and assignment.

| Quantity | Where it comes from | Value in this example |
|---|---|---|
| Observation frequency | Instrument metadata, read and converted by code | 500.134914 MHz |
| Skip, broadening, FFT size | Explicit recipe settings selected for this acquisition | 20 points; 0.3 Hz; 262144 points |
| Initial phase method | Recipe choice | ACME |
| Initial phase angles | ACME numerical optimization | `p0 = 97.8930°`, `p1 = −173.7090°` |
| Reference model/search/target | Recipe choice | Singlet; search center 7.2478 ppm, half-width 0.04 ppm; target 7.2600 ppm |
| Fitted reference center | Complex numerical fit | 7.247708075 ppm |
| Axis correction | Code subtracts fitted center from target | +0.012291925 ppm |
| GBL OCH₂ anchor coupling | Recipe supplies starting J; code fits it | Start 7.07 Hz; fitted approximately 7.06565 Hz |
| Phase-anchor consistency | Code calculates; I review | Three anchors; maximum absolute phase-line residual approximately 1.55° |
| Integral reference and proton count | Recipe/assignment choice | OCH₂ area normalized to 2 H |
| COCH₂ net integral | Code integrates signal minus local background | 437.812560 − 1.463146 = 436.349414 intensity·ppm |
| COCH₂ normalized integral | Code scales by the measured OCH₂ reference area | 2.00338 H on the chosen relative scale |
| Assessment | My interpretation of the whole pattern and checks | The three normalized windows agree closely with the known 2:2:2 reference pattern. |

The code estimates values *within the model and regions supplied*. For example,
the recipe supplies a triplet model and initial J; fitting adjusts the J and
other numerical parameters. Deciding that a triplet is an appropriate model is
part of selecting and reviewing that recipe.

To see this division directly in Python, run the processing call first:

```python
from pathlib import Path
from nmrtoolkit.storage import read_json
from nmrtoolkit.processing import process_1d

# Input chosen by the analyst; source path is relative to the recipe file.
recipe_path = Path("Analysis/CL-000/Toolkit/gammalactone.json")
recipe = read_json(recipe_path)
source = recipe_path.parent / recipe["source"]

# Code executes all requested processing stages and returns numerical evidence.
spectrum, stages = process_1d(source, recipe["processing"])
diagnostics = spectrum.metadata["diagnostics"]
print(diagnostics["initial_phase"])
print(diagnostics["reference"]["center"], diagnostics["reference"]["shift_ppm"])
print(diagnostics["anchors"]["residual_degrees"])
```

After reviewing the spectrum and diagnostics, measurement is a separate call:

```python
from nmrtoolkit.measurements import measure

# Analyst-specified windows/models/counts; numerically evaluated by the code.
results = measure(spectrum, recipe["measurements"])
for item in results["integrals"]:
    print(item["label"], item["net_area"], item["normalized_H"])
```

These direct function calls return results in memory. The CLI commands above
also create the run files. Recipe values and numerical diagnostics are saved
automatically by that CLI; I document the rationale for selected settings and
the chemical interpretation in the reaction's analysis report. Setting choices,
calculated results and final assignments therefore have distinct records.

## 5. What to inspect

| Saved output | What it tells you |
|---|---|
| `recipe.json`, `processing.json` | Requested settings, source identity/hash, reference shift and fitted phase diagnostics. |
| `intermediates.npz` | FID, windowed FID, FFT, phased stages, reference/anchor curves, and optional baseline array. |
| `spectrum.npz`, `spectrum.csv` | Reusable processed complex spectrum; CSV columns are ppm, real and imaginary intensity in arbitrary units. |
| `overview.png`, `region_*.png`, `annotations.json` | Displayed spectrum and labels for checking phase, reference and overlaps. |
| `completed.json` / `failed.json` | Whether processing and exports completed. |
| `measurements/` | Settings, net/raw/background areas, window sensitivity, fitted components and residual/background figures. A repeat measurement needs a new `--out` directory. |

For a phase problem, inspect anchor fits and the real/imaginary shapes. For an
area problem, inspect baseline flanks, excluded overlap and sensitivity to window
edges. The saved intermediate arrays let those questions be checked directly.

## 6. Typical 2D workflows in this project

For **signed, multiplicity-edited HSQC**, use the
[phase-sensitive processing guide](HSQC_PROCESSING.md). The shared diagram
and comparison table below retain the historical magnitude workflow for
reproducing existing recipes; the signed path is described separately.

This section describes the **validated JEOL NUS magnitude workflows** currently
implemented for COSY, HSQC and HMBC. It is the processing sequence used by our
shared code; other acquisition encodings can require different quadrature or
phase handling. The supported families are checked in [reading.py](../../Scripts/nmrtoolkit/reading.py),
and the HSQC/HMBC recipe fields are implemented in [heteronuclear.py](../../Scripts/nmrtoolkit/heteronuclear.py).

### 6.1 What the two dimensions contain

For these experiments, **F2** is the directly acquired proton dimension, shown
horizontally. Each acquired indirect-time increment contains a proton FID.
**F1** comes from how those FIDs change across the indirect evolution time:
proton for COSY, carbon for HSQC/HMBC.

| Data stage | Array meaning | My role / code role |
|---|---|---|
| Decoded acquisition | Rows = acquired indirect-time increments; columns = direct FID time samples. HSQC additionally has a leading two-echo axis. | I verify experiment/sample identity. Code decodes planes, checks storage and supplies the schedule. |
| After F2 FFT | Rows still represent acquired indirect times; columns now represent proton frequency/ppm. | I choose direct processing settings. Code transforms every row consistently. |
| After schedule expansion or reconstruction | Rows lie on the complete physical indirect-time grid; columns remain proton frequency. | I choose reconstruction alternatives. Code places measured rows correctly and calculates the alternatives. |
| After F1 FFT | Rows = F1 frequency/ppm; columns = F2 proton frequency/ppm. | Code constructs magnitude maps. I check orientation, reference controls, artifacts and correlations. |

There are **three different uses of zeros**:

1. **Storage padding:** extra points/rows in the file. Code verifies their zeros
   and trims them according to the acquisition's valid bounds.
2. **Unacquired NUS positions:** missing indirect-time increments on the planned
   grid. The schedule-FFT control initially places zeros there; they are missing
   observations, rather than measurements of zero signal.
3. **FFT zero-filling:** a larger transform size gives more plotted frequency
   bins. It does not create additional acquisitions.

NUS means **non-uniform sampling**: only some planned indirect times were acquired.
The code uses their physical times and units. For example, at an indirect sweep
of 1000 Hz, times 0, 1, 3 and 6 ms correspond to grid indices 0, 1, 3 and 6:

```python
import numpy as np

times_ms = np.array([0., 1., 3., 6.])
indices = np.rint(times_ms * 1e-3 * 1000.0).astype(int)
# Toy acquired values at two proton-frequency bins, after the F2 transform.
acquired = np.exp(2j * np.pi * np.outer(indices, [1., 2.]) / 8)
expanded = np.zeros((8, 2), dtype=complex)
expanded[indices] = acquired
assert indices.tolist() == [0, 1, 3, 6]
assert np.all(expanded[[2, 4, 5, 7]] == 0)  # unacquired positions in this control
```

The real decoder also checks uniqueness, integer-grid agreement, bounds and the
measured zero increment. It does not apply a separate text-list index-base shift
to these physical times.

### 6.2 Shared 2D numerical workflow and responsibilities

```mermaid
flowchart TD
    A["Assistant: verify sample, experiment, encoding and reference evidence"] --> B["Code: decode FIDs or echoes and physical NUS schedule"]
    B --> C["Assistant: set skip, windows, FFT sizes, references and optional H crop"]
    C --> D["Code: window each direct FID and perform F2 FFT"]
    D --> E["Code: apply experiment-specific referencing and select H range"]
    E --> F["Code: place acquired rows on physical F1 time grid"]
    F --> G["Control: retain schedule-expanded data"]
    F --> H["Code: FISTA at two selected reconstruction strengths"]
    G --> I["Code: indirect window, F1 FFT, axis orientation and magnitude"]
    H --> I
    I --> J["HSQC only: retain both echoes and combine their magnitudes"]
    I --> K["COSY / HMBC: retain three maps"]
    J --> L["Assistant: compare maps, echoes, controls and possible artifacts"]
    K --> L
    L --> W["Assistant: compare window trials where supported and select settings"]
    W --> M["Assistant: choose specific correlation boxes and strip bands"]
    M --> N["Code: extract positions and profiles"]
    N --> O["Assistant: assess connectivity with the 1H evidence and report"]
    L -. "processing change justified" .-> C
```

| Stage / function | My role | Code's role and numerical output |
|---|---|---|
| **Decode** — `read_jdf`, `decode_schedule` | Confirm the acquisition and relevant sample history; investigate a rejected encoding. | Reorder tiled planes; form complex signals; check padding and finite values; map physical times to unique grid indices. HSQC/HMBC processors explicitly opt into their validated reader modes. |
| **Direct processing** — `process_cosy` or `heteronuclear._process` | Choose skip/FFT size and, for HSQC, broadening/taper settings. Review known proton features. | Remove selected startup points, apply the direct window, FFT every acquired FID and form the F2 proton axis. |
| **Window comparison across runs** | For HSQC, change one window parameter at a time; compare spot separation, weak correlations and echoes at consistent contour scales. | Re-run with the chosen `direct_lb_hz`, `indirect_decay` or `taper_fraction` while keeping reconstruction settings fixed. COSY/HMBC currently retain fixed sine windows. |
| **Reference and crop** | Provide appropriate reference evidence; check agreement with other known features; decide whether an explicit H crop is useful. | COSY estimates reference shifts from selected projections; HSQC/HMBC apply supplied shifts. All proton crops use the referenced axis. These are processing crops; plot limits alone only change the display. |
| **Schedule control** | Use the control to assess sampling-related features. | Place acquired rows into their physical grid positions, retaining zeros at missing positions. The final FFT of this route becomes `schedule_fft`. |
| **NUS reconstruction** — `fista_reconstruct` | Choose thresholds/iterations and compare their effects on weak and strong features. | For each F2 frequency column, balance agreement with acquired complex data against sparsity in F1 frequency. Return reconstructed indirect-time data and a measured-data residual. |
| **Indirect transform** | Check the validated axis convention and inspect established controls. | Apply the indirect window on the physical grid, FFT along F1 with the chosen size, orient the axis and calculate magnitudes. HSQC treats its two echoes separately. |
| **Save and inspect** | Review full maps, contour settings, overlap, strips and reconstruction sensitivity. | Return `Spectrum2D` and intermediates; the CLI saves them with reference, native-spacing, reconstruction and acquisition metadata. |
| **Extract correlations** | Choose H/C boxes or narrow strips, and determine whether maxima belong to the intended signal. | HSQC/HMBC helpers return per-map maxima, boundary flags and profiles. COSY currently uses reaction-specific H/H selections for the equivalent analysis. |

**Reconstruction is not a chemical decision.** The algorithm does not choose
which spot represents the product. It favors a sparse frequency representation
while limiting disagreement at acquired points. It can slightly alter even the
measured rows; the saved relative residual is calculated **before** the final
indirect window as `norm(reconstructed[indices] - acquired) / norm(acquired)`.
This summarizes the acquired matrix; I inspect weak regions separately as well.
The implementation uses a fixed iteration count, normally 180,
and records the residual without an automatic scientific acceptance cutoff.

The larger threshold is named `conservative`; the smaller is `sensitive`.
For each F2 column the numerical penalty scale is
`threshold * max(abs(initial_schedule_fft))`. Thresholds such as 0.004 and 0.001
control the reconstruction strength; they are not confidence levels. Here
`initial_schedule_fft` means the **internal unitary FFT of the zero-expanded
physical grid, before the indirect window and final FFT zero-filling**. The saved
`schedule_fft` magnitude map is a later display-stage result. I compare
the three maps at consistent display settings, alongside the signal shape and
sample context.

### 6.3 The experiment-specific steps

| Feature | COSY | HSQC | HMBC |
|---|---|---|---|
| Main function | [`process_cosy`](../../Scripts/nmrtoolkit/cosy.py) | [`process_hsqc`](../../Scripts/nmrtoolkit/heteronuclear.py) | [`process_hmbc`](../../Scripts/nmrtoolkit/heteronuclear.py) |
| Display axes | F2 ¹H; F1 ¹H | F2 ¹H; F1 ¹³C | F2 ¹H; F1 ¹³C |
| Decoded signal | One complex FID matrix | Two complex echo matrices | One complex FID matrix |
| Direct window | Sine over retained direct points | Exponential broadening plus end taper | Sine over retained direct points |
| Indirect window | Sine over physical F1 grid | Dimensionless exponential decay plus end taper | Sine over physical F1 grid |
| Reference inputs I supply | Target ppm, search widths and reference source | Explicit H shift, C shift and source | Explicit H shift, C shift and source |
| Reference work done by code | Find a local F2 projection maximum, then an F1 maximum at that selected F2 column; refine the positions and calculate separate shifts | Add the supplied shifts to the axes | Add the supplied shifts to the axes |
| Audited F1 convention | Carrier minus frequency | Echo 0 uses carrier plus frequency; echo 1 is reflected onto the same carbon axis | Carrier minus frequency |
| Saved magnitude maps | `schedule_fft`, `conservative`, `sensitive` | Those three combined maps, plus three for each echo: **nine total** | `schedule_fft`, `conservative`, `sensitive` |
| Main interpretation work I do | Evaluate reciprocal H/H features and distinguish off-diagonal correlations from ridges/overlap | Compare carbon attachments and both echoes against the proton pattern | Evaluate candidate long-range connections, proton overlap and carbon folding using known controls |

**COSY reference:** the peak search is a numerical maximum within the configured
window, with a local interpolation. It is not the complex multiplet fit used for
1D referencing. I select a usable target and verify that the selected signal is
the intended reference in both dimensions. The processor keeps the map
unsymmetrized, allowing me to inspect reciprocal support rather than creating it.

**Legacy magnitude HSQC echoes (recipes without `phase`):** the four decoded real planes form two complex echoes. Each echo
gets its own direct transform, reconstruction and F1 transform. The code reflects
echo 1 around the **actual carbon carrier**, rather than using a universal carrier
value. The current implementation requires an even indirect FFT size for this
reflection. For each processing variant, the combined map is
`sqrt(echo0_magnitude * echo1_magnitude)`. I inspect the separate echoes as well:
a feature present mainly in one echo needs further investigation even if a
combined-map maximum is present.

**HMBC reference and folding:** the same-tube proton reference can inform the
supplied H shift after marker checks; the selected carbon reference is recorded
explicitly. Code records carbon coverage and spectral width. I examine a possible
edge-folded response using those values and chemical controls. In the validated
remaining-crude example, C 224.8175 minus one 230.0844 ppm spectral width gives
C −5.2669, consistent with the separately reviewed SiMe feature. The processor
retains the measured coordinate and does not automatically move that signal.

The workflow/table above describes **magnitude maps** for COSY, HMBC and legacy
HSQC recipes. **Signed HSQC is now available:** a `phase` block selects
hypercomplex P/N conversion, metadata-based FIR-delay handling, direct and
indirect phase corrections, and grouped NUS reconstruction that preserves
opposite editing signs. It supports the audited NUS and uniform acquisitions,
keeps all four quadratures, and has no even-FFT-size restriction. See the
[signed HSQC guide](HSQC_PROCESSING.md) for phase conventions, calibration,
independent controls and full recipe settings. HSQC intensities support
comparison and artifact review; amounts still come from separately processed ¹H.

The main recipe settings make the handoff from my choices to the code explicit:

| Setting | Meaning in the current 2D code |
|---|---|
| `direct_skip`, `direct_nfft`, `indirect_nfft` | Required startup removal and FFT sizes. They must retain the acquired direct data and the physical indirect grid; only legacy magnitude HSQC requires an even `indirect_nfft`. Signed HSQC accepts `direct_skip: "digital_filter"` for metadata-derived delay compensation. |
| HSQC `phase`, `first_point` | A phase block selects signed processing; carrier-pivoted direct/indirect phases and calibration source are required. First-point weights default to 0.5 on each dimension. See the signed guide. |
| `thresholds`, `iterations` | Two distinct reconstruction strengths, default `[0.004, 0.001]`, and a fixed iteration count, default `180`. I review their suitability for the acquisition. |
| `crop_ppm` | Optional increasing proton bounds after referencing; without a crop, the full transformed proton axis is retained. |
| COSY `reference` | `target_ppm`, `source`, and optional `search_width_ppm` / `indirect_search_width_ppm`. Code estimates the two reference positions. |
| HSQC/HMBC `reference` | Explicit `proton_shift_ppm`, `carbon_shift_ppm`, and `source`; all three are required. Code applies the supplied shifts. |
| HSQC `direct_lb_hz`, `indirect_decay`, `taper_fraction` | Defaults 2 Hz, 0.2 and 0.2. The indirect decay is dimensionless in `exp(-pi*indirect_decay*k/grid_size)`. COSY/HMBC instead use their fixed sine windows. |

The defaults reproduce earlier processing choices, so I assess them against the
actual spectrum and acquisition rather than assume they are optimal for every file.
The 1D 0.3-Hz example does not set the 2D windows. In HSQC, setting `direct_lb_hz=0`
removes exponential broadening but retains the end taper if `taper_fraction` is
nonzero; it is therefore not a completely unwindowed control. Compare direct
broadening first, holding the indirect window, taper and reconstruction fixed;
then vary another parameter if the spectra justify it. COSY/HMBC window-family
comparisons would need an explicit processor extension.

### 6.4 From a 2D map to an interpretable observation

1. **I choose a specific question and band.** For example, which carbon response
   accompanies the isolated portion of a proton multiplet? A broad band containing
   two species can combine their correlations, so its width is a substantive choice.
2. **Code extracts the specified data.** `region_maxima` finds one extremum per
   selected map within the supplied H/C box. `strip_profile(..., along="carbon")`
   selects a proton band and returns a profile along the entire carbon axis;
   `along="proton"` does the reverse. It retains requested and sampled bounds.
3. **I assess the extracted observation.** I compare coordinates and shapes across
   maps, narrow/widen the selection when justified, and inspect relevant neighboring
   background or ridges. A box maximum at its edge may mean that the feature lies
   outside the chosen box. The code reports the edge flag; I decide the next check.
4. **I connect observations to chemistry.** I combine the 2D evidence with the ¹H
   pattern, known controls and alternative structures. The report identifies what
   is observed and the level of assignment confidence separately.

Profile `max` takes a maximum across the selected band. For a signed absorption
map the default is `absmax`, which retains the sign of the largest response by
magnitude. The `sum` reduction adds sampled bins.
Neither operation automatically subtracts local background. The generic shared
helpers report these quantities without noise-significance or concentration
estimates. They require the region to lie inside the measured axes and contain
sampled points. Additional background/line-width investigations currently remain
in the relevant reaction-specific analyses.

This example constructs a signed map with a negative crosspeak at 3.00 ppm
(¹H) and 40.0 ppm (¹³C), then extracts it from a box and a carbon strip.

```python
import numpy as np
from nmrtoolkit import Spectrum2D
from nmrtoolkit.correlations import region_maxima, strip_profile

proton = np.linspace(2.90, 3.10, 21)
carbon = np.linspace(35.0, 45.0, 21)
signal = -np.exp(-((proton[None, :] - 3.0) / 0.025)**2
                 -((carbon[:, None] - 40.0) / 1.5)**2)
hsqc = Spectrum2D(proton, carbon, {"sensitive": signal}, 500.0, 125.0, "1H", "13C",
                  metadata={"map_kinds": {"sensitive": "signed absorption"}})

peak = region_maxima(hsqc, [2.95, 3.05], [37.0, 43.0])["sensitive"]
print(peak["proton_ppm"], peak["carbon_ppm"], peak["intensity"])  # 3.0 40.0 -1.0
strip = strip_profile(hsqc, [2.95, 3.05], along="carbon")
assert strip["values"][strip["axis_ppm"].index(40.0)] == -1.0
```

For a measured spectrum, choose the proton band and carbon search window
from the data. Compare the extremum, its sign, and the surrounding crosspeak
shape on the grid FFT and each reconstruction.
The shared `correlate` command supports H/C spectra; it currently does not accept
COSY's H/H axes. For COSY I use its saved `Spectrum2D` maps and reaction-specific
correlation/profile code while keeping the same review principles.

### 6.5 Typical commands and review points

For your own acquisition, prepare a processing recipe with its source JDF,
`mode: "hsqc"` and [signed HSQC settings](HSQC_PROCESSING.md). Prepare a
correlation recipe with your chosen regions or strips. Substitute those two
recipe paths in the following commands.

```powershell
$recipe = 'my_hsqc_recipe.json'
$correlations = 'my_correlation_recipe.json'
$run = .\.venv\Scripts\python.exe -m nmrtoolkit process --recipe $recipe
.\.venv\Scripts\python.exe -m nmrtoolkit view "$run\spectrum.npz"
.\.venv\Scripts\python.exe -m nmrtoolkit correlate "$run\spectrum.npz" --recipe $correlations
.\.venv\Scripts\python.exe -m nmrtoolkit plot "$run\spectrum.npz" --map sensitive --out "$run\signed_map.png"
```

Before interpreting the result, I check reference controls on both axes, nominal
native F1 spacing versus the finer plotted grid, reconstruction residuals and
map-to-map stability. For HSQC I also compare echoes; for COSY I inspect reciprocal
features; for HMBC I inspect overlap and possible carbon folding. These reviews
determine which observations are useful for the chemical question.

## 7. Documentation checks

After recommendation 1, the full shared-toolkit and SignalsAPI suite passed
**206 tests and 15 subtests**, including 31 focused processing tests. The invalid
quality-limit tests cover NaN, infinities, zero, negatives and booleans; synthetic
spectra check two-anchor reporting and rejection of inconsistent third anchors.

Real before/after checks on the GBL reference and both CL-034 aliquots reproduced
the ppm axes, complex spectra and every intermediate array **exactly**. Existing
diagnostic fields were identical; the GBL integrals and measurement-fit components
were also unchanged. The CL-034 first aliquot retains its two-anchor recipe;
the second aliquot and GBL use three anchors.

The four apodization trials were executed through processing and measurement;
the comparison figure, representative backgrounds and fit residuals were inspected.
All seven Python blocks parse, and local file links resolve. The earlier runnable
¹H examples, NUS-grid example and saved HSQC extraction example were also executed
in the preceding documentation pass. Full-resolution 2D reconstruction was not
repeated for this 1D validation change. Existing analysis outputs were preserved.
