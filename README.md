# LLM4NMR

Agent-orchestrated NMR analysis framework and Python toolkit for reaction mixtures, purification fractions, and commercial reagents. LLM4NMR links experimental records, auditable 1D and 2D spectrum processing, internal-standard qNMR, forward ML chemical-shift prediction, and confidence-graded reporting to identify and quantify products, starting materials, equilibrium species, byproducts, and recurring unknowns—guiding synthesis, workup, and isolation decisions.

> [!IMPORTANT]
> **Agent Setup & Scope**
>
> This repository provides the modular processing, measurement, notebook-retrieval, and shift-prediction engines operated by an LLM coding agent rather than a standalone turn-key application:
> - **Orchestration & local conventions:** End-to-end chemical interpretation, cross-experiment reference tracking, and parallel blind/red-team/QA subagent reviews rely on an LLM coding agent guided by local workspace instructions.
> - **External lab connectors:** Live Revvity Signals Notebook snapshots (`SignalsAPI`) and read-only Gmail retrieval of auto-forwarded spectrometer `.jdf` acquisitions require tenant API credentials and mail-connector setup; offline workflows run directly on local `.jdf` files and exported notes.
> - **Agent bootstrap pointers:** Provision the 64-bit Python 3.12 + RDKit environment via `.\Scripts\setup_nmr.ps1 -Python <python3.12> -Reports` (RDKit is required for structure figures and `nmrtoolkit predict` preflight), install isolated shift-predictor runtimes under `Scripts/shift_engines/local/` via `Scripts/shift_engines/setup_{csp5,cascade,magnet}.py` (requires `uv` on `PATH`), and consult [Scripts/nmrtoolkit/README.md](Scripts/nmrtoolkit/README.md), [Docs/nmrtoolkit/SHIFT_PREDICTION.md](Docs/nmrtoolkit/SHIFT_PREDICTION.md), and [Scripts/SignalsAPI/README.md](Scripts/SignalsAPI/README.md).

## Capability Showcase

Each example below illustrates the end-to-end transformation from raw spectrometer data or an unlabeled structural hypothesis into a quantitative or structural conclusion where routine manual inspection is prone to error.

### 1. 1D Processing & Multi-Component Mixture Assay

<img src="Docs/assets/cap1_1d_qnmr_progression.png" alt="From raw JEOL FID and FIR-skewed FFT to WLS-phased color-coded 1D qNMR spectrum" width="860">

<img src="Docs/assets/cap1_feedstock_structures.png" alt="Color-coded observed and ruled-out feedstock candidate structures with 1H and 13C shifts" width="860">

*Commercial 5-hydroxypentan-2-one feedstock in CDCl₃ (500 MHz, internal standard 1,3,5-trimethoxybenzene / TMB). Exact JEOL FIR group-delay compensation and five-anchor WLS phase refinement convert the dispersive raw FFT into a pure-absorption continuous spectrum. Whereas a nominal 92% supplier certificate treats monomer and oligomers together, species-resolved qNMR reveals only `67 wt%` reactive open-chain alcohol M (**32 mg, 312 µmol**) alongside `21 wt%` unreactive cyclic ketal dimer K (**9.8 mg, 53 µmol**) before running a multi-gram protection, while signed HSQC (`δC 26.9` vs published `14.9 ppm`) rules out the cyclic hemiketal monomer for the 1.48 ppm singlet.*

### 2. Quantitative Overlap & Hidden Satellite Deconvolution

<img src="Docs/assets/cap2_overlap_deconvolution.png" alt="Voigt overlap deconvolution and frozen TMB 13C satellite subtraction giving 1% cross-site qNMR agreement" width="860">

*Crude TBS-protection mixture in CDCl₃. A default valley-to-valley integral cut on the central tert-butyl peak undercounts product by ~9% due to elevated valley baselines and clipped Lorentzian wings between flanking silanol/disiloxane peaks, while the product CH₂OTBS triplet (`3.61 ppm`) sits directly over the downfield ¹³C satellite of TMB OMe. Shared-shim Voigt deconvolution and a zero-free-parameter frozen satellite template bring all four independent product backbone resonances into `±1.0%` agreement (**11.27 mg, 52.1 µmol**, `71.8 wt%`).*

### 3. 2D NUS Reconstruction & Ring-Closure Elucidation

<img src="Docs/assets/cap3_2d_nus_elucidation.png" alt="50% NUS schedule FFT vs complex L1 FISTA HMBC proving 5-membered over 7-membered cyclic enol-ether closure" width="860">

*Claisen-like lactone coupling side product (50% NUS HMBC, 500/126 MHz). Strong γ-butyrolactone (GBL) indirect-dimension sampling ridges obscure weak long-range carbonyl joins in the raw zero-filled NUS transform. Dual-threshold complex L1 FISTA reconstruction cleanly resolves three-bond correlations from ring OCH₂ (`4.20 → C 176.6`) and external-arm CH₂ (`2.42 / 1.78 → C 200.0`), establishing the 5-membered cyclic enol-ether ketone and ruling out the 7-membered closure isomer while auditing and rejecting one-bond ¹³C breakthrough.*

### 4. Forward ML Shift Prediction & Executive Species Accounting

<img src="Docs/assets/cap4_forward_prediction.png" alt="Blank structure hypothesis through CSP5 conformer/symmetry prediction to verified measured NMR match" width="860">

*Starting from an unlabeled 2D candidate hypothesis, `nmrtoolkit predict` embeds 3D conformers, runs isolated local `csp5` (`¹H`/`¹³C`) and `cascade` (`¹³C`) models, and maps symmetry-averaged shifts onto a canonical CoordGen structure (`0.01 ppm` ¹H MAE on protected ketone P; `0.03 ppm` across 29 benchmarked project sites).*

Every experiment concludes in one structured report ([Analysis/report_template.md](Analysis/report_template.md)) leading with mass-first qNMR accounting, bulk scaling, diagnostic evidence, and explicit four-tier assignment confidence (**Confirmed**, **Supported**, **Tentative**, **Unidentified**):

| Species / marker | Aliquot (15.7 mg) | Bulk crude (15.87 g) | Diagnostic evidence | Confidence |
|---|---:|---:|---|---|
| **Protected ketone P** (MW 216.39) | **11.27 mg (52.06 µmol)**, `71.8 wt%` | **11.39 g (52.6 mmol)** | 3.61 t (6.1), 2.50 t (7.2), 2.14 s, 1.78 quint (6.5), 0.88 s, 0.03 s; 4 backbone sites agree within ±1.0%; CSP5 & CASCADE match (`98%` of assayed open-chain M) | **Supported** |
| **Free hydroxyketone M** (MW 102.13) | <0.5% of P | <0.05 g | Diagnostic 2.59 t and 3.65 t absent; trace 2.16 shoulder separated by Voigt fit | **Not detected** |
| **(TBS)₂O** (MW 246.54) | **1.21 mg (4.90 µmol)**, 7.7 wt% | **1.22 g (4.95 mmol)** | 0.86 s (18H) & 0.01 s (12H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **TBSOH** (MW 132.28) | **0.61 mg (4.57 µmol)**, 3.9 wt% | **0.61 g (4.62 mmol)** | 0.91 s (9H) & 0.09 s (6H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **Trace acetal byproduct** (MW 186.25) | **0.083 mg (0.45 µmol)**, 0.53 wt% | **0.084 g (0.45 mmol)** | 5.08 dd (4.9, 2.0) & 5.00 d (4.6) (2:1 diastereomers) + 4.16 m + 3.37 m; CSP5/CASCADE match | **Supported motif; tentative structure** |
| **Cyclic ketal dimer K** (MW 186.25) | **0.001 mg (0.01 µmol)**, 0.01 wt% | **0.001 g (0.01 mmol)** | Dropped >250× vs feedstock; partitioned into aqueous DMF washes | **Tentative trace** |
| **Aromatic/alkene trace** (7.63–7.66 / 6.98–7.05) | 0.55 / 1.15 µmol H-eq | ~0.04 mmol H-eq | 15.4 Hz splitting; CHCl₃ ¹³C satellite subtracted; TBS-imidazole ruled out by CSP5 (no 0.46 ppm SiMe₂) | **Unidentified** |

### 5. Specialized Acquisitions: T₁ Relaxation & DOSY Diffusion Sizing

Beyond routine 1D/2D recipes, an agent can compose custom quantitative physics analyses directly on raw JEOL arrays (`nmrtoolkit.reading`, `nmrtoolkit.relaxation`).

<img src="Docs/assets/cap5_t1_and_dosy.png" alt="Same-tube T1 saturation recovery with 45-degree qNMR delay audit and BPP-DSTE DOSY molecular-weight sizing" width="860">

*Top — Same-tube T₁ saturation recovery & qNMR delay audit (commercial TMB + CH₂Br₂ in CDCl₃, 500 MHz):* Decoding the raw `sat_recovery.jxp` array (τ = 0.1–50 s) on a preserved intensity scale yields site-specific T₁ values (`1.98 s` TMB OMe, `4.21 s` TMB ArH, `6.30 s` CH₂Br₂; residuals <0.8%) and propagates finite-scan 45°-pulse magnetization to quantify short-delay ratio bias (`−2.7%` at d₁ = 8 s → `<0.2%` at d₁ = 30 s; d₁ ≥ 18 s for ≤1% loss).

*Bottom — Pulsed-field-gradient DOSY sizing (`bpp_dste_led_diffusion.jxp`, CDCl₃, 25 °C):* Extracting exact Stejskal–Tanner b-values from the embedded pulse program (g = 30–270 mT/m) and auditing convection and eddy-current drift yields clean monoexponential decays for internal calibrants (EtOAc 88 Da, TMB 168 Da, stabilizer 341 Da; power-law `α = 0.63`, `R² = 0.986`, plus a `~2.5 kDa` PDMS polymer control), clearly separating monomer-scale (~230 Da), dimeric/low-oligomeric (~400 Da), and polymeric species in an unpurified fraction.

For interactive visual inspection, `nmrtoolkit` also includes a desktop `PySide6` viewer (`nmr view`) supporting 1D overlays, 2D contour slicing across uniform and NUS-reconstructed maps, and non-destructive JSON display sessions.

## Workflow Overview

```mermaid
flowchart TD
    A1["Signals Notebook API
(INSPECT / NOTES / FULL snapshots)"] --> B["Sample Provenance & Context
(Stoichiometry, workup history, TMB mass in g)"]
    A2["Auto-Forwarded Spectrometer Email (Gmail)
or Local .jdf Acquisitions"] --> C["Audited 1D & 2D NMR Processing (nmrtoolkit)
FIR compensation · WLS phase anchors · signed HSQC · NUS FISTA"]
    B --> C
    C --> D["Quantitative Deconvolution & Correlation
Flank-baseline integrals · Voigt + satellite fits · TMB qNMR · H–C strips"]
    E["Candidate Structures (SMILES / SDF)
Products, starting-material impurities, side reactions"] --> F["Isolated ML Shift Predictors
CSP5 (1H/13C) · CASCADE-2.0 (13C) · MagNET (optional)"]
    F --> G["Conformer & Symmetry Alignment
Boltzmann weighting · equivalence averaging · shared-index RDKit plots"]
    D --> H["Confidence-Graded Reaction Report & Reference Registry
Confirmed · Supported · Tentative · Unidentified + stable unknown labels"]
    G --> H
    H --> I["Parallel Subagent Verification
Blind de novo assigner · Red-team challenger · Figure/report QA"]
```

| Stage | Core workflow | Key scientific & processing considerations | Detailed guides |
|---|---|---|---|
| **1. Data & Context Ingestion** | Retrieve ELN stoichiometry, procedures, and PDFs into offline snapshots via `SignalsAPI`; collect `.jdf` FIDs from read-only Gmail spectrometer forwards or local storage. | • Select minimal snapshot mode (`INSPECT`, `NOTES`, `FULL`) and verify manifest completeness and attachment state before reading.<br/>• Tie every tube to sample stage, solvent, storage timing, and exact TMB standard dose in grams; prefer documented corrections over superseded notes.<br/>• Preserve raw `.jdf` files unmodified with SHA-256 provenance. | [SignalsAPI](Scripts/SignalsAPI/README.md) |
| **2. 1D Processing & qNMR** | Inspect JEOL headers, compare candidate line broadenings, transform and phase 1D ¹H FIDs, extract flank-corrected integrals and Voigt/Lorentzian fits, and calibrate qNMR. | • Apply exact JEOL FIR `digital_filter` group-delay skip and carrier-pivoted fractional-dwell phase ramp; replay locked calibration across 0–0.5 Hz apodization trials.<br/>• Refine linear phase via WLS across ≥3 complex multiplet anchors (16 spin-1/2 and spin-1 `d3`/`q5` patterns) with a systematic phase-uncertainty floor.<br/>• Separate overlaps using shared-shim Voigt widths, ¹³C/²⁹Si satellite branches, frozen out-of-window templates, SVD conditioning checks, and T₁ relaxation audits (`sat_recovery.jxp`). | [1D Proton](Docs/nmrtoolkit/PROTON_PROCESSING.md) · [NMR Toolkit](Scripts/nmrtoolkit/README.md) |
| **3. 2D Processing & Correlations** | Decode uniform and NUS JEOL 2D acquisitions into phase-sensitive edited HSQC (`CH/CH₃` vs `CH₂`) and magnitude COSY/HMBC maps; extract 2D maxima and strips. | • Calibrate F2/F1 phases and global sign on known crosspeaks with independent holdout `CH/CH₃` and `CH₂` checks—never positive-only autophasing.<br/>• Compare zero-expanded `schedule_fft` against dual-threshold complex L1 FISTA maps (`conservative`, `sensitive`) with no imposed symmetry.<br/>• Account for native indirect resolution, box-boundary clipping, and periodic ¹³C spectral folding. | [Signed HSQC](Docs/nmrtoolkit/HSQC_PROCESSING.md) · [2D COSY / HMBC](Docs/nmrtoolkit/2D_PROCESSING.md) |
| **4. Shift Prediction & Reporting** | Standardize candidate isomers into `structure.sdf`, run isolated local ML predictors (`csp5`, `cascade`, optional `magnet`), and synthesize evidence into reaction reports. | • Specify full stereochemistry and protonation/tautomer states; scale conformer count to molecular flexibility and submit engines in separate non-blocking calls.<br/>• Manually average homotopic, enantiotopic, and fast-exchanging sites while keeping diastereotopic protons and slow rotamers distinct.<br/>• Grade assignments (`Confirmed`, `Supported`, `Tentative`, `Unidentified`), track recurring unknowns across experiments, and audit complex mixtures with blind/red-team/QA subagents. | [Shift Prediction](Docs/nmrtoolkit/SHIFT_PREDICTION.md) · [Report Template](Analysis/report_template.md) |

## Project Structure

| Location | Purpose |
|---|---|
| `Scripts/nmrtoolkit/` | Core 1D/2D processing, multiplet & Voigt fitting, qNMR, 2D FISTA, shift-prediction adapters, plotting, Qt viewer, and `nmr` CLI. |
| `Scripts/shift_engines/` | One-time `uv` installers for isolated local `CSP5`, `CASCADE-2.0`, and `MagNET` environments. |
| `Scripts/SignalsAPI/` | Revvity Signals Notebook client, `INSPECT` / `NOTES` / `FULL` snapshot builder, and offline snapshot loader. |
| `Scripts/nmrtoolkit_tests/`, `Scripts/SignalsAPI/tests/` | Portable offline test suites using synthetic and in-memory NMR and notebook fixtures. |
| `Docs/nmrtoolkit/`, `Docs/assets/` | Processing and shift-prediction workflow guides, plus showcase figures. |
| [Analysis/report_template.md](Analysis/report_template.md) | Shared starting template for structured experiment NMR reports. |
| `Scripts/setup_nmr.ps1`, `pyproject.toml`, `requirements-lock.txt` | Environment bootstrap script, package metadata, and pinned core dependencies. |

## References

### Chemical Shift Prediction & 3D Potential Engines

| Engine / Model | Role in LLM4NMR | Reference & Source |
|---|---|---|
| **CSP5** | Primary solvent-aware ¹H/¹³C shift predictor | Rowlands et al., *Digital Discovery* ([DOI: 10.1039/D6DD00524A](https://doi.org/10.1039/D6DD00524A)) · [PyPI `csp5` 0.3.2](https://pypi.org/project/csp5/0.3.2/) |
| **CASCADE-2.0** | Independent ¹³C shift predictor | Bhadauria et al., *ChemRxiv* ([DOI: 10.26434/chemrxiv-2025-r8m9m](https://doi.org/10.26434/chemrxiv-2025-r8m9m)) · [GitHub `asbhd/CASCADE-2.0`](https://github.com/asbhd/CASCADE-2.0) |
| **MagNET** | Optional 3D ¹H/¹³C shift predictor | Adams et al., *ChemRxiv* ([DOI: 10.26434/chemrxiv.15005989/v1](https://doi.org/10.26434/chemrxiv.15005989/v1)) · [GitHub `ekwan/MagNET`](https://github.com/ekwan/MagNET) |
| **AIMNet2** | Conformer geometry relaxation for MagNET | Anstine, Zubatyuk & Isayev, *Chem. Sci.* 2025, 16, 10228–10244 ([DOI: 10.1039/D4SC08572H](https://doi.org/10.1039/D4SC08572H)) · [GitHub `isayevlab/AIMNet2`](https://github.com/isayevlab/AIMNet2) |

### NMR Processing, Reconstruction & Cheminformatics Foundations

- **nmrglue** — Helmus & Jaroniec, *J. Biomol. NMR* 2013, 55, 355–367 ([DOI: 10.1007/s10858-013-9718-x](https://doi.org/10.1007/s10858-013-9718-x) · [GitHub `jjhelmus/nmrglue`](https://github.com/jjhelmus/nmrglue)): JEOL `.jdf` binary parsing and low-level NMR primitives.
- **ACME Entropy-Minimization Autophasing** — Chen, Weng, Goh & Garland, *J. Magn. Reson.* 2002, 158, 164–168 ([DOI: 10.1016/S1090-7807(02)00069-1](https://doi.org/10.1016/S1090-7807(02)00069-1)): initial 1D phase estimation prior to complex multiplet-anchor WLS refinement.
- **FISTA Complex L1 NUS Reconstruction** — Beck & Teboulle, *SIAM J. Imaging Sci.* 2009, 2, 183–202 ([DOI: 10.1137/080716542](https://doi.org/10.1137/080716542)): fast iterative shrinkage-thresholding solver used for dual-threshold 2D non-uniform sampling reconstruction in COSY, HSQC, and HMBC.
- **RDKit & ETKDGv3** — Landrum et al., [RDKit](https://www.rdkit.org/); Wang, Witek, Landrum & Riniker, *J. Chem. Inf. Model.* 2020, 60, 2044–2058 ([DOI: 10.1021/acs.jcim.0c00025](https://doi.org/10.1021/acs.jcim.0c00025)): canonical isomeric SMILES standardization, ETKDGv3 3D conformer generation, MMFF94/UFF force-field relaxation, and CoordGen 2D shift-labeled depictions.
- **Scientific & Viewer Stack** — [SciPy](https://scipy.org/) (nonlinear least-squares Voigt, multiplet-anchor, and saturation-recovery T₁ fitting), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), and [PySide6](https://doc.qt.io/qtforpython-6/) (interactive 1D/2D desktop viewer).
- **Instrument & ELN Interfaces** — JEOL Delta `.jdf` acquisition format (audited FIR filter tables, P/N edited HSQC encoding, NUS schedules, and `sat_recovery.jxp` relaxation arrays) and the Revvity Signals Notebook REST API ([Scripts/SignalsAPI](Scripts/SignalsAPI/README.md)).
