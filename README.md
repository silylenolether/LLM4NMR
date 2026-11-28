# LLM4NMR

Agent-orchestrated NMR analysis framework and Python toolkit for reaction mixtures, purification fractions, and commercial reagents. LLM4NMR combines experimental records, reproducible 1D and 2D spectrum processing, internal-standard qNMR, ML chemical-shift prediction, and confidence-graded reporting to identify and quantify products, starting materials, equilibrium species, byproducts, and recurring unknowns—guiding synthesis, workup, and purification decisions.

> [!IMPORTANT]
> **Agent Setup & Scope**
>
> This repository provides the modular processing, measurement, notebook-retrieval, and shift-prediction tools operated by an LLM coding agent rather than a standalone turn-key application:
> - **Agent orchestration:** End-to-end chemical interpretation, cross-experiment reference tracking, and parallel blind/red-team/QA subagent reviews rely on an LLM coding agent guided by project-specific local instructions (not bundled in the public repo).
> - **External lab connectors:** Live Revvity Signals Notebook retrieval (`SignalsAPI`) and read-only Gmail fetching of auto-forwarded spectrometer `.jdf` files require external API credentials and mail-connector setup; offline analysis runs directly on local `.jdf` files and exported notes.
> - **Core environment:** Run `.\Scripts\setup_nmr.ps1 -Python <python3.12> -Reports` on 64-bit Python 3.12 to create `.venv` with RDKit (required for 2D structure figures and `nmrtoolkit predict`).
> - **Predictor environments:** With `uv` on `PATH`, run `setup_csp5.py`, `setup_cascade.py`, and optionally `setup_magnet.py` under `Scripts/shift_engines/` to provision isolated local predictor runtimes. See [Scripts/nmrtoolkit/README.md](Scripts/nmrtoolkit/README.md), [Docs/nmrtoolkit/SHIFT_PREDICTION.md](Docs/nmrtoolkit/SHIFT_PREDICTION.md), and [Scripts/SignalsAPI/README.md](Scripts/SignalsAPI/README.md).

## Capability Showcase

Each example below traces the progression from raw spectrometer data or an unlabeled candidate structure to a quantitative or structural conclusion where routine manual inspection is prone to error.

### 1. 1D Processing & Multi-Component Mixture Assay

<img src="Docs/assets/cap1_1d_qnmr_progression.png" alt="From raw JEOL FID and digital-filter phase roll to multiplet-phased color-coded 1D qNMR spectrum" width="860">

<img src="Docs/assets/cap1_feedstock_structures.png" alt="Color-coded observed and ruled-out feedstock candidate structures with 1H and 13C shifts" width="860">

*Commercial 5-hydroxypentan-2-one feedstock in CDCl₃ (500 MHz, internal standard 1,3,5-trimethoxybenzene / TMB). Digital-filter delay correction and weighted least-squares (WLS) multiplet phasing convert the dispersive raw FFT into a pure-absorption continuous spectrum. Whereas a nominal 92% supplier certificate lumps monomer and oligomers together, species-resolved qNMR reveals **67 wt%** reactive open-chain alcohol M (**32 mg, 312 µmol**) alongside **21 wt%** unreactive cyclic ketal dimer K (**9.8 mg, 53 µmol**) prior to a multi-gram silylation, while multiplicity-edited HSQC (δC 26.9 vs published 14.9 ppm) rules out the cyclic hemiketal monomer for the 1.48 ppm singlet.*

### 2. Quantitative Overlap & Satellite Deconvolution

<img src="Docs/assets/cap2_valley_cut_and_voigt.png" alt="Default middle-peak valley cut vs Voigt deconvolution and fixed TMB 13C satellite subtraction" width="860">

*Crude TBS-protection mixture in CDCl₃. A default valley-to-valley integral cut on the central tert-butyl peak undercounts product by ~9% due to elevated inter-peak valleys and clipped Lorentzian wings between flanking silanol and disiloxane peaks, while the product CH₂OTBS triplet at 3.61 ppm sits directly over the downfield ¹³C satellite of TMB OMe. Voigt peak deconvolution (with shared magnetic-field linewidth) and subtraction of the TMB ¹³C satellite fixed from the parent TMB peak bring all four independent product backbone resonances into **±1.0%** agreement (**11.27 mg, 52.1 µmol**, **71.8 wt%**).*

### 3. 2D NUS Reconstruction & Ring-Closure Elucidation

<img src="Docs/assets/cap3_2d_nus_elucidation.png" alt="50% NUS grid FFT vs L1 FISTA HMBC proving 5-membered over 7-membered cyclic enol-ether closure" width="860">

*Claisen-like lactone coupling side product (50% non-uniformly sampled HMBC, 500/126 MHz). Strong γ-butyrolactone (GBL) indirect-dimension sampling ridges obscure weak long-range crosspeaks in the raw zero-filled NUS transform. Compressed-sensing (L1 FISTA) reconstruction resolves three-bond HMBC correlations from ring OCH₂ (4.20 → C 176.6) and side-chain CH₂ (2.42 / 1.78 → C 200.0), establishing the 5-membered cyclic enol-ether ketone and ruling out the 7-membered isomer while flagging one-bond ¹³C satellite breakthrough.*

### 4. ML Chemical-Shift Prediction & Mixture Accounting

<img src="Docs/assets/cap4_forward_prediction.png" alt="Blank structure hypothesis through CSP5 conformer and symmetry prediction to verified measured NMR match" width="860">

*Starting from an unlabeled 2D candidate structure, `nmrtoolkit predict` generates 3D conformers, runs isolated local `csp5` (¹H/¹³C) and `cascade` (¹³C) models, and maps symmetry-averaged shifts onto a 2D structure depiction (**0.01 ppm** ¹H MAE and **0.2 ppm** ¹³C MAE on protected ketone P).*

Analyses conclude in a structured reaction summary leading with mass-first qNMR accounting, bulk scaling, diagnostic evidence, and explicit four-tier assignment confidence (**Confirmed**, **Supported**, **Tentative**, **Unidentified**):

| Species / marker | Aliquot (15.7 mg) | Bulk crude (15.87 g) | Diagnostic evidence | Confidence |
|---|---:|---:|---|---|
| **Protected ketone P** (MW 216.39) | **11.27 mg (52.06 µmol)**, **71.8 wt%** | **11.39 g (52.6 mmol)** | 3.61 t (6.1), 2.50 t (7.2), 2.14 s, 1.78 quint (6.5), 0.88 s, 0.03 s; 4 backbone sites agree within ±1.0%; CSP5 & CASCADE match; **98%** yield from assayed open-chain M | **Supported** |
| **Free hydroxyketone M** (MW 102.13) | <0.5% of P | <0.05 g | Diagnostic 2.59 t and 3.65 t absent; trace 2.16 shoulder separated by Voigt fit | **Not detected** |
| **(TBS)₂O** (MW 246.54) | **1.21 mg (4.90 µmol)**, 7.7 wt% | **1.22 g (4.95 mmol)** | 0.86 s (18H) & 0.01 s (12H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **TBSOH** (MW 132.28) | **0.61 mg (4.57 µmol)**, 3.9 wt% | **0.61 g (4.62 mmol)** | 0.91 s (9H) & 0.09 s (6H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **Trace acetal byproduct** (MW 186.25) | **0.083 mg (0.45 µmol)**, 0.53 wt% | **0.084 g (0.45 mmol)** | 5.08 dd (4.9, 2.0) & 5.00 d (4.6) (2:1 diastereomers) + 4.16 m + 3.37 m; CSP5/CASCADE match | **Supported motif; tentative structure** |
| **Cyclic ketal dimer K** (MW 186.25) | **0.001 mg (0.01 µmol)**, 0.01 wt% | **0.001 g (0.01 mmol)** | Dropped >250× vs feedstock; partitioned into aqueous DMF washes | **Tentative trace** |
| **Aromatic/alkene trace** (7.63–7.66 / 6.98–7.05) | 0.55 / 1.15 µmol (1H-equiv) | ~0.04 mmol (1H-equiv) | 15.4 Hz splitting; CHCl₃ ¹³C satellite subtracted; TBS-imidazole ruled out by CSP5 (no 0.46 ppm SiMe₂) | **Unidentified** |

### 5. Relaxation & Diffusion NMR (T₁ & DOSY)

Beyond standard 1D and 2D recipes, an agent can compose custom relaxation and diffusion analyses directly on raw JEOL multi-row arrays (`nmrtoolkit.reading`, `nmrtoolkit.relaxation`).

<img src="Docs/assets/cap5_t1_and_dosy.png" alt="Same-tube T1 saturation recovery with 45-degree qNMR delay audit and DOSY molecular-weight sizing" width="860">

*Top — Same-tube T₁ saturation recovery & qNMR delay audit (TMB + CH₂Br₂ in CDCl₃, 500 MHz):* Fitting the multi-delay saturation-recovery series (τ = 0.1–50 s) on a preserved intensity scale yields site-specific T₁ values (**1.98 s** TMB OMe, **4.21 s** TMB ArH, **6.30 s** CH₂Br₂; residuals <0.8%) and models finite-scan 45°-pulse magnetization to quantify short-delay ratio bias (−2.7% at d₁ = 8 s vs <0.2% at d₁ = 30 s; d₁ ≥ 18 s for ≤1% loss).

*Bottom — Pulsed-field-gradient DOSY molecular sizing (CDCl₃, 25 °C):* Extracting Stejskal–Tanner b-values from convection-compensated stimulated-echo arrays (30–270 mT/m) and checking eddy-current drift yields clean monoexponential decays for internal calibrants (EtOAc 88 Da, TMB 168 Da, stabilizer 341 Da; power-law α = 0.63, R² = 0.986, plus a ~2.5 kDa PDMS control), separating monomer-scale (~230 Da), oligomeric (~400 Da), and polymeric species in an unpurified fraction.

For interactive visual inspection, `nmrtoolkit` also includes a desktop PySide6 viewer (`nmr view`) supporting 1D overlays, 2D contour slicing across uniform and NUS-reconstructed maps, and saved JSON display sessions.

## Workflow Overview

```mermaid
flowchart TD
    A1["Signals Notebook API
(ELN notes, stoichiometry & PDFs)"] --> B["Sample Provenance & Context
(Reaction stage, workup history, TMB mass in g)"]
    A2["Auto-Forwarded Spectrometer Email (Gmail)
or Local .jdf Acquisitions"] --> C["1D & 2D NMR Processing (nmrtoolkit)
Filter correction · multiplet phasing · edited HSQC · NUS FISTA"]
    B --> C
    C --> D["Quantitative Fitting & 2D Correlations
Baseline-flanked integrals · Voigt & satellite fits · TMB qNMR · 2D crosspeaks"]
    E["Candidate Structures (SMILES / SDF)
Products, starting-material impurities, side reactions"] --> F["Isolated ML Shift Predictors
CSP5 (1H/13C) · CASCADE-2.0 (13C) · MagNET (optional)"]
    F --> G["Conformer & Symmetry Averaging
Boltzmann weighting · equivalent-site grouping · shift-labeled 2D structures"]
    D --> H["Confidence-Graded Reaction Report & Reference Registry
Confirmed · Supported · Tentative · Unidentified + recurring unknown tracking"]
    G --> H
    H --> I["Parallel Subagent Verification
Blind de novo assigner · Red-team challenger · Figure/report QA"]
```

| Stage | Core workflow | Key scientific & processing safeguards | Detailed guides |
|---|---|---|---|
| **1. Data & Context Ingestion** | Retrieve ELN stoichiometry, procedures, and PDFs into offline snapshots via `SignalsAPI`; collect `.jdf` FIDs from read-only Gmail spectrometer forwards or local storage. | • Request only the needed snapshot scope (metadata, notes, or full attachments) and verify download completeness before reading.<br/>• Tie every tube to sample stage, solvent, storage history, and exact TMB internal-standard mass in grams; prioritize documented corrections.<br/>• Preserve raw `.jdf` files unmodified with SHA-256 provenance. | [SignalsAPI](Scripts/SignalsAPI/README.md) |
| **2. 1D Processing & qNMR** | Inspect JEOL headers, compare line broadenings, transform and phase 1D ¹H FIDs, extract baseline-corrected integrals and peak fits, and calibrate qNMR. | • Correct JEOL digital-filter group delay and linear phase roll; replay locked phase/shift calibration across 0–0.5 Hz line-broadening comparisons.<br/>• Refine linear phase across ≥3 well-resolved multiplets rather than relying solely on autophasing.<br/>• Deconvolve crowded regions using shared magnetic-field linewidths, isotopic ¹³C/²⁹Si satellite models, fixed parent-peak satellite subtraction, and T₁ relaxation checks. | [1D Proton](Docs/nmrtoolkit/PROTON_PROCESSING.md) · [NMR Toolkit](Scripts/nmrtoolkit/README.md) |
| **3. 2D Processing & Correlations** | Process uniform and NUS JEOL 2D acquisitions into multiplicity-edited HSQC (CH/CH₃ vs CH₂) and magnitude COSY/HMBC maps; extract crosspeaks and 1D traces. | • Calibrate 2D phases and CH/CH₃ vs CH₂ editing sign against known peaks with held-out validation signals—never positive-only autophasing.<br/>• Verify weak NUS crosspeaks across both raw zero-filled FFTs and L1 FISTA reconstructions without imposing artificial symmetry.<br/>• Check native indirect resolution, integration-box edges, and periodic ¹³C spectral folding. | [Edited HSQC](Docs/nmrtoolkit/HSQC_PROCESSING.md) · [2D COSY / HMBC](Docs/nmrtoolkit/2D_PROCESSING.md) |
| **4. Shift Prediction & Reporting** | Standardize candidate structures, run isolated local ML predictors (`csp5`, `cascade`, optional `magnet`), and combine spectral and notebook evidence into reaction reports. | • Specify stereocenters, double-bond geometry, and protonation/tautomer states explicitly; scale 3D conformer sampling to molecular flexibility.<br/>• Average symmetry-equivalent and fast-exchanging groups while keeping diastereotopic protons and hindered rotamers separate.<br/>• Grade assignments (**Confirmed**, **Supported**, **Tentative**, **Unidentified**), track recurring unknowns across experiments, and challenge conclusions with independent blind and red-team subagents. | [Shift Prediction](Docs/nmrtoolkit/SHIFT_PREDICTION.md) |

## Project Structure

| Location | Purpose |
|---|---|
| `Scripts/nmrtoolkit/` | Core 1D/2D processing, multiplet & Voigt fitting, qNMR, 2D FISTA, shift-prediction adapters, plotting, Qt viewer, and `nmr` CLI. |
| `Scripts/shift_engines/` | One-time `uv` installers for isolated local CSP5, CASCADE-2.0, and MagNET environments. |
| `Scripts/SignalsAPI/` | Revvity Signals Notebook client, offline snapshot builder, and snapshot loader. |
| `Scripts/nmrtoolkit_tests/`, `Scripts/SignalsAPI/tests/` | Portable offline test suites using synthetic and in-memory NMR and notebook fixtures. |
| `Docs/nmrtoolkit/`, `Docs/assets/` | Processing and shift-prediction workflow guides, plus showcase figures. |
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
- **ACME Entropy-Minimization Autophasing** — Chen, Weng, Goh & Garland, *J. Magn. Reson.* 2002, 158, 164–168 ([DOI: 10.1016/S1090-7807(02)00069-1](https://doi.org/10.1016/S1090-7807(02)00069-1)): initial 1D phase estimation prior to multiplet-anchored weighted least-squares refinement.
- **FISTA Complex L1 NUS Reconstruction** — Beck & Teboulle, *SIAM J. Imaging Sci.* 2009, 2, 183–202 ([DOI: 10.1137/080716542](https://doi.org/10.1137/080716542)): fast iterative shrinkage-thresholding solver used for 2D non-uniform sampling reconstruction in COSY, HSQC, and HMBC.
- **RDKit & ETKDGv3** — Landrum et al., [RDKit](https://www.rdkit.org/); Wang, Witek, Landrum & Riniker, *J. Chem. Inf. Model.* 2020, 60, 2044–2058 ([DOI: 10.1021/acs.jcim.0c00025](https://doi.org/10.1021/acs.jcim.0c00025)): canonical isomeric SMILES standardization, ETKDGv3 3D conformer generation, MMFF94/UFF force-field relaxation, and 2D shift-labeled depictions.
- **Scientific & Viewer Stack** — [SciPy](https://scipy.org/) (nonlinear least-squares Voigt, multiplet-anchor, and saturation-recovery T₁ fitting), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), and [PySide6](https://doc.qt.io/qtforpython-6/) (interactive 1D/2D desktop viewer).
- **Instrument & ELN Interfaces** — JEOL Delta `.jdf` acquisition format (digital-filter metadata, edited HSQC encoding, NUS schedules, and relaxation/diffusion arrays) and the Revvity Signals Notebook REST API ([Scripts/SignalsAPI](Scripts/SignalsAPI/README.md)).
