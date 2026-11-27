# LLM4NMR

Agent-orchestrated NMR analysis framework and Python toolkit for reaction mixtures, purification fractions, and commercial reagents. LLM4NMR links experimental records, auditable 1D and 2D spectrum processing, internal-standard qNMR, forward ML chemical-shift prediction, and confidence-graded reporting to identify and quantify products, starting materials, equilibrium species, byproducts, and recurring unknowns—guiding synthesis, workup, and isolation decisions.

> [!IMPORTANT]
> **Agent Setup & Scope**
>
> This repository provides the modular processing, measurement, notebook-retrieval, and shift-prediction engines operated by an LLM coding agent rather than a standalone turn-key application:
> - **Orchestration & local conventions:** End-to-end chemical interpretation, persistent cross-experiment reference tracking (`Docs/NMR_REFERENCE.md`), and parallel blind/red-team/QA subagent reviews rely on an LLM coding agent guided by local lab instructions (`AGENTS.md`, gitignored).
> - **External lab connectors:** Live Revvity Signals Notebook snapshots (`SignalsAPI`) and read-only Gmail retrieval of auto-forwarded spectrometer `.jdf` acquisitions require tenant API credentials and mail-connector setup; offline workflows run directly on local `.jdf` files and exported notes.
> - **Agent bootstrap pointers:** Provision the 64-bit Python 3.12 + RDKit environment via `.\Scripts\setup_nmr.ps1 -Python <python3.12> -Reports` (RDKit is required for structure figures and `nmrtoolkit predict` preflight), install isolated shift-predictor runtimes under `Scripts/shift_engines/local/` via `Scripts/shift_engines/setup_{csp5,cascade,magnet}.py` (requires `uv` on `PATH`), and consult [Scripts/nmrtoolkit/README.md](Scripts/nmrtoolkit/README.md), [Docs/nmrtoolkit/SHIFT_PREDICTION.md](Docs/nmrtoolkit/SHIFT_PREDICTION.md), and [Scripts/SignalsAPI/README.md](Scripts/SignalsAPI/README.md).

## Capability Showcase

The two-step progression below—assaying a commercial 5-hydroxypentan-2-one feedstock lot prior to silylation and analyzing the resulting 15.9 g crude TBS protection—illustrates how spectrum processing, 2D editing, overlap deconvolution, and shift prediction combine in a single workflow.

### 1. Continuous 1D qNMR & Trace-Level Expansion

![Continuous 1D 1H NMR assay and sensitivity expansion of commercial 5-hydroxypentan-2-one](Docs/assets/hk1122_spectrum.png)

*Commercial 5-hydroxypentan-2-one lot in CDCl₃ (500 MHz, internal standard 1,3,5-trimethoxybenzene / TMB). Continuous chemical-shift axes pair an unclipped overview with a high-sensitivity expansion (▲ marks vertically clipped peaks), resolving open-chain alcohol M (**32 mg, 312 µmol**, `67 wt%`), cyclic ketal dimer K (**9.8 mg, 53 µmol**, `21 wt%`), trace recurring acetals (U1–U4), and an unassigned 1.48 ppm methyl-like singlet.*

### 2. Multiplicity-Edited 2D NUS HSQC & Voigt Satellite Deconvolution

![Signed multiplicity-edited NUS HSQC and Voigt/satellite overlap fits](Docs/assets/hsqc_and_voigt_fits.png)

*Top (feedstock): Phase-sensitive multiplicity-edited NUS HSQC separates positive CH/CH₃ (solid blue) from negative CH₂ (dashed orange), placing the unassigned 1.48 ppm singlet at ¹³C `26.9 ppm`—12 ppm downfield of the published cyclic hemiketal monomer at 14.9 ppm—while resolving an oxygenated CH₂ at 3.96 / 67.6 ppm. Bottom (crude TBS protection): Voigt deconvolution separates overlapping silyl tert-butyl peaks, and a frozen out-of-window template subtracts the underlying TMB OMe ¹³C satellite from the product CH₂OTBS triplet.*

### 3. Forward Shift Prediction & Executive Species Accounting

![Measured vs CSP5 and CASCADE-2.0 predicted shifts on protected ketone P](Docs/assets/cl048_structures_predicted.png)

*Shared-orientation RDKit depictions generated from one atom-indexed `structure.sdf` compare measured shifts on protected ketone P against solvent-aware `csp5` (¹H MAE `0.03 ppm` across 29 benchmarked project sites) and `cascade` (¹³C GPR) after topological and rotational equivalence averaging.*

Each experiment concludes in one structured reaction report ([Analysis/report_template.md](Analysis/report_template.md)) leading with mass-first qNMR accounting, bulk scaling, diagnostic evidence, and explicit four-tier assignment confidence (**Confirmed**, **Supported**, **Tentative**, **Unidentified**):

| Species / marker | Aliquot (15.7 mg) | Bulk crude (15.87 g) | Diagnostic evidence | Confidence |
|---|---:|---:|---|---|
| **Protected ketone P** (MW 216.39) | **11.27 mg (52.06 µmol)**, `71.8 wt%` | **11.39 g (52.6 mmol)** | 3.61 t (6.1), 2.50 t (7.2), 2.14 s, 1.78 quint (6.5), 0.88 s, 0.03 s; 4 backbone sites agree within ±1.0%; CSP5 & CASCADE match (`98%` of assayed open-chain M) | **Supported** |
| **Free hydroxyketone M** (MW 102.13) | <0.5% of P | <0.05 g | Diagnostic 2.59 t and 3.65 t absent; trace 2.16 shoulder separated by Voigt fit | **Not detected** |
| **(TBS)₂O** (MW 246.54) | **1.21 mg (4.90 µmol)**, 7.7 wt% | **1.22 g (4.95 mmol)** | 0.86 s (18H) & 0.01 s (12H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **TBSOH** (MW 132.28) | **0.61 mg (4.57 µmol)**, 3.9 wt% | **0.61 g (4.62 mmol)** | 0.91 s (9H) & 0.09 s (6H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **Recurring U4 acetal** (MW 186.25) | **0.083 mg (0.45 µmol)**, 0.53 wt% | **0.084 g (0.45 mmol)** | 5.08 dd (4.9, 2.0) & 5.00 d (4.6) (2:1 diastereomers) + 4.16 m + 3.37 m; CSP5/CASCADE match | **Supported motif; tentative structure** |
| **Cyclic ketal dimer K** (MW 186.25) | **0.001 mg (0.01 µmol)**, 0.01 wt% | **0.001 g (0.01 mmol)** | Dropped >250× vs feedstock; partitioned into aqueous DMF washes | **Tentative trace** |
| **Aromatic/alkene trace** (7.63–7.66 / 6.98–7.05) | 0.55 / 1.15 µmol H-eq | ~0.04 mmol H-eq | 15.4 Hz splitting; CHCl₃ ¹³C satellite subtracted; TBS-imidazole ruled out by CSP5 (no 0.46 ppm SiMe₂) | **Unidentified** |

For interactive visual inspection, `nmrtoolkit` also includes a desktop `PySide6` viewer (`nmr view`) supporting 1D overlays, 2D contour slicing across uniform and NUS-reconstructed maps, and non-destructive JSON display sessions.

## Workflow Overview

```mermaid
flowchart TD
    A1["Signals Notebook API
(INSPECT / NOTES / FULL snapshots)"] --> B["Sample Provenance & Context
(Stoichiometry, workup history, TMB mass in g)"]
    A2["Auto-Forwarded Spectrometer Email (Gmail)
or Local RawSpectra/*.jdf"] --> C["Audited 1D & 2D NMR Processing (nmrtoolkit)
FIR compensation · WLS phase anchors · signed HSQC · NUS FISTA"]
    B --> C
    C --> D["Quantitative Deconvolution & Correlation
Flank-baseline integrals · Voigt + satellite fits · TMB qNMR · H–C strips"]
    E["Candidate Structures (SMILES / SDF)
Products, starting-material impurities, side reactions"] --> F["Isolated ML Shift Predictors
CSP5 (1H/13C) · CASCADE-2.0 (13C) · MagNET (optional)"]
    F --> G["Conformer & Symmetry Alignment
Boltzmann weighting · equivalence averaging · shared-index RDKit plots"]
    D --> H["Confidence-Graded Reaction Report & NMR_REFERENCE.md
Confirmed · Supported · Tentative · Unidentified + stable U# labels"]
    G --> H
    H --> I["Parallel Subagent Verification
Blind de novo assigner · Red-team challenger · Figure/report QA"]
```

| Stage | Core workflow | Key scientific & processing considerations | Detailed guides |
|---|---|---|---|
| **1. Data & Context Ingestion** | Retrieve ELN stoichiometry, procedures, and PDFs into offline snapshots via `SignalsAPI`; collect `.jdf` FIDs from read-only Gmail spectrometer forwards or `RawSpectra/`. | • Select minimal snapshot mode (`INSPECT`, `NOTES`, `FULL`) and verify manifest completeness and attachment state before reading.<br/>• Tie every tube to sample stage, solvent, storage timing, and exact TMB standard dose in grams; prefer documented corrections over superseded notes.<br/>• Preserve raw `.jdf` files unmodified with SHA-256 provenance. | [SignalsAPI](Scripts/SignalsAPI/README.md) |
| **2. 1D Processing & qNMR** | Inspect JEOL headers, compare candidate line broadenings, transform and phase 1D ¹H FIDs, extract flank-corrected integrals and Voigt/Lorentzian fits, and calibrate qNMR. | • Apply exact JEOL FIR `digital_filter` group-delay skip and carrier-pivoted fractional-dwell phase ramp; replay locked calibration across 0–0.5 Hz apodization trials.<br/>• Refine linear phase via WLS across ≥3 complex multiplet anchors (16 spin-1/2 and spin-1 `d3`/`q5` patterns) with a systematic phase-uncertainty floor.<br/>• Separate overlaps using shared-shim Voigt widths, ¹³C/²⁹Si satellite branches, frozen out-of-window templates, SVD conditioning checks, and T₁ relaxation audits (`sat_recovery.jxp`). | [1D Proton](Docs/nmrtoolkit/PROTON_PROCESSING.md) · [NMR Toolkit](Scripts/nmrtoolkit/README.md) |
| **3. 2D Processing & Correlations** | Decode uniform and NUS JEOL 2D acquisitions into phase-sensitive edited HSQC (`CH/CH₃` vs `CH₂`) and magnitude COSY/HMBC maps; extract 2D maxima and strips. | • Calibrate F2/F1 phases and global sign on known crosspeaks with independent holdout `CH/CH₃` and `CH₂` checks—never positive-only autophasing.<br/>• Compare zero-expanded `schedule_fft` against dual-threshold complex L1 FISTA maps (`conservative`, `sensitive`) with no imposed symmetry.<br/>• Account for native indirect resolution, box-boundary clipping, and periodic ¹³C spectral folding. | [Signed HSQC](Docs/nmrtoolkit/HSQC_PROCESSING.md) · [2D COSY / HMBC](Docs/nmrtoolkit/2D_PROCESSING.md) |
| **4. Shift Prediction & Reporting** | Standardize candidate isomers into `structure.sdf`, run isolated local ML predictors (`csp5`, `cascade`, optional `magnet`), and synthesize evidence into reaction reports. | • Specify full stereochemistry and protonation/tautomer states; scale conformer count to molecular flexibility and submit engines in separate non-blocking calls.<br/>• Manually average homotopic, enantiotopic, and fast-exchanging sites while keeping diastereotopic protons and slow rotamers distinct.<br/>• Grade assignments (`Confirmed`, `Supported`, `Tentative`, `Unidentified`), retain stable `U#` labels in `Docs/NMR_REFERENCE.md`, and audit complex mixtures with blind/red-team/QA subagents. | [Shift Prediction](Docs/nmrtoolkit/SHIFT_PREDICTION.md) · [Report Template](Analysis/report_template.md) |

## Project Structure

| Location | Scope | Purpose |
|---|---|---|
| `Scripts/nmrtoolkit/` | Tracked | Core 1D/2D processing, multiplet & Voigt fitting, qNMR, 2D FISTA, shift-prediction adapters, plotting, Qt viewer, and `nmr` CLI. |
| `Scripts/shift_engines/` | Tracked | One-time `uv` installers provisioning isolated local `CSP5`, `CASCADE-2.0`, and `MagNET` environments under `local/` (gitignored). |
| `Scripts/SignalsAPI/` | Tracked | Revvity Signals Notebook client, `INSPECT` / `NOTES` / `FULL` snapshot builder, and offline snapshot loader. |
| `Scripts/nmrtoolkit_tests/`, `Scripts/SignalsAPI/tests/` | Tracked | Portable offline test suites using synthetic and in-memory NMR/notebook fixtures. |
| `Docs/nmrtoolkit/`, `Docs/assets/` | Tracked | Processing and shift-prediction workflow guides, plus curated showcase figures. |
| [Analysis/report_template.md](Analysis/report_template.md) | Tracked | Standard layout and reporting conventions for reaction NMR analyses. |
| `RawSpectra/` | Local workspace | Original unmodified spectrometer files (`.jdf`) and acquisition records. |
| `Resources/` | Local workspace | Reagent inventories, supplier certificates, collaborator notes, and pulse-sequence references. |
| `Analysis/CL-XXX/` | Local workspace | Per-reaction Signals snapshots, JSON recipes, immutable processing runs, shift predictions, figures, and main report (`CL-000` holds stock/standard checks). |
| `Docs/NMR_REFERENCE.md` | Local workspace | Cumulative cross-experiment registry of established species, diagnostic shifts, and recurring `U#` unknowns. |
| `AGENTS.md`, `GEMINI.md` | Local workspace | Agent analysis, confidence-grading, quantification, and background review instructions. |

## References

### Chemical Shift Prediction & 3D Potential Engines

| Engine / Model | Role in LLM4NMR | Reference & Source |
|---|---|---|
| **CSP5** | Primary fast, solvent-aware ¹H and ¹³C shift and quantile-uncertainty predictor (`--engine csp5`, CPU PyTorch) | Rowlands et al., *Digital Discovery* ([DOI: 10.1039/D6DD00524A](https://doi.org/10.1039/D6DD00524A)) · [PyPI `csp5` 0.3.2](https://pypi.org/project/csp5/0.3.2/) |
| **CASCADE-2.0** | Independent 3D graph neural network + Gaussian-process ¹³C shift check for neutral organics (`--engine cascade`, `kgcnn` / TensorFlow) | Bhadauria et al., *ChemRxiv* ([DOI: 10.26434/chemrxiv-2025-r8m9m](https://doi.org/10.26434/chemrxiv-2025-r8m9m)) · [GitHub `asbhd/CASCADE-2.0`](https://github.com/asbhd/CASCADE-2.0) |
| **MagNET** | Optional 3D equivariant ¹H/¹³C shift check across 12 calibrated solvents (`--engine magnet`, `MagNET-Zero` / `MagNET-PCM`) | Adams et al., *ChemRxiv* ([DOI: 10.26434/chemrxiv.15005989/v1](https://doi.org/10.26434/chemrxiv.15005989/v1)) · [GitHub `ekwan/MagNET`](https://github.com/ekwan/MagNET) |
| **AIMNet2** | ωB97M-D3 neural-network potential (`aimnet2_wb97m_0`) used for gas-phase conformer geometry relaxation inside the MagNET pipeline | Anstine, Zubatyuk & Isayev, *Chem. Sci.* 2025, 16, 10228–10244 ([DOI: 10.1039/D4SC08572H](https://doi.org/10.1039/D4SC08572H)) · [GitHub `isayevlab/AIMNet2`](https://github.com/isayevlab/AIMNet2) |

### NMR Processing, Reconstruction & Cheminformatics Foundations

- **nmrglue** — Helmus & Jaroniec, *J. Biomol. NMR* 2013, 55, 355–367 ([DOI: 10.1007/s10858-013-9718-x](https://doi.org/10.1007/s10858-013-9718-x) · [GitHub `jjhelmus/nmrglue`](https://github.com/jjhelmus/nmrglue)): JEOL `.jdf` binary parsing and low-level NMR primitives.
- **ACME Entropy-Minimization Autophasing** — Chen, Weng, Goh & Garland, *J. Magn. Reson.* 2002, 158, 164–168 ([DOI: 10.1016/S1090-7807(02)00069-1](https://doi.org/10.1016/S1090-7807(02)00069-1)): initial 1D phase estimation prior to complex multiplet-anchor WLS refinement.
- **FISTA Complex L1 NUS Reconstruction** — Beck & Teboulle, *SIAM J. Imaging Sci.* 2009, 2, 183–202 ([DOI: 10.1137/080716542](https://doi.org/10.1137/080716542)): fast iterative shrinkage-thresholding solver used for dual-threshold 2D non-uniform sampling reconstruction in COSY, HSQC, and HMBC.
- **RDKit & ETKDGv3** — Landrum et al., [RDKit](https://www.rdkit.org/); Wang, Witek, Landrum & Riniker, *J. Chem. Inf. Model.* 2020, 60, 2044–2058 ([DOI: 10.1021/acs.jcim.0c00025](https://doi.org/10.1021/acs.jcim.0c00025)): canonical isomeric SMILES standardization, ETKDGv3 3D conformer generation, MMFF94/UFF force-field relaxation, and CoordGen 2D shift-labeled depictions.
- **Scientific & Viewer Stack** — [SciPy](https://scipy.org/) (nonlinear least-squares Voigt, multiplet-anchor, and saturation-recovery T₁ fitting), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), and [PySide6](https://doc.qt.io/qtforpython-6/) (interactive 1D/2D desktop viewer).
- **Instrument & ELN Interfaces** — JEOL Delta `.jdf` acquisition format (audited FIR filter tables, P/N edited HSQC encoding, NUS schedules, and `sat_recovery.jxp` relaxation arrays) and the Revvity Signals Notebook REST API ([Scripts/SignalsAPI](Scripts/SignalsAPI/README.md)).
