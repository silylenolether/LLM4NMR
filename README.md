# LLM4NMR

Agent-orchestrated NMR analysis framework and Python toolkit for reaction mixtures, purification fractions, and commercial reagents. LLM4NMR combines experimental records, reproducible 1D and 2D spectrum processing, internal-standard qNMR, ML chemical-shift prediction, and confidence-graded reporting to identify and quantify products, starting materials, equilibrium species, byproducts, and recurring unknowns—guiding synthesis, workup, and purification decisions.

> [!IMPORTANT]
> **Scope & Agent Bootstrap**
>
> This repository provides the fetching, processing, measurement, and shift-prediction engines operated by an LLM coding agent alongside local workspace instructions (not a standalone app). Live Signals Notebook (`SignalsAPI`) and Gmail spectrometer fetching require external credentials and connector setup.


## Showcase

Each example below traces the progression from raw spectrometer data or an unlabeled candidate structure to a quantitative or structural conclusion where routine manual/human inspection may be prone to error.

### 1. 1D Processing & Multi-Component Mixture Assay

<img src="Docs/assets/cap1_1d_qnmr_progression.png" alt="From raw JEOL FID and digital-filter phase roll to multiplet-phased color-coded 1D qNMR spectrum" width="860">

<img src="Docs/assets/cap1_feedstock_structures.png" alt="Color-coded observed and ruled-out feedstock candidate structures with 1H and 13C shifts" width="860">

*Commercial 5-hydroxypentan-2-one feedstock in CDCl₃ (500 MHz, internal standard 1,3,5-trimethoxybenzene / TMB). Digital-filter delay correction and weighted least-squares (WLS) multiplet phasing convert the dispersive raw FFT into a pure-absorption continuous spectrum. Whereas a nominal 92% supplier certificate lumps monomer and oligomers together, species-resolved qNMR reveals **67 wt%** reactive open-chain alcohol M (**32 mg, 312 µmol**) alongside **21 wt%** unreactive cyclic ketal dimer K (**9.8 mg, 53 µmol**) prior to a multi-gram silylation, while multiplicity-edited HSQC (δC 26.9 vs published 14.9 ppm) rules out the cyclic hemiketal monomer for the 1.48 ppm singlet.*

### 2. Quantitative Overlap & Satellite Deconvolution

<img src="Docs/assets/cap2_valley_cut_and_voigt.png" alt="Generic valley cut (−12%) and un-subtracted TMB 13C satellite (+1.7%) vs Voigt + 29Si deconvolution and fixed satellite subtraction" width="860">

*Crude TBS-protection mixture in CDCl₃. A generic valley-to-valley integral cut on the central tert-butyl peak undercounts product by **12%** (45.8 vs 52.1 µmol) due to elevated inter-peak valleys, clipped Lorentzian wings, and unmodeled ²⁹Si satellites between flanking silanol and disiloxane peaks, while integrating the raw CH₂OTBS triplet window at 3.61 ppm overcounts by **1.7%** (52.9 µmol) from the buried downfield ¹³C satellite of TMB OMe. Voigt + ²⁹Si deconvolution (52.7 µmol) and fixed parent-peak ¹³C satellite subtraction (52.6 µmol) bring both signals into close alignment with all four independent backbone resonances (**52.1 µmol** mean, **±1.0%**).*

<img src="Docs/assets/cap2b_crowded_voigt_sensitivity.png" alt="Simultaneous shared-shim Voigt deconvolution of 4 crowded signals in CD3OD with residual and 4-panel sensitivity checks" width="860">

*Crowded four-species qNMR overlap in acidic CD₃OD (500 MHz, lb = 0 Hz). Because acidic methanol deuterates **81%** of the isolated TMB aromatic protons (6.05 ppm)—which would inflate product mass ~5×—quantification relies on non-exchangeable TMB OMe at 3.734 ppm, separated by 1.9 Hz from Product N–CH₃ (3.729 ppm) alongside two CH₂OH triplets (3.707 and 3.665 ppm). Simultaneous shared-shim Voigt fitting (`nmrtoolkit.lineshape.fit_lineshape`, shared Gaussian width 0.82 Hz) resolves **0.59 H** TMB OMe, **2.91 H** Product N–CH₃, and **1.98 / 2.03 H** CH₂OH with flat residuals (normalized RMS **0.0066**, SVD condition number **13.4**). Sensitivity checks show that swapped wide-bound starts recover the same global minimum, whereas off-target initialization (+0.015 ppm), forcing TMB center by −0.40 Hz (+118% area), or omitting the Gaussian shim visibly degrades the doublet valley or wings; lb = 0.3 fitting (**0.59 H**) and the carrier CHCl₃ stock ratio (**0.60 H**) independently corroborate the scale.*

### 3. 2D NUS Reconstruction & Ring-Closure Elucidation

<img src="Docs/assets/cap3_2d_nus_elucidation.png" alt="50% NUS grid FFT vs L1 FISTA HMBC proving 5-membered over 7-membered cyclic enol-ether closure" width="860">

*Claisen-like lactone coupling side product (50% non-uniformly sampled HMBC, 500/126 MHz). Strong γ-butyrolactone (GBL) indirect-dimension sampling ridges obscure weak long-range crosspeaks in the raw zero-filled NUS transform. Compressed-sensing (L1 FISTA) reconstruction resolves three-bond HMBC correlations from ring OCH₂ (4.20 → C 176.6) and side-chain CH₂ (2.42 / 1.78 → C 200.0), establishing the 5-membered cyclic enol-ether ketone and ruling out the 7-membered isomer while flagging one-bond ¹³C satellite breakthrough.*

### 4. ML Chemical-Shift Prediction & Mixture Accounting

<img src="Docs/assets/cap4a_acetal_impurity_prediction.png" alt="Blank cyclic acetal impurity hypothesis through CSP5 and CASCADE prediction to verified 4-site 1H and 13C match" width="860">

<img src="Docs/assets/cap4_forward_prediction.png" alt="Blank structure hypothesis through CSP5 conformer and symmetry prediction to verified measured NMR match" width="860">

*Starting from unlabeled 2D candidate structures, `nmrtoolkit predict` generates 3D conformers, runs isolated local `csp5` (¹H/¹³C) and `cascade` (¹³C) models, and maps predicted shifts onto canonical 2D depictions (retaining diastereotopic CH₂ splittings while averaging symmetry-equivalent sites)—resolving a recurring 0.5 wt% cyclic acetal impurity across all four diagnostic ring and ether ¹H/¹³C sites (**top**, including its 2:1 diastereomeric 5.08 / 5.00 ppm split) and confirming target protected ketone P at **0.01 ppm** ¹H MAE and **0.2 ppm** ¹³C MAE (**bottom**).*

Analyses conclude in a structured reaction summary leading with mass-first qNMR accounting, diagnostic evidence, and explicit four-tier assignment confidence (**Confirmed**, **Supported**, **Tentative**, **Unidentified**):

| Species / marker | Bulk crude (15.87 g) | Diagnostic evidence | Confidence |
|---|---:|---|---|
| **Protected ketone P** (MW 216.39) | **11.39 g (52.6 mmol)**, **71.8 wt%** | 3.61 t (6.1), 2.50 t (7.2), 2.14 s, 1.78 quint (6.5), 0.88 s, 0.03 s; 4 backbone sites agree within ±1.0%; CSP5 & CASCADE match; **98%** yield from assayed open-chain M | **Supported** |
| **Free hydroxyketone M** (MW 102.13) | <0.05 g (<0.5% of P) | Diagnostic 2.59 t and 3.65 t absent; trace 2.16 shoulder separated by Voigt fit | **Not detected** |
| **(TBS)₂O** (MW 246.54) | **1.22 g (4.95 mmol)**, 7.7 wt% | 0.86 s (18H) & 0.01 s (12H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **TBSOH** (MW 132.28) | **0.61 g (4.62 mmol)**, 3.9 wt% | 0.91 s (9H) & 0.09 s (6H); ²⁹Si-corrected Voigt fit; CSP5 match | **Supported** |
| **Trace acetal byproduct** (MW 186.25) | **0.084 g (0.45 mmol)**, 0.53 wt% | 5.08 dd (4.9, 2.0) & 5.00 d (4.6) (2:1 diastereomers) + 4.16 m + 3.37 m; CSP5/CASCADE match | **Supported motif; tentative structure** |
| **Cyclic ketal dimer K** (MW 186.25) | **0.001 g (0.01 mmol)**, 0.01 wt% | Dropped >250× vs feedstock; partitioned into aqueous DMF washes | **Tentative trace** |
| **Aromatic/alkene trace** (7.63–7.66 / 6.98–7.05) | ~0.04 mmol (1H-equiv) | 15.4 Hz splitting; CHCl₃ ¹³C satellite subtracted; TBS-imidazole ruled out by CSP5 (no 0.46 ppm SiMe₂) | **Unidentified** |

### 5. Relaxation & Diffusion NMR (T₁ & DOSY)

Beyond standard 1D and 2D recipes, an agent can compose custom relaxation and diffusion analyses directly on raw JEOL multi-row arrays (`nmrtoolkit.reading`, `nmrtoolkit.relaxation`).

<img src="Docs/assets/cap5_t1_and_dosy.png" alt="T1 peak recovery across delays, site-specific T1 fits, 45-degree qNMR delay audit, and DOSY molecular-weight sizing" width="860">

*Top — Same-tube T₁ saturation recovery & qNMR delay audit (TMB + CH₂Br₂ in CDCl₃, 500 MHz):* Increasing the recovery delay τ from 0.1 to 50 s restores full peak magnetization and integration, yielding site-specific T₁ values (**1.98 s** TMB OMe, **4.21 s** TMB ArH, **6.30 s** CH₂Br₂) and quantifying short-delay 45°-pulse ratio bias (−2.7% at d₁ = 8 s vs <0.2% at d₁ = 30 s; d₁ ≥ 18 s for ≤1% loss).

*Bottom — Diffusion NMR (DOSY) molecular sizing (CDCl₃, 25 °C):* Fitting monoexponential signal attenuation across increasing gradient strengths (30–270 mT/m) against internal standards (EtOAc 88 Da, TMB 168 Da, stabilizer 341 Da; α = 0.63, R² = 0.986, plus a ~2.5 kDa PDMS control) separates monomer-scale (~230 Da), oligomeric (~400 Da), and polymeric species in an unpurified fraction.

### 6. Large-Scale Retrospective Multi-Spectrum Audit

<img src="Docs/assets/cap6_archive_retrospective_review.png" alt="Retrospective audit across 531 multi-vendor raw NMR files and 151 historical experiments showing aligned 1D stack and 4 confirmed vs reassigned species cards" width="860">

*Retrospective audit across **531** multi-vendor files (Bruker, Varian, JEOL, and JCAMP/Mnova) and **296** reaction or fraction spectra spanning **151** historical pyrimidinone and Dewar photochemistry experiments. Automated format unification, solvent re-referencing, duplicate/nested-path screening (**21** file flags), and whole-pattern matching across **77** ML-predicted structures confirm **33** recurring reaction and reference species—recovering **69%** Dewar photoconversion on blank notebook entries (**C1**)—while screening **36** open or ruled-out hypotheses and reassigning **8** misidentified products, including a claimed [2.2.0] DMAD cycloadduct shown to be dimethyl 2-methoxymaleate (**C2**), a logged aldehyde shown to be a chelated (Z)-β-enaminone (**C3**), and a claimed pentanamide shown to be a ring-opened N-acyl β-diketimine (**C4**).*

For interactive visual inspection, `nmrtoolkit` also includes a desktop viewer (`nmr view`) supporting 1D overlays, 2D contour slicing across uniform and NUS-reconstructed maps, and saved JSON display sessions.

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

| Stage | Workflow | Key considerations |
|---|---|---|
| **1. Ingestion** | Pull ELN procedures and stoichiometry into offline snapshots (`SignalsAPI`); collect `.jdf` files via Gmail forwards or local storage. | Verify snapshot completeness; match each tube to reaction stage, solvent, and TMB dose in grams; preserve raw `.jdf` files with SHA-256 hashes. |
| **2. 1D & qNMR** | Transform and phase 1D ¹H FIDs, compare line broadenings, extract integrals and peak fits, and calibrate qNMR. | Correct JEOL digital-filter delay and refine phase across ≥3 multiplets; deconvolve overlaps using shared linewidths, ¹³C/²⁹Si satellite models, and T₁ checks. |
| **3. 2D NMR** | Process uniform and NUS 2D data into edited HSQC and magnitude COSY/HMBC maps; extract crosspeaks and traces. | Calibrate edited-HSQC phases and CH/CH₃ vs CH₂ signs with held-out peaks; cross-check weak NUS signals across raw FFT and L1 FISTA maps without artificial symmetry; check ¹³C folding. |
| **4. Prediction & Review** | Run isolated local ML shift predictors (`csp5`, `cascade`, optional `magnet`) on 3D conformers and synthesize reaction reports. | Specify full stereochemistry and protonation/tautomer states; average symmetry-equivalent sites while keeping diastereotopic groups separate; grade confidence (**Confirmed**, **Supported**, **Tentative**, **Unidentified**) and audit with blind/red-team subagents. |

## Project Structure

| Location | Purpose |
|---|---|
| `Scripts/nmrtoolkit/` | Core 1D/2D processing, multiplet & Voigt fitting, qNMR, 2D FISTA, shift-prediction adapters, plotting, viewer, and `nmr` CLI. |
| `Scripts/shift_engines/` | One-time `uv` installers for isolated local CSP5, CASCADE-2.0, and MagNET environments. |
| `Scripts/SignalsAPI/` | Revvity Signals Notebook client, offline snapshot builder, and snapshot loader. |
| `Scripts/nmrtoolkit_tests/`, `Scripts/SignalsAPI/tests/` | Portable offline test suites using synthetic and in-memory NMR and notebook fixtures. |
| `Docs/nmrtoolkit/`, `Docs/assets/` | Processing and shift-prediction workflow guides, plus showcase figures. |

## References

- **CSP5** — Rowlands et al., *Digital Discovery* ([DOI: 10.1039/D6DD00524A](https://doi.org/10.1039/D6DD00524A)) · [PyPI `csp5` 0.3.2](https://pypi.org/project/csp5/0.3.2/)
- **CASCADE-2.0** — Bhadauria et al., *ChemRxiv* ([DOI: 10.26434/chemrxiv-2025-r8m9m](https://doi.org/10.26434/chemrxiv-2025-r8m9m)) · [GitHub `asbhd/CASCADE-2.0`](https://github.com/asbhd/CASCADE-2.0)
- **MagNET** — Adams et al., *ChemRxiv* ([DOI: 10.26434/chemrxiv.15005989/v1](https://doi.org/10.26434/chemrxiv.15005989/v1)) · [GitHub `ekwan/MagNET`](https://github.com/ekwan/MagNET)
- **AIMNet2** — Anstine, Zubatyuk & Isayev, *Chem. Sci.* 2025, 16, 10228–10244 ([DOI: 10.1039/D4SC08572H](https://doi.org/10.1039/D4SC08572H)) · [GitHub `isayevlab/AIMNet2`](https://github.com/isayevlab/AIMNet2)
- **nmrglue** — Helmus & Jaroniec, *J. Biomol. NMR* 2013, 55, 355–367 ([DOI: 10.1007/s10858-013-9718-x](https://doi.org/10.1007/s10858-013-9718-x)) · [GitHub `jjhelmus/nmrglue`](https://github.com/jjhelmus/nmrglue)
- **ACME Autophasing** — Chen, Weng, Goh & Garland, *J. Magn. Reson.* 2002, 158, 164–168 ([DOI: 10.1016/S1090-7807(02)00069-1](https://doi.org/10.1016/S1090-7807(02)00069-1))
- **FISTA L1 Reconstruction** — Beck & Teboulle, *SIAM J. Imaging Sci.* 2009, 2, 183–202 ([DOI: 10.1137/080716542](https://doi.org/10.1137/080716542))
- **RDKit & ETKDGv3** — Landrum et al., [rdkit.org](https://www.rdkit.org/); Wang, Witek, Landrum & Riniker, *J. Chem. Inf. Model.* 2020, 60, 2044–2058 ([DOI: 10.1021/acs.jcim.0c00025](https://doi.org/10.1021/acs.jcim.0c00025))
- **Revvity Signals Notebook API** — [Scripts/SignalsAPI](Scripts/SignalsAPI/README.md)
