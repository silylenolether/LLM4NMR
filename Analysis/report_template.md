# CL-XXX — NMR analysis

Updated: [date]. Samples: [aliquots/fractions/tubes and acquisition dates].

<!-- Use the reporting conventions in the repository's AGENTS.md.
Keep one main report per experiment. Write shared context once; remove unused
sections and these prompts. Replace placeholders with working image/source links. -->

## Executive summary

[Short paragraph: major species, interesting products/unknowns, approximate amounts, confidence and the strongest evidence. Follow with the experimental implication and any issue requiring attention. Keep most shifts in the table or detailed evidence.]

**Amounts:** [tube/fraction/batch; acquisition date; shared relative denominator]. Report **mass first, then mole amount**, e.g. **0.22 mg (0.72 µmol)**.

| Species / marker | Amount | Key evidence | Confidence |
|---|---|---|---|
| Intended product / candidate | [mg (µmol), or relative amount] | [diagnostic pattern / connection] | [Supported / Tentative] |
| Starting material | [amount / unresolved / not detected] | [diagnostic pattern] | [status] |
| Important side product | [amount] | [evidence] | [status] |
| Major unknown | [µmol H / defined relative integral] | [marker / fragment] | Unidentified |
| Other recurring unknowns | [largest individual marker; name a few when close in size] | [short marker list] | [status] |

<!-- Sort mainly by amount; promote products/interesting species; then confidence.
Comments are optional. Use separate inventories for distinct sample series if useful.
Omit standard/routine solvents; include chemically informative solvent species.
Keep molecular and proton-area bases explicit; do not sum potentially linked markers. -->

**Substantial solvent/residual signals:** [short note, with approximate amount where useful; omit if none].

## Contents

1. [Samples and spectra](#1-samples-and-spectra)
2. [Comparison across samples and time](#2-comparison-across-samples-and-time)
3. [Assignments and structural evidence](#3-assignments-and-structural-evidence)
4. [Interpretation and next steps](#4-interpretation-and-next-steps)
5. [Sample record and supporting checks](#5-sample-record-and-supporting-checks)

## 1. Samples and spectra

### 1.1 [Aliquot / sample 1]

[One short sample-specific finding paragraph. Insert processed labeled continuous spectrum.]

*Caption: solvent; named height reference and value; any vertical clipping. Label meaningful minor/mixed regions as well as the largest peaks; use tentative labels where appropriate.*

### 1.2 [Aliquot / sample 2 or final crude]

[What differs from the previous sample. Insert its continuous spectrum. Combine all same-tube 1D/2D evidence in the assignment discussion.]

### 1.3 [Same-tube repeat, when applicable]

[One-line pointer to the comparison below; avoid repeating a stable-storage conclusion here.]

## 2. Comparison across samples and time

**Basis:** [e.g., molecular markers per 100 SM; unidentified markers in H equivalents on that denominator].

| Species / marker | [Sample / date 1] | [Sample / date 2] | Change |
|---|---:|---:|---|
| Product | [value] | [value] | [interpretation] |
| SM | [value] | [value] | [interpretation] |
| Side product / unknown | [value] | [value] | [interpretation] |

[Insert continuous normalized overlay immediately below the table. Caption names the shared integral/standard, proton count, scale, samples/dates, and clipping. For little-changed storage repeats, use one sentence, a small table, and a compact overlay; link expanded plots and checks.]

<!-- Required for multiple aliquots, preparations from one material, or same-tube
repeats >1 day apart. Choose an appropriate common area-based scale. -->

## 3. Assignments and structural evidence

[Insert RDKit 2D structures with matching group/atom labels, actual peak shifts, and evidence (`nmrtoolkit.structure_figure.draw_shift_structures`, loading `structure.sdf` with `removeHs=False` so measured and predicted panels share atom indices and layout). Show tentative peak-to-atom assignments on the drawing with `?` (e.g. `"3.85?"`). Draw supported fragments where a full structure is unavailable.]

| Species / group | δH, multiplicity, J / Hz | δC | Observed / expected H or marker amounts | Evidence / reference |
|---|---|---|---|---|
| [same label as drawing] | [two-decimal shift; one-decimal J] | [one decimal] | [integral / amount] | [correlation / reference] |

[Explain important matches, contradictions, and discriminating alternatives. Identify evidence transferred from other experiments. Include annotated 2D spectra where available.]

[For proposed structures, name the predictor and solvent, link its output, and compare diagnostic shifts with the measured spectrum and 2D correlations.]

<!-- New identities need structures and integration/literature comparisons.
Give species >5% of the largest interesting species detailed attention; name the
reference, excluding solvents/standard/deliberately excess reagents. Smaller
intended products still matter. For unknowns, state the marker-area basis.
Verify exact literature compound/solvent; cite primary source, compound ID, and
main-text/SI page or spectrum number. Omit unavailable table columns. -->

## 4. Interpretation and next steps

[Short chemical conclusion and practical steps that distinguish important alternatives or help reaction/isolation decisions.]

### 4.1 Other points worth your attention

[Include any additional observation, unresolved conflict, cross-experiment pattern, data issue, or decision that deserves the user's attention. Explain its practical consequence and suggested action briefly. Bring urgent items into the executive summary too. Omit this section when there is nothing useful to add.]

## 5. Sample record and supporting checks

### 5.1 Integration backgrounds and overlap separation

[Start with consequential overlaps: observed trace, components, total fit, background, residual. Identify the adopted marker and excluded/subtracted contribution.]

[Then show simple integrations in compact grids with one legend, readable labels, backgrounds/boundaries, and minimal blank space. Link full numerical results.]

<!-- Amounts: mass first, then mole amount when available. Use one rounded value
if evaluated variation is <±5% of its center (e.g. 0.21–0.23 mg becomes 0.22 mg);
otherwise a useful range. Evaluate unrounded numbers, state the variation's basis
once, and preserve exact values in supporting data. -->

### 5.2 Sample identity and history

| Sample | Material / preparation | Relevant timing, treatment, or correction |
|---|---|---|
| [ID] | [aliquot/fraction; sample mass when relevant] | [concise history] |

[Link notes and retained historical reports; record consequential corrections briefly.]

### 5.3 Acquisition and standard record

| Sample / acquisition | Solvent / spectra | Essential acquisition details | TMB mass / g |
|---|---|---|---:|
| [ID/date] | [solvent; ¹H/COSY/etc.] | [field; relevant delay/temperature] | [documented mass / none] |

TMB is 1,3,5-trimethoxybenzene delivered in CDCl₃ solution; use its mass recorded in grams in the notes. [Name the chosen standard marker and material exceptions.]

### 5.4 Additional checks and source notes

[Only useful minor checks, exclusions, reference locations, and links to processed data/settings. Routine calculations, software commands, tests, and troubleshooting stay in supporting files.]
