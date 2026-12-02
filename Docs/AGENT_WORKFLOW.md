# LLM4NMR Agent Workflow Guide

Shared, lab-neutral conventions for LLM agents analyzing NMR experiments with `nmrtoolkit`. Keep lab-specific settings (experiment ID format, local data sources, custom report templates, OS paths) in your local gitignored instruction file (`CLAUDE.md` or `AGENTS.md`).

## 1. Purpose and Communication

- Prioritize identifying and quantifying products, starting materials, side products, and unknown compounds or fragments.
- Evaluate the intended product as a candidate, and consider unexpected chemistry, starting-material impurities, workup contaminants, and storage changes when relevant.
- Keep writing concise and decision-oriented; avoid repetitive or defensive filler (such as listing what cannot be inferred) and do not over-interpret small integration or mass differences.

## 2. Workspace Organization

| Location | Purpose |
|---|---|
| `RawSpectra/` | Original spectra and experimental notes (read-only originals). |
| `Resources/` | Local reference materials, custom report templates, and collaborator files. |
| `Docs/NMR_REFERENCE.md` | Project-wide reference table summarizing analyzed compounds, diagnostic shifts, confidence, and report links across experiments. |
| `Analysis/<EXP-ID>/` | Per-experiment reports, figures, reaction-specific scripts, and processed outputs. |
| `Scripts/` | Shared processing and shift-prediction toolkits (do not edit tracked files during routine analysis). |

- After each meaningful experiment, append or update its summary in `Docs/NMR_REFERENCE.md` (experiment ID, sample, solvent, diagnostic shifts, confidence, and report link).
- Preserve original spectra and metadata; retain filenames as identifiers and establish what each tube/sample represents from experimental notes or by asking.
- Follow documented corrections over superseded notes; when conclusions change, record the new evidence, note what was superseded, and keep existing unknown labels stable.

## 3. Spectrum Processing and Validation

- Use `Scripts/nmrtoolkit/` wherever applicable (guides: [PROTON_PROCESSING.md](nmrtoolkit/PROTON_PROCESSING.md), [2D_PROCESSING.md](nmrtoolkit/2D_PROCESSING.md), [HSQC_PROCESSING.md](nmrtoolkit/HSQC_PROCESSING.md), [SHIFT_PREDICTION.md](nmrtoolkit/SHIFT_PREDICTION.md)).
- Keep reaction-specific settings, ad-hoc readers (e.g. Bruker/Varian via `nmrglue`), and plotting scripts inside `Analysis/<EXP-ID>/`.
- Check axes, units, referencing, phase, and baseline, and visually inspect processed spectra before trusting automated peak lists, integrals, or fits.
- Choose processing settings for each acquisition rather than blindly copying parameters across datasets; compare reasonable alternatives when a processing choice could change the conclusion.

## 4. Assignment, Confidence, and Shift Prediction

Use four explicit confidence tiers:
- **Confirmed:** a measured feature/correlation or established reference identity (state what is confirmed).
- **Supported:** multiple matching features support the assignment, with remaining limitations stated.
- **Tentative:** a plausible structure with important evidence or connections missing.
- **Unidentified:** a reproducible signal or pattern without a defensible identity.

- Evaluate complete patterns: chemical shifts, multiplicities, shared couplings, proton counts, and 2D correlations.
- Check solvents, satellites, known impurities, and artifacts before proposing an identity; separate observations, fragments, full structures, and proposed pathways.
- Test proposed structures with local shift predictors ([SHIFT_PREDICTION.md](nmrtoolkit/SHIFT_PREDICTION.md)) when reliable literature references are unavailable, saving outputs under `Analysis/<EXP-ID>/` and comparing diagnostic shifts and 2D contacts.
- Prefer primary literature or trusted databases; verify exact compound and solvent and cite the identifier and page/spectrum number.

## 5. Unknowns, Quantification, and Comparisons

- Keep stable unknown labels across experiments; merge labels only with supporting evidence. Prioritize unknowns that recur, are substantial, or inform structure/yield decisions.
- Isolated, uninformative features below ~2% of a main non-solvent reference may be left unlabeled.
- When quantifying from integrated areas (with proton-count correction), state the basis (tube/fraction/batch, or proton equivalents when proton count is unknown) and report mass first when molecular weight and standard/total mass are known (e.g., `0.22 mg (0.72 µmol)`). Use one rounded value when variation is within ±5% of center; otherwise report a range.

## 6. Reporting and Independent Review

- Follow the user's preferred report template or example if provided in `Resources/` (or the repo's starter structure), keeping one main report per experiment combining same-tube 1D/2D evidence.
- Lead with species, amounts, confidence, key evidence, and practical next steps. Default precision: ¹H two decimals, ¹³C one decimal, *J* one decimal.
- Plot processed, labeled spectra on continuous chemical-shift axes (cropping only empty outer margins, never interior gaps). For multi-aliquot or time-course comparisons, include an amount table and normalized overlay on a declared shared area basis.
- Include RDKit 2D structures with measured/tentative shifts labeled on the drawing for major species (roughly >5% of the largest non-solvent/non-excess species) and intended products.
- End with concise sample history, integration backgrounds/overlap fits, and acquisition metadata; keep routine scripts and logs in supporting files.
- For difficult or consequential assignments, run an independent review (e.g. a fresh subagent checking peak lists/2D data without prior bias) to surface contradictions or alternatives.
