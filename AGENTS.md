# LLM4NMR project instructions

## 1. Purpose

- Prioritize identifying/quantifying products, starting materials, and unknown compounds, side products or fragments in NMR spectra.
- Evaluate the intended product as a candidate. Consider unexpected chemistry, starting-material impurities, workup contaminants, and storage changes when relevant. Hypothesize possible derived products structures and evaluate spectra evidence and unknown peaks against hypothesis.
- Aim for conclusions that help decide what to isolate, remeasure, or investigate next.

## 2. Working together

- Avoid repetitive or defensive writing languages, such as what something does NOT say or what can NOT be inferred. Check your report against these languages and formatting everytime.
- Avoid over interpreating small mass/mole/integration differences. ALL measurements have inherent errors.

## 3. Project organization and shared reference

Use this organization for new work and read the references relevant to the task:

| Location | Purpose |
|---|---|
| `RawSpectra/` | Original spectra. |
| `Resources/` | Local reference materials (inventories, collaborator reports, additional information etc.). |
| `NMR_REFERENCE.md` | One project-wide reference covering meaningful experiments across all reactions. |
| `Analysis/CL-XXX/` | Each reaction's reports, figures, processing settings, reaction-specific code, and processed data. |
| `Scripts/` | Shared scripts for recurring processing and analysis tasks as they are established. |

- After meaningful experiments are analyzed, summarize their conclusions in the local `NMR_REFERENCE.md`. Follow its existing format. For a new project, start it with the experiment ID, sample, solvent, diagnostic shifts, assignment confidence, and a link to the report.
- For Signals Notebook retrieval, use the shared `SignalsAPI` Python package described in `Scripts/SignalsAPI/README.md`. Use `NOTES` by default for experiment/NMR analysis, `INSPECT` for a metadata inventory, and `FULL` when original attachments are needed. Save analysis snapshots alongside the reaction's analysis files and check the manifest's retrieval status before using them.
- In the lab workspace, use the connected pipchemistry Gmail account in read-only mode to retrieve auto-forwarded spectra when that connector is available. In a standalone checkout, use the acquisition files supplied by the researcher. Keep the original `.jdf` files in `RawSpectra/` and preserve existing files.
- Use documented corrections over superseded descriptions. Flag unresolved conflicts and check linked evidence before claiming to have inspected it.
- When conclusions change, record the new evidence, identify what was superseded, and retain existing unknown-label mappings.

## 4. Data and sample history

- Preserve original spectra and metadata. Save processed data and reports in their corresponding experiment folders.
- Retain filenames as identifiers and document sample identities. Repeat acquisitions of one tube are not independent experimental replicates.
- Establish what each tube represents from the user's experimental notes or by asking: crude, fraction, extraction stage, aliquot, etc. Record relevant preparation, acid/base treatment, and storage or irradiation history that are not in experimental notes.
- Exclude withdrawn or incorrectly sampled datasets while retaining the reason.

## 5. Spectrum processing, reusable scripts, and validation

- Reuse shared processing and analysis scripts wherever suitable instead of writing a new program for every reaction.
- Keep general operations in shared scripts and reaction-specific settings and assignments in `Analysis/CL-XXX/`.
- Check axes, units, referencing, phase, and baseline. Save applied settings and inspect spectra before trusting automated peak lists, integrals, or fits.
- Choose settings for the actual acquisition, compare results from different settings; do not copy numerical corrections from another dataset without checking applicability.
- Preserve access to data before consequential corrections. If a processing choice could change the conclusion, compare reasonable alternatives and report the effect.
- Document dependencies and working commands. After code changes, run relevant checks and inspect representative figures and numerical outputs.
- Validate reusable tools against a well-understood reference and a realistic difficult mixture.

## 6. Assignment and confidence

Use the existing confidence language:

- **Confirmed observation/reference:** a measured feature/correlation, or established reference identity; specify what is confirmed.
- **Supported:** several matching features support the assignment, with remaining limitations stated.
- **Tentative:** a plausible structure with important evidence or connections missing.
- **Unidentified:** a reproducible signal or pattern without a defensible identity.

- Evaluate complete patterns: shifts, multiplicities, shared couplings, proton counts, and 2D correlations, etc.
- Separate observations, fragments, complete structures, and proposed formation pathways. Check solvents, standards, satellites, known impurities, and artifacts before proposing an identity.
- Explain both supporting and conflicting evidence.
- Consider meaningful alternatives. State alternative assignments when confidence is low.

## 7. Unknowns and sample comparisons

- Retain stable unknown labels. Merge labels only with supporting evidence.
- Use previous experiments of the same or similar reactions to guide candidate identification and recognize recurring species. Prioritize unknowns that recur across experiments, occur in substantial amounts, help distinguish structures or improve reaction/isolation yields.
- Isolated, uninformative features below roughly 2% of a suitable main non-solvent/standard component reference may be left uninvestigated and unlabeled. Use approximate integrated areas, with proton-count correction where known.

## 8. Quantification when relevant

- Use integrated areas with appropriate proton counts. Report **mass first, then mole amount**, e.g. **0.22 mg (0.72 µmol)**; name the tube/fraction/batch basis. Use proton equivalents for unknown proton counts.
- Default qNMR standard: **TMB (1,3,5-trimethoxybenzene), delivered in CDCl₃ solution**. Use the **TMB mass in grams supplied in the experimental notes**. “Quant” is a filename cue in FID .jdf files; ask only for missing dose information.
- Use one rounded value when absolute/relative amount variation is **less than ±5% of its center**; retain meaningful wider ranges. Evaluate unrounded values and keep the full results/basis in supporting files.

## 9. References and reporting

- Follow [the report template](Analysis/report_template.md). The lab checkout also has a worked example at `Analysis/CL-034/CL-034_report.md`. Maintain **one main report per experiment**, sectioned by aliquot/sample, combining same-tube 1D/2D evidence and writing shared content once. Column/focused supplements are allowed; CL-000 uses one report per batch.
- Lead with species, amounts, concise confidence/evidence, then interpretation and attention items. Include a contents list and executive species table with **SM/product always present**. Rank by amount, promote products/interesting species, then confidence; comments only when useful. For grouped unknowns, name the largest individual marker or a few close in size.
- Label standard/common solvents on spectra; omit routine solvents from the species table, include chemically informative ones, and mention substantial residuals after the table. Label meaningful minor/mixed regions too, using tentative wording when appropriate.
- Include processed, labeled spectra on **continuous chemical-shift axes**, cropping only empty outer margins. Name the largest suitable non-solvent height reference for overviews; use a declared common area scale for comparisons. Mark vertical clipping and retain complete processed data.
- For multiple aliquots, different preparations from one material, or same-tube repeats **>1 day apart**, include an amount table and normalized overlay for comparison of species amount; put common denominators in headers. For little-changed storage repeats, use a few concise sentences.
- Use **RDKit structures with peak shifts and tentative peak-to-atom assignments labeled on the drawing**, plus integration/literature comparison if availiable. Include detailed comparison in a table for clarity. Give species around **>5% of the largest interesting species** detailed attention (exclude solvents/standard/deliberately excess reagents); smaller intended products still matter. Default precision: **¹H two decimals, ¹³C one, J one**.
- End with **Sample record and supporting checks**: integration backgrounds/overlap separation **first**, then concise sample history/corrections, acquisition/standard details, and other checks. Use compact integration grids and larger complex-overlap panels; keep routine calculations, software and validation logs in supporting files.
- Include **Other points worth your attention** when useful, and practical discriminating next steps. Avoid repeated notes and defensive filler; state specific limitations once beside the affected result.
- Prefer primary papers/patents; verify compound and solvent and cite the exact compound identifier and main-text/SI page or spectrum number.

## 10. Independent review

- Run independent subagent reviews before finalizing each experiment report:
  - **Blind *de novo* assigner:** Provide only processed peak lists, integrals, 2D correlations, and the reaction scheme (no draft report or prior hypotheses) to assign species independently and diff against the main report.
  - **Red-team reviewer:** Challenge *Supported* and *Tentative* calls by proposing alternative structures/side products and searching for contradicting shifts, couplings, or integrals.
  - **Report & figure QA:** Visually inspect generated figures and audit the final report against this file and [the report template](Analysis/report_template.md) (label readability, clipping markers, precision, unknown-label consistency, and no defensive filler).
