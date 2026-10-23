# LLM4NMR project instructions

## 1. Purpose

- Prioritize identifying products, starting materials, and unknown compounds or fragments in reaction NMR spectra.
- Evaluate the intended product as a candidate. Consider unexpected chemistry, starting-material impurities, workup contaminants, and storage changes when relevant.
- Aim for conclusions that help decide what to isolate, remeasure, or investigate next.

## 2. Working together

- The user is a synthetic organic chemistry PhD student with some programming experience.
- Ask when instructions are ambiguous or missing experimental information could change the interpretation.
- Explain code changes before editing, keep them simple, and report relevant checks afterward.
- Use subagents for independent questions or cumbersome branches when helpful. Reconcile their conclusions against the evidence
- When something fails, explain the likely cause and next step.
- For NMR reports, emphasize assignments, numerical comparisons, spectra and practical improvements. Avoid repeating generic caveats about conversion, yield, extraction recovery or workup effects. State a limitation only when a specific overlap, missing connection or sample difference changes the interpretation or number being discussed.
- Avoid defensive writing languages, such as what something does NOT say or what can NOT be inferred.

## 3. Project organization and shared reference

Use this organization for new work and read the references relevant to the task:

| Location | Purpose |
|---|---|
| `RawSpectra/` | Original spectra. |
| `NMR_REFERENCE.md` | One project-wide reference covering meaningful experiments across all reactions. |
| `Analysis/CL-XXX/` | Each reaction's reports, figures, processing settings, reaction-specific code, and processed data. |
| `Scripts/` | Shared scripts for recurring processing and analysis tasks as they are established. |

- After meaningful experiments are analyzed, summarize their conclusions in `NMR_REFERENCE.md`. Record experimental shifts of confirmed species with solvent, multiplicities/couplings where available, and source experiment for quick future comparison.
- Keep supported or tentative conclusions clearly labeled. Keep detailed analysis in the individual reaction folder.
- For Signals Notebook retrieval, use the shared `SignalsAPI` Python package described in `Scripts/SignalsAPI/README.md`. Use `NOTES` by default for experiment/NMR analysis, `INSPECT` for a metadata inventory, and `FULL` when original attachments are needed. Save analysis snapshots alongside the reaction's analysis files and check the manifest's retrieval status before using them.
- Use documented corrections over superseded descriptions. Flag unresolved conflicts and check linked evidence before claiming to have inspected it.
- When conclusions change, record the new evidence, identify what was superseded, and retain existing unknown-label mappings.

## 4. Data and sample history

- Preserve original spectra and metadata. Save processed data and reports in their corresponding experiment folders.
- Retain filenames as identifiers and document sample identities. Repeat acquisitions of one tube are not independent experimental replicates.
- Establish what each tube represents from the user's experimental notes or by asking: crude, fraction, extraction stage, aliquot, etc. Record relevant preparation, acid/base treatment, and storage or irradiation history that are not in experimental notes.
- Exclude withdrawn or incorrectly sampled datasets while retaining the reason.

## 5. Spectrum processing, reusable scripts, and validation

- Reuse shared processing and analysis scripts wherever suitable instead of writing a new program for every reaction. Check support for the acquisition type and whether the input is raw or already processed.
- Keep general operations in shared scripts and reaction-specific settings and assignments in `Analysis/CL-XXX/`. These scripts may later become a common library; that development is a separate task.
- Check axes, units, referencing, phase, and baseline. Save applied settings and inspect spectra before trusting automated peak lists, integrals, or fits.
- Choose settings for the actual acquisition; do not copy numerical corrections from another dataset without checking applicability.
- Preserve access to data before consequential corrections. If a processing choice could change the conclusion, compare reasonable alternatives and report the effect.
- Document dependencies and working commands. After code changes, run relevant checks and inspect representative figures and numerical outputs; report what passed or could not be checked.
- Validate reusable tools against a well-understood reference and a realistic difficult mixture. A successful script run does not establish a correct chemical assignment.

## 6. Assignment and confidence

Use the existing confidence language:

- **Confirmed observation/reference:** a measured feature/correlation, or established reference identity; specify what is confirmed.
- **Supported:** several matching features support the assignment, with remaining limitations stated.
- **Tentative:** a plausible structure with important evidence or connections missing.
- **Unidentified:** a reproducible signal or pattern without a defensible identity.

- Evaluate complete patterns: shifts, multiplicities, shared couplings, proton counts, symmetry, and available 2D correlations.
- Separate observations, fragments, complete structures, and proposed formation pathways. Check solvents, standards, satellites, known impurities, and artifacts before proposing an identity.
- Explain both supporting and conflicting evidence.
- Consider meaningful alternatives and identify what would distinguish them. State alternative assignments when confidence is low.

## 7. Unknowns and sample comparisons

- Retain stable unknown labels. Merge labels only with supporting evidence.
- Use previous experiments of the same or similar reactions to guide candidate identification and recognize recurring species. Prioritize unknowns that recur across experiments, occur in substantial amounts, help distinguish structures or improve reaction/isolation yields.
- Isolated, uninformative features below roughly 1% of a suitable main non-solvent component reference may be left uninvestigated and unlabeled in spectra. Use approximate integrated areas, with proton-count correction where known.
- Check solvent, treatment, acquisition conditions, and normalization before comparing samples. Similar shifts across reactions do not establish a shared identity.

## 8. Quantification when relevant

- Use integrated areas with appropriate proton counts. Check numbers and units, and state missing inputs or assumptions that materially affect the result.
- Explicitly disclose any significant baseline/background contribution or overlapping peak excluded or subtracted during integration. Identify the affected region and how it was handled, including a graph of fitted separation when used.

## 9. References and reporting

- Prefer primary papers or patents and verify the compound and solvent. Give the source link, compound identifier, and exact page/section or spectrum number in the main text or named supporting information (SI).
- Lead with the conclusion. For substantial analyses, include annotated spectra and a compact assignment table; make normalization and plotting scales clear.
- Begin substantial reports with an executive summary, followed by clearly titled, detailed sections and a contents list so the reader can choose the level of detail.
- Always include processed, labeled spectra on one continuous chemical-shift axis, cropping empty outer margins only; do not use segmented or broken-axis views. Normalize peak height to the largest suitable non-solvent peak and name the reference peak and value. Retain the complete processed data and explicitly mark any vertical clipping.
- Suggest practical follow-ups that would distinguish the remaining possibilities.

## 10. Independent review

- Use a subagent to challenge difficult or consequential assignments independently. Ask it to check contradictions and alternative structures. Resolve disagreements using the evidence and report material uncertainty.
