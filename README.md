# LLM4NMR

LLM-assisted analysis of reaction NMR spectra to identify and quantify products,
starting materials, side products, and unknown components. The workflow combines
experimental records, reproducible spectrum processing, and chemical interpretation
to guide isolation and follow-up experiments.

## Functionality

- Process JEOL ¹H data and supported COSY, HSQC, and HMBC acquisitions with saved
  settings and acquisition metadata.
- Measure peak positions, integrals, multiplets, fitted overlaps, and 2D
  correlations. Calibrate qNMR amounts against a recorded internal-standard dose.
- Inspect spectra in an interactive viewer and generate annotated figures,
  overlays, and measurement outputs.
- Retrieve Signals Notebook records and attachments into traceable local snapshots.
- Combine spectral evidence and sample history in reaction reports with explicit
  assignment confidence and a shared reference of established species.

## Structure

| Location | Purpose |
| --- | --- |
| `Scripts/nmrtoolkit/` | Processing, measurements, plotting, viewer, and command-line tools. |
| `Scripts/SignalsAPI/` | Signals Notebook retrieval and snapshot handling. |
| `Scripts/nmrtoolkit_tests/`, `Scripts/SignalsAPI/tests/` | Automated checks. |
| `RawSpectra/` | Original spectra and acquisition metadata. |
| `ExperimentNotes/` | Experimental records. |
| `Analysis/CL-XXX/` | Reaction-specific settings, scripts, processed data, figures, and reports. |
| `NMR_REFERENCE.md` | Shared experimental assignments and conclusions. |
| `AGENTS.md` | Analysis, validation, and reporting conventions. |

Git tracks the shared tools, tests, configuration, and documentation. Research
data, experiment notes, reaction analyses, and the shared NMR reference remain local.

See the [NMR toolkit](Scripts/nmrtoolkit/README.md) and
[Signals client](Scripts/SignalsAPI/README.md) documentation for usage and details.
