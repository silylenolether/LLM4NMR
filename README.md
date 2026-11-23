# LLM4NMR

LLM-assisted analysis of reaction NMR spectra to identify and quantify products,
starting materials, side products, and unknown components. The workflow combines
experimental records, reproducible spectrum processing, and chemical interpretation
to guide isolation and follow-up experiments.

## Run from a fresh checkout

On Windows, install 64-bit Python 3.12 and open PowerShell in the repository
root. The setup script creates `.venv` and downloads the pinned packages from
the Python package index. Supply the path to your Python 3.12 executable, for
example `.\Scripts\setup_nmr.ps1 -Python 'C:\path\to\Python312\python.exe'`.
If `python` already runs Python 3.12, use the following commands.

```powershell
.\Scripts\setup_nmr.ps1 -Python python
.\.venv\Scripts\nmr.exe --help
.\.venv\Scripts\python.exe -m pytest -q
```

To open the viewer on a graphical desktop, run `.\.venv\Scripts\nmr.exe view`
for a generated example or pass the path to a processed `.npz` spectrum.
The portable tests generate their inputs. Some older instrument checks run
only when their original acquisitions and reference arrays are present.

To draw molecular structures for a report, add `-Reports` to the setup
command. This installs the optional RDKit package in the same environment.
Live notebook retrieval requires network access, access to the configured
Stanford Signals tenant, and an API key. Local NMR processing accepts
user-supplied acquisitions. [Signals setup and authentication](Scripts/SignalsAPI/README.md)

## Functionality

- Process JEOL ¹H data and supported COSY, multiplicity-edited HSQC, and HMBC
  acquisitions with saved settings and acquisition metadata.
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
| `Docs/nmrtoolkit/` | Processing guides, mathematical references, and instructions for running the portable tests. |
| [Report template](Analysis/report_template.md) | Shared starting point for an experiment report. |
| `RawSpectra/` | Original spectra and acquisition metadata. |
| `Resources/` | Local reference materials (inventories, vendor datasheets, collaborator reports, and pulse-sequence files). |
| `Analysis/CL-XXX/` | Reaction-specific settings, Signals Notebook snapshots, scripts, processed data, figures, and reports. |
| `Analysis/Toolkit/` | Local toolkit validation reports, figures, recipes, and reproducibility scripts (e.g., HSQC and local fitting). |
| `Analysis/Archive/` | Archived notes, superseded drafts, and historical studies (including pre-Signals `ExperimentNotes/`). |
| `NMR_REFERENCE.md` | Shared experimental assignments and conclusions. |
| `AGENTS.md` | Analysis, validation, and reporting conventions. |

Git tracks the shared tools, tests, configuration, and documentation. Research
data, local resources, reaction analyses, and the shared NMR reference remain local.

See the [NMR toolkit](Scripts/nmrtoolkit/README.md) and
[Signals client](Scripts/SignalsAPI/README.md) documentation for usage and details.
