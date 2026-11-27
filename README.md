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

Add `-Reports` to `setup_nmr.ps1` to install RDKit in `.venv`, which is
required both for report structure figures and for `nmrtoolkit predict`
structure standardization (even with `--no-plot`). Live notebook retrieval
requires network access, access to the configured Stanford Signals tenant, and
an API key. Local NMR processing accepts user-supplied acquisitions.
[Signals setup and authentication](Scripts/SignalsAPI/README.md)

## Predict shifts from a proposed structure

Each `nmrtoolkit predict` call runs one local CPU predictor (`csp5`, `cascade`,
or `magnet`) in its isolated environment under `Scripts/shift_engines/local/<engine>/`
(installed once via `Scripts/shift_engines/setup_<engine>.py`). Submit engines
separately so fast `csp5` results are available while slower calculations run;
skip `magnet` in routine workflows unless specifically required.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit predict --smiles 'CCOC(=O)C' --engine csp5 --correlations --out .\Analysis\CL-XXX\predictions\ethyl-acetate-csp5
```

| Engine | Output | Method reference and implementation |
|---|---|---|
| CSP5 | Solvent-aware ¹H and ¹³C shifts | [Rowlands et al., Digital Discovery](https://doi.org/10.1039/D6DD00524A) · [package](https://pypi.org/project/csp5/0.3.2/) |
| CASCADE-2.0 | ¹³C shifts for neutral organic molecules | [Bhadauria et al., preprint](https://doi.org/10.26434/chemrxiv-2025-r8m9m) · [code and weights](https://github.com/asbhd/CASCADE-2.0) |
| MagNET | ¹H/¹³C shifts over gas-phase AIMNet2-relaxed conformers (optional) | [Adams et al., preprint](https://doi.org/10.26434/chemrxiv.15005989/v1) · [code and weights](https://github.com/ekwan/MagNET) |

Default conformer count is 10 (`--conformers`), weighted at 298.15 K (`--temperature-k`).
Each run writes `structure.sdf`, atom-indexed shifts and uncertainties, and a
shift-labelled 2D structure (`structure_shifts.png`; omit with `--no-plot`);
`--correlations` adds predicted HSQC/HMBC tables and `--batch candidates.csv`
loads the engine once across many candidates. [Setup, controls, and output guide](Docs/nmrtoolkit/SHIFT_PREDICTION.md)

## Functionality

- Process JEOL ¹H data and supported COSY, multiplicity-edited HSQC, and HMBC
  acquisitions with saved settings and acquisition metadata.
- Measure peak positions, integrals, multiplets, fitted overlaps, and 2D
  correlations. Calibrate qNMR amounts against a recorded internal-standard dose.
- Predict ¹H/¹³C chemical shifts, 2D H–C pair tables, and shift-labelled 2D
  structures for candidate molecules.
- Inspect spectra in an interactive viewer and generate annotated figures,
  overlays, and measurement outputs.
- Retrieve Signals Notebook records and attachments into traceable local snapshots.
- Combine spectral evidence and sample history in reaction reports with explicit
  assignment confidence and a shared reference of established species.

## Structure

| Location | Purpose |
| --- | --- |
| `Scripts/nmrtoolkit/` | Processing, measurements, shift-prediction adapters, plotting, viewer, and CLI. |
| `Scripts/shift_engines/` | One-time installers for isolated local CSP5, CASCADE-2.0, and MagNET environments. |
| `Scripts/SignalsAPI/` | Signals Notebook retrieval and snapshot handling. |
| `Scripts/nmrtoolkit_tests/`, `Scripts/SignalsAPI/tests/` | Automated checks. |
| `Docs/nmrtoolkit/` | Processing guides, shift-prediction guide, mathematical references, and test instructions. |
| [Report template](Analysis/report_template.md) | Shared starting point for an experiment report. |
| `RawSpectra/` | Original spectra and acquisition metadata. |
| `Resources/` | Local reference materials (inventories, vendor datasheets, collaborator reports, and pulse-sequence files). |
| `Analysis/CL-XXX/` | Reaction-specific settings, Signals Notebook snapshots, scripts, processed data, figures, and reports. |
| `Analysis/Toolkit/` | Local toolkit validation reports, figures, recipes, and reproducibility scripts (e.g., HSQC and local fitting). |
| `Analysis/Archive/` | Archived notes, superseded drafts, and historical studies (including pre-Signals `ExperimentNotes/`). |
| `NMR_REFERENCE.md` | Shared experimental assignments and conclusions. |
| `AGENTS.md` | Analysis, validation, and reporting conventions. |

Git tracks the shared tools, tests, configuration, and documentation. Research
data, local resources, reaction analyses, the shared NMR reference, and the agent
instructions (`AGENTS.md`) remain local.

See the [NMR toolkit](Scripts/nmrtoolkit/README.md) and
[Signals client](Scripts/SignalsAPI/README.md) documentation for usage and details.
