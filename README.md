# LLM4NMR shared tools

Reusable Python tools for NMR processing, measurement, plotting, and spectrum
viewing, plus a Signals Notebook retrieval client.

## Repository scope

Git tracks shared source code, automated tests, setup scripts, documentation,
`AGENTS.md`, and the root Python dependency/configuration files.

The local research workspace also contains files that are intentionally outside
this repository:

- `RawSpectra/`, `ExperimentNotes/`, and all of `Analysis/`, including
  reaction-specific scripts and results.
- `NMR_REFERENCE.md` and other root-level research reports.
- Saved validation runs, retrieved notebook records, downloaded API references,
  and historical organization notes under `Scripts/`.
- Credentials, the Python environment, caches, and generated spectral files.

These files remain on the local computer and need their own backup. A Git clone
contains the shared tools; it does not recreate the full research workspace.
The root `.gitignore` uses an explicit allowlist, so new root-level files and
folders remain excluded until that list is deliberately updated. Review new
files under `Scripts/` before committing, especially text/JSON exports.

## Setup

Use Python 3.12. From this repository's root in PowerShell:

```powershell
.\Scripts\setup_nmr.ps1 -Python 'C:\path\to\Python312\python.exe'
.\.venv\Scripts\python.exe -m nmrtoolkit --help
.\.venv\Scripts\python.exe -m pytest -q
```

Some decoder and command-line tests use local project spectra and skip when
those files are absent. Other tests use synthetic inputs or mocked notebook
responses. Actual Signals retrieval needs credentials configured locally; see
the client documentation below.

## Tool documentation

- [NMR toolkit](Scripts/nmrtoolkit/README.md)
- [Signals Notebook client](Scripts/SignalsAPI/README.md)

The NMR documentation includes examples from the local research workspace;
their spectra, recipes, validation outputs, and viewer states are excluded from
Git. To view your own processed spectrum, supply its path explicitly:

```powershell
.\Scripts\open_nmr_viewer.ps1 -Spectrum 'C:\path\to\spectrum.npz'
```

## Save a code checkpoint

Review and stage only the shared changes you intend to save:

```powershell
git status --short
git diff
git add Scripts .gitignore .gitattributes AGENTS.md README.md pyproject.toml requirements-lock.txt
git diff --cached --stat
git diff --cached
git commit -m "Describe the shared-tool change"
git push
```

A commit saves a local checkpoint. A push copies committed changes to the private
GitHub repository. Avoid `git add -f`: it overrides the data exclusions.
