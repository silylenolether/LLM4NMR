# Predict NMR shifts from a structure

Supply one isomeric SMILES string, a single-molecule `.mol`/`.sdf` file, or `--batch candidates.csv`. Inputs are standardized through canonical isomeric SMILES into `structure.sdf`, which stores 2D depiction coordinates with explicit H indexed from zero; each engine embeds its own 3D conformers from the canonical SMILES. Preserve formal charges and specify every stereocenter and *E/Z* double bond when diastereomers exist (predict isomers separately); single unassigned stereocenters and symmetric cages resolve automatically.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit predict --smiles 'CCOC(=O)C' --engine csp5 --solvent cdcl3 --correlations --out .\Analysis\CL-XXX\predictions\ethyl-acetate-csp5
```

## Workflow and controls

- **Submit one engine per call (`--engine csp5`, `cascade`, or `magnet`, default `csp5`).** Each engine runs in its own isolated Python environment, so combining engines shares no model-loading work and blocks fast outputs behind slower ones. Run `csp5` first and submit `cascade` in a separate call when an independent ¹³C check is useful, inspecting `csp5` results while `cascade` runs.
- **Skip `magnet` in the general workflow unless specifically required.** MagNET weights conformers by gas-phase AIMNet2 energies without solvent-included conformer relaxation/weighting (which can over-weight folded gas-phase conformers in flexible polar molecules) and costs ~30–40 s per retained conformer on CPU. Reserve it for targeted checks on rigid neutral H/C/N/O/F/Cl/S candidates.
- **Evaluate `--conformers` (default 10) per species.** Choose a count suited to the candidate: 1–3 for rigid rings/aromatics, 10 for typical intermediates, and 20+ for flexible chains, macrocycles, or multi-rotor arms where conformational sampling affects Boltzmann populations (`--temperature-k`, default 298.15 K).
- **Batch candidates (`--batch candidates.csv`).** Columns: `name` and `smiles` or `structure` (optional `layout`; paths relative to the CSV). The selected engine loads its interpreter and weights once across the batch, writing `<out>/<name>/` per candidate and `<out>/batch.json`. Out-of-scope candidates are marked `skipped` without stopping eligible ones; worker failures log to `<out>/_workers/<engine>/error.log` (`<out>/error.log` for single runs).
- **Interpreter and deadline.** `--engine-python PATH` overrides the selected engine's Python. Each worker call has a wall-clock deadline (`--worker-timeout-seconds`; default 300 s plus structures × conformers × 30 s for `csp5`/`cascade` or 180 s for `magnet`). On expiry the worker is killed, every submitted candidate is marked failed, and `error.log` records the deadline and workload. The structure preflight in the main process runs before this deadline starts. The deadline kills the interpreter it launched; with a custom `--engine-python` launcher that starts its own child process, reporting waits until that child closes its inherited output streams.

Common solvent aliases (`cdcl3`/`chcl3`/`chloroform`, `meod`/`cd3od`, `dcm`/`cd2cl2`, `mecn`/`cd3cn`, `dmso`/`dmso-d6`, `thf`/`thf-d8`, `h2o`/`d2o`, `dmf`/`dmf-d7`) normalize automatically.

| Engine | Conformer handling (`--conformers`, default 10) | Scope and behavior |
|---|---|---|
| `csp5` | Up to *N* ETKDGv3 starts (no pre-minimization RMS pruning so polar-H rotamers survive), converged in MMFF94/UFF (`maxIters=2000`), symmetry-deduplicated at 0.20 Å / 0.10 kcal/mol (carbon-H stripped, proper rotations), and Boltzmann-weighted within 8 kcal/mol of the minimum (`csp5.predict_mols`). ~3–6 s/molecule (~1.5 s batched). | Closed-shell neutral or charged H/C/N/O/F/Si/P/S/Cl/Br/I structures; MMFF94 with UFF fallback. Predicts ¹H and ¹³C. Supports `a/b` mixed solvents (`solvent_key`) and warns when falling back to generic solvent. Seed 42. |
| `cascade` | ETKDGv3 + MMFF94 (`maxIters=1000`), symmetry-deduplicated at 0.20 Å / 0.10 kcal/mol, Boltzmann-weighted. ~20–25 s/molecule (~8 s batched). | ¹³C only for net-neutral H/C/N/O/F/Si/P/S/Cl/Br/I structures with MMFF94 parameters and ≥1 C. Gas-phase MMFF94 energies; no solvent model. Seed 50268. |
| `magnet` | Symmetry-deduplicated MMFF94 minima within 5 kcal/mol relaxed with AIMNet2 (ASE BFGS, ≤250 steps to 0.015 eV/Å; connectivity/stereo changes dropped); symmetry-distinct minima within 2 kcal/mol run through MagNET (~30–40 s per retained conformer; ±0.02 ppm edge-frame variance). | Optional check for net-neutral H/C/N/O/F/Cl/S structures with MMFF94 parameters in 12 calibrated solvents (`cdcl3`, `cd2cl2`, `c6d6`, `cd3cn`, `cd3od`, `d2o`, `acetone-d6`, `dmso-d6`, `thf-d8`, `toluene-d8`, `chlorobenzene-d5`, `trifluoroethanol-d3`). Gas-phase AIMNet2 weights. Seed 42. |

## Setup (once per checkout)

Install the main toolkit with RDKit (`.\Scripts\setup_nmr.ps1 -Python python -Reports`), then install the needed engine environments under `Scripts/shift_engines/local/` (with `uv` on PATH):

```powershell
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_csp5.py
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_cascade.py
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_magnet.py
```

| Engine | Local path (`Scripts/shift_engines/local/`) | Installed runtime |
|---|---|---|
| CSP5 0.3.2 | `csp5/` (`csp5-0.3.2/src/csp5/`) | Verified PyPI source/weights + CPU PyTorch (Python 3.12). |
| CASCADE-2.0 | `cascade/share/cascade2/`, `runtimes/cascade/` | Pinned Exp22K-FF-GPR graph model/weights + TensorFlow (Python 3.10). |
| MagNET 0.2.1 | `magnet/`, `magnet/share/magnet/` | `magnet-nmr`, six Zero/PCM checkpoints, AIMNet2 weight + CPU PyTorch (Python 3.12). |

## Outputs, equivalence averaging, and figures

Use a fresh `--out` directory per call:
- `run.json` and `<engine>/prediction.json`: status, warnings, `ensemble` (`conformer_id`, `relative_energy_kcal_mol`, `weight`), and per-atom `conformer_shifts_ppm`.
- `shifts.csv` and `positions.csv`: per-atom shifts (`atom_index` matching `structure.sdf`), `conformer_sd_ppm`, `uncertainty_ppm`, and `confidence`. `positions.csv` averages only protons on the same CH₃/CH₄ carbon.
- `structure_shifts.png` (omit with `--no-plot`): 2D structure labelled `δH` over `(δC)` via `nmrtoolkit.structure_figure.draw_shift_structures` (CH₃ averaged, distinct H joined high-to-low as `2.71/2.69`, OH/NH on the heteroatom).
- `hsqc.csv` and `hmbc.csv` (with `--correlations`): shortest-path 1-bond and 2–3-bond H–C contacts (`bonds`, `c_type`). ¹³C-only engines (`cascade`) emit one blank-¹H row per attached heavy atom (CH₂/NH₂ grouped) rather than duplicate per-proton rows.

**Manually check equivalent-site averaging for every species.** Because the toolkit averages only CH₃/CH₄ protons, symmetry-equivalent carbons and non-methyl protons (such as *t*-Bu methyls, −SiMe₂−, (TBS)₂O, symmetric rings/chains, and freely rotating phenyl *ortho*/*meta* pairs) appear with slightly unequal per-atom shifts across a finite conformer ensemble. Before comparing with measured spectra or plotting summary figures:
- Manually identify and average homotopic/enantiotopic sites and rapidly exchanging groups for each candidate; `Chem.CanonicalRankAtoms(mol, breakTies=False)` on the `structure.sdf` molecule can be used as a topological symmetry reference, supplemented by chemical judgment for dynamic exchange.
- Keep diastereotopic sites (CH₂ or isopropyl groups near stereocenters, ring *cis*/*trans* faces, =CH₂) and slow-exchange sites (hindered amide N-substituents such as DMF, rotamers) separate. Before inference, `csp5` and `magnet` order the two H atoms of each tetrahedral CH₂ by signed 3D volume using a fixed order of its heavy neighbors, preserving local site identity across conformers with distinguishable neighbor paths; absolute pro-*R*/pro-*S* labels and symmetry-tied ring faces (such as the C4 protons *cis*/*trans* to methyl in methylcyclohexane) require separate stereochemical assignment, and `conformer_sd_ppm` / `conformer_shifts_ppm` in `prediction.json` should still be checked for vinylic =CH₂, isopropyl/multi-atom groups, hindered rotamers, or unresolved ring faces.

**Shared report figures (`draw_shift_structures`).** Load `structure.sdf` with `Chem.SDMolSupplier(..., removeHs=False)` rather than reparsing the input SMILES so measured and predicted panels share exact atom indices and canonical CoordGen orientation. `shift_labels` and `draw_shift_structures` accept floats or strings such as `"3.85?"` and `"104.0?"` for inline tentative markers, and support Unicode subscripts (CDCl₃, (TBS)₂O) in panel titles. Optional `--layout file.mol` (or batch `layout` column) aligns the drawing to a full-graph 2D template.

| Engine | `uncertainty_ppm` | `confidence` |
|---|---|---|
| `csp5` | 1.96 × `shift_std_ppm` from `CSP5q`, a Gaussian-equivalent core half-width; calibrated asymmetric 2.5–97.5% bounds are in `prediction.json` as `interval_95_ppm`. | — |
| `cascade` | Dominant-conformer GPR 1.96σ half-width (`conformer_sd_ppm` gives ensemble spread separately). | `high` / `moderate` / `low` (`low` is common even on ordinary aliphatics). |
| `magnet` | — | — |

Treat inter-engine differences and conformer spread alongside measured couplings and 2D correlations; predict exchangeable tautomers or protonation states as separate candidates. [Method references](../../README.md#predict-shifts-from-a-proposed-structure)
