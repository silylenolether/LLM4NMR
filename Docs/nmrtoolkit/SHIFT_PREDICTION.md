# Predict NMR shifts from a structure

The agent supplies one isomeric SMILES string or a single-molecule MOL/SDF file. MOL/SDF inputs are standardized through isomeric SMILES into `structure.sdf`, re-indexing atoms from zero (including explicit H) and regenerating 3D geometries. Preserve the proposed formal charge and specify every stereocenter and *E/Z* alkene geometry explicitly whenever two or more stereogenic elements or any *E/Z* double bond exist (predict candidate isomers separately); a single unassigned tetrahedral center uses one representative enantiomer.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit predict --smiles 'CCOC(=O)C' --engines csp5 cascade magnet --solvent cdcl3 --conformers 5 --temperature-k 298.15 --correlations --no-plot --out .\Analysis\CL-XXX\predictions\ethyl-acetate
```

## Agent controls

All three adapters select CPU inference. On this Windows checkout CSP5, CASCADE-2.0 and MagNET have run with real weights. The machine-learning models perform the forward calculations locally. Common solvent spellings (`cdcl3`/`chcl3`/`chloroform`, `meod`/`cd3od`, `dcm`/`cd2cl2`, `mecn`/`cd3cn`, `dmso`/`dmso-d6`, `thf`/`thf-d8`, `h2o`/`d2o`, `dmf`/`dmf-d7`) are normalized automatically. When multiple engines are requested, any engine outside its element, charge, or solvent scope is marked `skipped` in `run.json` while eligible engines still run.

| Engine | `--conformers` (toolkit default 5) | `--temperature-k` | Scope and behavior |
|---|---|---|---|
| `csp5` | Requests that many starting geometries from CSP5. | Reweights retained conformers, default 298.15 K. | Closed-shell neutral or charged H/C/N/O/F/Si/P/S/Cl/Br/I structures. Returns both ¹H and ¹³C when present. Reports `solvent_key` (supports `mixed` for `a/b` pairs) and warns when using the generic condition. Seed 42. |
| `cascade` | Embeds, minimizes and deduplicates MMFF94 geometries. Averages carbon shifts over the retained ensemble. | Reweights retained conformers, default 298.15 K. | ¹³C for net-neutral H/C/N/O/F/Si/P/S/Cl/Br/I organics with at least one C. Solvent is recorded as requested; uses gas-phase MMFF94 conformer energies and has no solvent input. Seed 50268. |
| `magnet` | Embeds that many RDKit geometries, MMFF94-minimizes them, and relaxes the distinct minima within 5 kcal/mol with the AIMNet2 neural-network potential (no DFT). Geometries whose connectivity or specified stereo changes are dropped. Distinct relaxed minima within 2 kcal/mol go to MagNET, so `--conformers` caps the MagNET work. | Boltzmann weights from gas-phase AIMNet2 energies, default 298.15 K. | Net-neutral H/C/N/O/F/Cl/S structures only (no Si, P, Br, or I). MagNET-Zero/PCM gives ¹H/¹³C shifts for 12 calibrated solvents (`cdcl3`, `cd2cl2`, `c6d6`, `cd3cn`, `cd3od`, `d2o`, `acetone-d6`, `dmso-d6`, `thf-d8`, `toluene-d8`, `chlorobenzene-d5`, `trifluoroethanol-d3`). `prediction.json` lists each conformer's relative energy and weight and gives `conformer_sd_ppm` per atom. A small ensemble still leaves symmetry-equivalent atoms slightly unequal, and gas-phase weights can favour one folded conformer of a flexible chain (88% in the CL-000 ketal dimer, leaving its OCH₂ pair split 3.62/2.97); average such sites as described below. Seed 42. |

**Wall time and choosing `--conformers`:** On CPU at `--conformers 5` for a typical 20–35-atom molecule, expect roughly 5–10 s for `csp5` and 20–25 s for `cascade`. For `magnet`, AIMNet2 relaxation takes 0.5–6 s per conformer, but MagNET's multi-pass shielding takes 30–40 s per conformer that falls inside the 2 kcal/mol window, so a candidate needs about 0.5–3 min. Use 1–3 conformers for rigid rings, the default 5 for ordinary intermediates, and 10–20 for flexible chains such as open hydroxyketones, β-diketones, or TBS-protected arms; the MagNET cost grows with the conformers that survive the window. Screen broader candidate sets with `csp5` (and `cascade` when indirect ¹³C comparison matters), then run `magnet` selectively on top neutral H/C/N/O/F/Cl/S candidates.

**Several candidates:** `--batch candidates.csv` (columns `name` and `smiles` or `structure`, optional `layout`; relative paths resolve from the CSV folder) runs each engine's interpreter once for the whole list, so libraries and weights load once. Each candidate gets `<out>/<name>/` with the same files as a single run, and `<out>/batch.json` summarizes status per candidate and engine. An invalid or out-of-scope candidate is recorded there without stopping the others. Four candidates through all three engines took about 2 min on this workstation (CSP5 ~2.4 s and CASCADE ~8 s per molecule in a batch, versus ~5 s and ~14 s alone; MagNET's per-conformer shielding cost is unchanged by batching). CSP5 and CASCADE give identical values in batch and single runs. MagNET's passes use random edge frames, so repeat runs differ by up to about 0.02 ppm.

Temperature affects only ensemble populations. When a single conformer survives, the predicted shifts are unchanged by its weighting temperature. Seeds, nuclei, device and model weights are fixed in these adapters. The command also accepts `--structure candidate.sdf`, `--out`, and an optional `--<engine>-python` pointing to a prepared interpreter.

## Where the engines live

The project Python runs the small adapters in `Scripts/nmrtoolkit/`. Each adapter launches another Python interpreter that has the dependencies and trained model for that engine. On a fresh checkout, first install the standard toolkit with RDKit (`-Reports` in the Windows setup), then run these commands once with `uv` on PATH.

```powershell
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_csp5.py
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_cascade.py
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_magnet.py
```

All paths in this table are relative to `Scripts/shift_engines/local/`, the Git-ignored folder for predictor installations and setup caches (`cache/`).

| Engine | Installation location | What setup installs |
|---|---|---|
| CSP5 0.3.2 | `csp5/csp5-0.3.2/src/csp5/`, weights in `models/` | Original Python prediction source and bundled weights from the verified PyPI archive, plus CPU PyTorch. Linux and macOS wheels are available upstream. |
| CASCADE-2.0 | `cascade/share/cascade2/` | Pinned upstream network, preprocessor and trained carbon weights plus TensorFlow. Its Python 3.10 runtime is in `runtimes/cascade/python/`. |
| MagNET 0.2.1 | `magnet/Lib/site-packages/magnet/`, weights in `magnet/share/magnet/` | Published `magnet-nmr` package, six MagNET shift checkpoints, the AIMNet2 geometry model and CPU dependencies. AIMNet2 predicts forces using a neural network. |

## Files the agent reads

Use a fresh `--out` directory for each run. Start with `run.json` for status, elapsed time and warnings. Read `shifts.csv` for per-atom predictions and `positions.csv` for display centers, with H on each rapidly rotating methyl group averaged. The optional `sticks.png` shows positions with equal-height marks. `structure_shifts.png` draws the structure once per engine, each heavy atom labelled δH over (δC) (CH₃ averaged, two different H as `a/b`, OH/NH on the heteroatom). Use `--no-plot` to omit both images.

The drawing comes from `nmrtoolkit.structure_figure.draw_shift_structures`, which depends only on the structure (canonical atom order, CoordGen layout), so one compound gives the same orientation whatever SMILES was typed. Report figures with measured shifts should call the same function with an `Chem.AddHs(Chem.MolFromSmiles(smiles))` molecule and `{atom_index: ppm}` panels, so measured and predicted panels match. To follow an existing figure's orientation instead, pass `--layout file.mol` (or a 2D `--structure` MOL/SDF); a mismatched layout falls back to the default with a warning.

Every predicted shift is tied to an atom index in `structure.sdf`. The tool does not read spectra, so matching predicted atoms to measured peaks is the agent's step.

**Equivalent atoms are the agent's job.** The tool averages only the H on each CH₃/CH₄ and otherwise reports every atom separately (the HSQC/HMBC tables and the structure drawing follow the same rule). Before comparing with a spectrum, decide which atoms give one signal and average their predicted shifts yourself:
- average homotopic and enantiotopic atoms (symmetry-related ring CH, the two ortho or meta H of a freely rotating aryl, both CH₂ H in an achiral environment, chair-flipping ring H);
- keep diastereotopic atoms separate (CH₂ H or isopropyl methyls in a molecule with a stereocentre, ring H cis or trans to a substituent, alkene =CH₂) and slow-exchange sites separate (amide N-substituents such as DMF's two N-methyls, rotamers, atropisomers).

Conformer ensembles average each atom index over conformers, but each embedding places a diastereotopic pair independently, so one index sits pro-*R* in some conformers and pro-*S* in others. Predicted splittings within diastereotopic pairs are therefore blended toward the pair mean and smaller than in reality; use the pair's mean with more confidence than its split. Both CSV files carry `uncertainty_ppm` and `confidence` when the engine provides them:

| Engine | `uncertainty_ppm` | `confidence` |
|---|---|---|
| `csp5` | 1.96 × the Gaussian-equivalent SD of the calibrated CSP5q quantile model (adds about 0.5 s). Its quantiles have long, mostly upper tails, so `prediction.json` also gives `interval_95_ppm` (2.5–97.5%), which is wider and asymmetric. | — |
| `cascade` | 95% half-width (1.96σ) of the GPR prediction for the dominant conformer. Conformer spread is in `prediction.json` as `conformer_sd_ppm`. | `high`/`moderate`/`low` from the upstream half-width thresholds. |
| `magnet` | — | — |

Both `uncertainty_ppm` columns use the same 95% (1.96σ) convention. Grouped positions keep the widest uncertainty and lowest confidence of their members. Treat disagreement between engines as a further uncertainty signal.

`--correlations` adds `hsqc.csv` (one-bond H–C pairs) and `hmbc.csv` (two- and three-bond pairs, `bonds` column) for each engine that predicts ¹³C, built from bond-graph distances. Each row gives the H atoms (methyl H grouped), their attachment (`h_attached_to`, which flags OH/NH), the carbon atom and `c_type` (C/CH/CH₂/CH₃; CH₂ carries the opposite edited-HSQC phase), shifts and uncertainties. CASCADE rows have no ¹H shift. Each CH₂ gives one HSQC row per H. `run.json` records the row counts under `correlation_rows`, and a table with no pairs is not written. HMBC rows list every two- and three-bond path; real intensities vary with *J*, and four-bond or W-coupling peaks are absent from the table.

Use a predicted match as supporting evidence alongside measured couplings and 2D correlations. Predicted OH/NH shifts depend on concentration, water and hydrogen bonding. Predict tautomers and protonation states (for example lactam/lactim or NH positions) as separate candidates.

Each successful engine writes one `<engine>/prediction.json`. MagNET coordinates are in its JSON in ångströms. Engine scratch files are temporary. A failed worker records its diagnostic in its own subfolder, and completed sibling results remain available. Setup downloads and reusable model weights are kept separately from prediction results. [Method papers and repositories](../../README.md#predict-shifts-from-a-proposed-structure)
