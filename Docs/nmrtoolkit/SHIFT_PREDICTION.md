# Predict NMR shifts from a structure

The agent supplies one isomeric SMILES string or a single-molecule MOL/SDF file. Atomic indices in the output refer to `structure.sdf`, starting at zero and including explicit H. Preserve stereochemistry and the proposed charge when preparing a structure.

```powershell
.\.venv\Scripts\python.exe -m nmrtoolkit predict --smiles 'CCOC(=O)C' --engines csp5 cascade magnet --solvent cdcl3 --conformers 5 --temperature-k 298.15 --no-plot --out .\predictions\ethyl-acetate
```

## Agent controls

All four adapters select CPU inference. On this Windows checkout CSP5, CASCADE-2.0 and MagNET have run with real weights. FullSSPrUCe requires a separately prepared environment. The machine-learning models perform the forward calculations locally.

| Engine | `--conformers` (toolkit default 1) | `--temperature-k` | Other behavior |
|---|---|---|---|
| `csp5` | Requests that many starting geometries from CSP5. | Reweights retained conformers, default 298.15 K. | Returns both ¹H and ¹³C when present. Reports the solvent key and warns when it uses the generic condition. Seed 42. |
| `cascade` | Embeds, minimizes and deduplicates MMFF94 geometries. Averages carbon shifts over the retained ensemble. | Reweights retained conformers, default 298.15 K. | ¹³C for net-neutral organics. Solvent is recorded as requested. The model uses gas-phase conformer energies and has no solvent input. Seed 50268. |
| `magnet` | Screens MMFF94 starting shapes, takes the lowest, then relaxes **one** geometry with AIMNet2. | Unused. | MagNET-Zero/PCM gives ¹H/¹³C shifts for 12 calibrated solvents, including chloroform, acetonitrile, DMSO and water. Supports neutral H/C/N/O/F/Cl/S structures. Seed 42. |
| `fullsspruce` | Sets the upstream ETKDG count used to form averaged geometry features. Use 10 to match the upstream default. | Unused. | No solvent input. Outputs ¹H/¹³C shifts and uncertainties for eligible molecules up to 128 atoms including H. The coupling model covers up to 64 atoms. Reported J classes are ¹J(CH) and ²–⁴J(HH). |

Temperature affects only ensemble populations. When a single conformer survives, the predicted shifts are unchanged by its weighting temperature. Seeds, nuclei, device and model weights are fixed in these adapters. The command also accepts `--structure candidate.sdf`, `--out`, and an optional `--<engine>-python` pointing to a prepared interpreter.

## Where the engines live

The project Python runs the small adapters in `Scripts/nmrtoolkit/`. Each adapter launches another Python interpreter that has the dependencies and trained model for that engine. On a fresh checkout, first install the standard toolkit with RDKit (`-Reports` in the Windows setup), then run these commands once with `uv` on PATH.

```powershell
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_csp5.py
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_cascade.py
.\.venv\Scripts\python.exe .\Scripts\shift_engines\setup_magnet.py
```

All paths in this table are relative to `Scripts/shift_engines/local/`, the Git-ignored folder for predictor installations.

| Engine | Installation location | What setup installs |
|---|---|---|
| CSP5 0.3.2 | `csp5/csp5-0.3.2/src/csp5/`, weights in `models/` | Original Python prediction source and bundled weights from the verified PyPI archive, plus CPU PyTorch. Linux and macOS wheels are available upstream. |
| CASCADE-2.0 | `cascade/share/cascade2/` | Pinned upstream network, preprocessor and trained carbon weights plus TensorFlow. Its Python 3.10 runtime is in `runtimes/cascade/python/`. |
| MagNET 0.2.1 | `magnet/Lib/site-packages/magnet/`, weights in `magnet/share/magnet/` | Published `magnet-nmr` package, six MagNET shift checkpoints, the AIMNet2 geometry model and CPU dependencies. AIMNet2 predicts forces using a neural network. |
| FullSSPrUCe (optional) | `fullsspruce/` (or a configured Conda environment), package in `site-packages/fullsspruce/`, weights in `default_predict_models/` | The upstream package supplies its own checkpoints. Its tinygraph dependency requires a compatible C++ compiler. Live inference was unavailable on this Windows workstation. |

To use FullSSPrUCe on a compatible Linux host, build the authors' environment there, alongside the toolkit. These commands use the checkout as the working directory and place source and dependencies in dedicated folders.

```sh
local_dir="$PWD/Scripts/shift_engines/local"
mkdir -p "$local_dir/runtimes"
git clone https://github.com/thejonaslab/fullsspruce-public "$local_dir/runtimes/fullsspruce-src"
git -C "$local_dir/runtimes/fullsspruce-src" checkout de4fcad693eccca469b12e3505d8c3d8fe2458d5
conda env create --prefix "$local_dir/fullsspruce" --file "$local_dir/runtimes/fullsspruce-src/environment.yml"
conda activate "$local_dir/fullsspruce"
(cd "$local_dir/runtimes/fullsspruce-src" && python setup.py install)
```

Use a PyTorch version compatible with the upstream whole-model checkpoints (before 2.6). Launch `nmrtoolkit predict` from the normal toolkit environment. It discovers the engine environments by name. Use `--fullsspruce-python` for an existing installation at a different location on the same host. [Upstream instructions](https://github.com/thejonaslab/fullsspruce-public/tree/de4fcad693eccca469b12e3505d8c3d8fe2458d5)

## Files the agent reads

Use a fresh `--out` directory for each run. Start with `run.json` for status, elapsed time and warnings. Read `shifts.csv` for per-atom predictions and `positions.csv` for display centers, with H on each rapidly rotating methyl group averaged. The optional `sticks.png` shows positions with equal-height marks. Use `--no-plot` to omit the image.

Each successful engine writes one `<engine>/prediction.json`. FullSSPrUCe couplings are in its `couplings` array in Hz. MagNET coordinates are in its JSON in ångströms. Engine scratch files are temporary. A failed worker records its diagnostic in its own subfolder, and completed sibling results remain available. Setup downloads and reusable model weights are kept separately from prediction results. [Method papers and repositories](../../README.md#predict-shifts-from-a-proposed-structure)
