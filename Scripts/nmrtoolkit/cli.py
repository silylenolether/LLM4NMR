"""Small command interface; every output operation creates a new destination."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import numpy as np
from ._common import known_keys
from .models import Spectrum1D, Spectrum2D
from .prediction import DEFAULT_CONFORMERS, DEFAULT_TEMPERATURE_K, ENGINES, WORKER_STARTUP_S, run_prediction
from .storage import read_json, write_json, save_spectrum, load_spectrum, versions

RECIPE_KEYS = {"source", "mode", "processing", "sample", "plot_options", "plot_regions", "annotations",
               "measurements", "correlations", "apodization", "excluded", "exclusion_reason"}
APODIZATION_KEYS = {"lb_hz", "reference_lb_hz", "reference_window", "reference_name",
                    "lock_calibration", "check_rephase", "resolution_regions", "plot_regions", "ymax"}
MODES = ("1d", "cosy", "hsqc", "hmbc")


def _settings_block(recipe, key):
    """Return ``recipe[key]`` from a processing recipe or a ``{key: ...}`` file; otherwise the file is the block."""
    if "mode" not in recipe and key not in recipe:
        return recipe
    known_keys(recipe, RECIPE_KEYS if "mode" in recipe else {key}, "recipe", required={key})
    return recipe[key]


def _new_directory(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def _csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _savefig(fig, path):
    import matplotlib.pyplot as plt
    if Path(path).exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_processing(recipe_path, output=None, run_id=None):
    from .reading import inspect_jdf
    recipe_path = Path(recipe_path).resolve()
    recipe = known_keys(read_json(recipe_path), RECIPE_KEYS, "recipe", required={"source", "mode", "processing"})
    known_keys(recipe.get("plot_options", {}), {"map_name", "contour_fraction", "region"}, "plot_options")
    if recipe.get("apodization") is not None:
        known_keys(recipe["apodization"], APODIZATION_KEYS, "apodization")
    if recipe.get("excluded", False):
        raise ValueError("This acquisition is excluded: " + recipe.get("exclusion_reason", "not specified"))
    source = (recipe_path.parent / recipe["source"]).resolve()
    # A filename is an identifier, not proof of correct sampling.
    if "CL-022-090926-1Col11to12" in source.name:
        raise ValueError("This acquisition was withdrawn as incorrectly sampled; excluded from toolkit processing")
    mode = recipe["mode"]
    if mode not in MODES:
        raise ValueError(f"Supported processing modes: {', '.join(MODES)}")
    inspect_jdf(source)
    if mode == "1d":
        from .processing import process_1d as processor
    elif mode == "cosy":
        from .cosy import process_cosy as processor
    elif mode == "hsqc":
        from .heteronuclear import process_hsqc as processor
    else:
        from .heteronuclear import process_hmbc as processor
    name = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Run name may contain only letters, numbers, underscore, and hyphen")
    destination = _new_directory(output or recipe_path.parent / "runs" / source.stem / name)
    write_json(destination / "recipe.json", recipe)
    try:
        spectrum, intermediates = processor(source, recipe["processing"])
        spectrum.metadata.update(sample=recipe.get("sample", {}), recipe_source=str(recipe_path))
        if recipe.get("plot_options"):
            spectrum.metadata["display"] = recipe["plot_options"]
        save_spectrum(destination / "spectrum.npz", spectrum)
        write_json(destination / "processing.json", spectrum.metadata)
        with (destination / "intermediates.npz").open("xb") as f:
            np.savez_compressed(f, **intermediates)
        if isinstance(spectrum, Spectrum1D):
            with (destination / "spectrum.csv").open("x", encoding="utf-8") as f:
                np.savetxt(f, np.column_stack([spectrum.ppm, spectrum.real, spectrum.imag]),
                           delimiter=",", header="ppm,real_arbitrary_units,imaginary_arbitrary_units", comments="")
        write_json(destination / "annotations.json", recipe.get("annotations", []))
        import matplotlib
        matplotlib.use("Agg")
        from .plotting import plot_spectrum
        plot_options = {k: v for k, v in recipe.get("plot_options", {}).items() if k in ("map_name", "contour_fraction")}
        _savefig(plot_spectrum(spectrum, title=source.stem, labels=recipe.get("annotations"), **plot_options), destination / "overview.png")
        for i, region in enumerate(recipe.get("plot_regions", [])):
            _savefig(plot_spectrum(spectrum, region=region, labels=recipe.get("annotations"), title=f"{source.stem} | {region} ppm", **plot_options),
                     destination / f"region_{i+1:02d}.png")
        write_json(destination / "completed.json", {"source": str(source), "versions": versions(), "mode": mode})
    except Exception as exc:
        write_json(destination / "failed.json", {"error": str(exc), "type": type(exc).__name__})
        raise
    return destination


def run_measurement(spectrum_path, recipe_path, output=None):
    from .measurements import measure
    spectrum = load_spectrum(spectrum_path)
    if not isinstance(spectrum, Spectrum1D):
        raise ValueError("Quantitative measurements currently require a 1D spectrum")
    settings = _settings_block(read_json(recipe_path), "measurements")
    result = measure(spectrum, settings)
    destination = _new_directory(output or Path(spectrum_path).parent / "measurements")
    write_json(destination / "measurements.json", result)
    write_json(destination / "settings.json", settings)
    for key in ("integrals", "peaks", "couplings"):
        rows = result.get(key, [])
        if key == "peaks" and isinstance(rows, dict):
            rows = rows["peaks"]
        if isinstance(rows, list):
            _csv(destination / f"{key}.csv", rows)
    import matplotlib
    matplotlib.use("Agg")
    from .plotting import plot_fit, plot_integrals
    if result.get("integrals"):
        _savefig(plot_integrals(spectrum, result["integrals"]), destination / "integrals.png")
    for i, fit in enumerate(result.get("fits", [])):
        curves = fit["curves"]
        components = {"baseline": np.asarray(curves["baseline"]),
                      **{k: np.asarray(v) for k, v in curves["components"].items()}}
        fig = plot_fit(np.asarray(curves["ppm"]), np.asarray(curves["observed"]),
                       np.asarray(curves["fitted"]), components=components,
                       included_mask=np.asarray(curves["included_mask"]), title=fit.get("label", "Local fit"))
        _savefig(fig, destination / f"fit_{i+1:02d}.png")
    return destination


def run_correlations(spectrum_path, recipe_path, output=None):
    """Export explicit 2D region/strip observations for later assignment review."""
    from .correlations import measure_correlations
    spectrum = load_spectrum(spectrum_path)
    settings = _settings_block(read_json(recipe_path), "correlations")
    result = measure_correlations(spectrum, settings)
    result["spectrum_path"] = str(Path(spectrum_path).resolve())
    result["source"] = spectrum.metadata.get("source", {})
    destination = _new_directory(output or Path(spectrum_path).parent / "correlations")
    write_json(destination / "correlations.json", result)
    write_json(destination / "settings.json", settings)
    rows = [{"label": region["label"], "map": name, **peak}
            for region in result["regions"] for name, peak in region["maps"].items()]
    _csv(destination / "maxima.csv", rows)
    for i, profile in enumerate(result["profiles"], 1):
        _csv(destination / f"profile_{i:02d}.csv", [
            {"axis_ppm": ppm, "value": value}
            for ppm, value in zip(profile["axis_ppm"], profile["values"])])
    return destination


def _flatten_apodization_row(row):
    flat = {"lb_hz": row["lb_hz"], "noise_std_mad": row["noise_std_mad"]}
    if row.get("rephase_check") is not None:
        rc = row["rephase_check"]
        flat["rephase_passed"] = rc["passed"]
        flat["rephase_shift_diff_hz"] = rc.get("shift_diff_hz")
        flat["rephase_max_phase_diff_deg"] = rc.get("max_phase_diff_deg")
    for label, item in row["integrals"].items():
        for k in ("net_area", "normalized_H", "sensitivity_span_H",
                  "fwhm_apparent_hz", "height_above_baseline", "height_to_noise"):
            flat[f"integral.{label}.{k}"] = item[k]
    for flabel, fit in row["fits"].items():
        flat[f"fit.{flabel}.converged"] = fit["converged"]
        flat[f"fit.{flabel}.warning_count"] = len(fit["warnings"])
        for clabel, comp in fit["components"].items():
            for k in ("area", "included_area", "total_area", "fwhm_hz",
                      "gaussian_fwhm_hz", "height_above_baseline", "height_to_noise"):
                flat[f"fit.{flabel}.{clabel}.{k}"] = comp[k]
    for rlabel, res in row["resolution"].items():
        for k in ("peak_count", "valley_to_peak", "dip_depth_to_noise", "ambiguous_extra_maxima"):
            flat[f"resolution.{rlabel}.{k}"] = res[k]
    return flat


def run_apodization(recipe_path, output=None, *, lb_hz=None, reference_window=None,
                    reference_name=None, unlocked=False, rephase_check=False):
    from .apodization import compare_apodization
    recipe_path = Path(recipe_path).resolve()
    recipe = known_keys(read_json(recipe_path), RECIPE_KEYS, "recipe", required={"source", "mode", "processing"})
    raw_apod = recipe.get("apodization")
    apod = known_keys({} if raw_apod is None else raw_apod, APODIZATION_KEYS, "apodization")
    if recipe.get("excluded", False):
        raise ValueError("This acquisition is excluded: " + recipe.get("exclusion_reason", "not specified"))
    source = (recipe_path.parent / recipe["source"]).resolve()
    if "CL-022-090926-1Col11to12" in source.name:
        raise ValueError("This acquisition was withdrawn as incorrectly sampled; excluded from toolkit processing")
    if recipe["mode"] != "1d":
        raise ValueError("Apodization comparison requires mode '1d'")
    lbs = lb_hz if lb_hz is not None else apod.get("lb_hz")
    if lbs is None:
        raise ValueError("Specify apodization.lb_hz in the recipe or pass --lb")
    lock_cal = False if unlocked else apod.get("lock_calibration", True)
    do_rephase = True if rephase_check else apod.get("check_rephase", False)
    ref_win = reference_window if reference_window is not None else apod.get("reference_window")
    ref_name = reference_name if reference_name is not None else apod.get("reference_name", "Reference")
    regions = apod.get("plot_regions", recipe.get("plot_regions"))
    ymax = apod.get("ymax")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest_path = Path(output or recipe_path.parent / "runs" / source.stem / f"apodize_{stamp}").resolve()
    if dest_path.exists():
        raise FileExistsError(dest_path)
    result = compare_apodization(
        source,
        recipe["processing"],
        lbs,
        measurement_settings=recipe.get("measurements"),
        reference_lb_hz=apod.get("reference_lb_hz"),
        lock_calibration=lock_cal,
        check_rephase=do_rephase,
        resolution_regions=apod.get("resolution_regions"),
    )
    fig = None
    scale_record = None
    if ref_win is not None:
        import matplotlib
        matplotlib.use("Agg")
        from .plotting import plot_apodization
        fig, scale_record = plot_apodization(
            result["spectra"],
            result["lb_hz_values"],
            ref_win,
            ref_name,
            regions=regions,
            ymax=ymax,
            labels=recipe.get("annotations"),
            title=source.stem,
        )
    try:
        destination = _new_directory(dest_path)
        write_json(destination / "recipe.json", recipe)
        write_json(destination / "comparison.json", {
            "source": str(source),
            "recipe_source": str(recipe_path),
            "lb_hz_values": result["lb_hz_values"],
            "reference_lb_hz": result["reference_lb_hz"],
            "locked": result["locked"],
            "calibration": result["calibration"],
            "rows": result["rows"],
            "scale": scale_record,
            "versions": versions(),
        })
        _csv(destination / "comparison.csv", [_flatten_apodization_row(r) for r in result["rows"]])
        if fig is not None:
            _savefig(fig, destination / "comparison.png")
            fig = None
        for lb_val, spec in zip(result["lb_hz_values"], result["spectra"]):
            spec.metadata.update(sample=recipe.get("sample", {}), recipe_source=str(recipe_path))
            lb_dir = destination / f"lb_{lb_val:g}"
            if lb_dir.exists():
                lb_dir = destination / f"lb_{lb_val!r}"
            _new_directory(lb_dir)
            save_spectrum(lb_dir / "spectrum.npz", spec)
    finally:
        if fig is not None:
            import matplotlib.pyplot as plt
            plt.close(fig)
    return destination


def build_parser():
    parser = argparse.ArgumentParser(description="NMR processing, measurement and viewing for LLM4NMR")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect", help="Inspect a raw JEOL acquisition without writing files")
    p.add_argument("source", type=Path)
    p = sub.add_parser("predict", help="Predict chemical shifts from a proposed molecular structure")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", help="Isomeric SMILES for one molecule")
    source.add_argument("--structure", type=Path, help="A single-molecule .mol or .sdf file")
    source.add_argument("--batch", type=Path,
                        help="CSV of candidates (name, smiles or structure, optional layout); the engine loads once")
    p.add_argument("--layout", type=Path, help="2D .mol/.sdf whose orientation the structure figure follows")
    p.add_argument("--engine", choices=ENGINES, default="csp5",
                   help="Predictor to run (default: csp5); submit each engine as its own call")
    p.add_argument("--engine-python",
                   help="Python executable of the selected engine's environment (a path, or a command on PATH)")
    p.add_argument("--solvent", default="cdcl3", help="Requested solvent (default: cdcl3)")
    p.add_argument("--conformers", type=int, default=DEFAULT_CONFORMERS,
                   help=f"Starting conformer count (default: {DEFAULT_CONFORMERS}; adjust for rigidity or flexibility)")
    p.add_argument("--temperature-k", type=float, default=DEFAULT_TEMPERATURE_K,
                   help=f"Conformer Boltzmann-weighting temperature in kelvin (default: {DEFAULT_TEMPERATURE_K})")
    p.add_argument("--worker-timeout-seconds", type=float,
                   help=f"Wall-clock deadline for the engine worker (default: {WORKER_STARTUP_S} s plus "
                        "structures x conformers x the engine's per-conformer allowance)")
    p.add_argument("--no-plot", action="store_true",
                   help="Save machine-readable results without the shift-labelled structure figure")
    p.add_argument("--correlations", action="store_true",
                   help="Also write predicted HSQC (1-bond) and HMBC (2-3-bond) H-C tables")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p = sub.add_parser("process", help="Process a JSON recipe into a new run directory")
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--run", help="Optional name for the new run")
    p = sub.add_parser("apodize", help="Compare 1D line broadenings into a new directory")
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--lb", nargs="+", type=float, dest="lb_hz", help="Candidate line broadenings in Hz")
    p.add_argument("--reference-window", nargs=2, type=float, metavar=("LO", "HI"),
                   help="Reference ppm window for common-scale overlay (min-lb peak = 100)")
    p.add_argument("--reference-name", help="Display label for the height reference peak")
    p.add_argument("--unlocked", action="store_true", help="Re-phase and re-reference each lb_hz independently")
    p.add_argument("--rephase-check", action="store_true",
                   help="Compare locked calibration against independent unlocked re-phasing")
    p.add_argument("--out", type=Path, help="New output directory")
    p = sub.add_parser("measure", help="Measure a processed spectrum into a new directory")
    p.add_argument("spectrum", type=Path)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("correlate", help="Extract declared HSQC/HMBC regions and strips into a new directory")
    p.add_argument("spectrum", type=Path)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("plot", help="Export a spectrum or 1D overlay")
    p.add_argument("spectra", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--region", nargs=2, type=float)
    p.add_argument("--yregion", nargs=2, type=float, help="Independent F1 ppm bounds for a 2D spectrum")
    p.add_argument("--annotations", type=Path)
    p.add_argument("--map", dest="map_name")
    p.add_argument("--contour-fraction", type=float, help="Lowest 2D contour as a fraction of the full map maximum")
    p = sub.add_parser("view", help="Open the interactive Qt spectrum viewer")
    p.add_argument("spectra", nargs="*", type=Path,
                   help="Processed spectrum NPZ paths. Omit to view a synthetic proton spectrum.")
    p.add_argument("--annotations", type=Path)
    p.add_argument("--state", type=Path, help="Saved viewer session to restore")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "inspect":
            import json
            from .reading import inspect_jdf
            from .storage import json_default
            print(json.dumps(inspect_jdf(args.source), indent=2, default=json_default))
        elif args.command == "process":
            print(run_processing(args.recipe, args.out, args.run))
        elif args.command == "apodize":
            print(run_apodization(
                args.recipe,
                args.out,
                lb_hz=args.lb_hz,
                reference_window=args.reference_window,
                reference_name=args.reference_name,
                unlocked=args.unlocked,
                rephase_check=args.rephase_check,
            ))
        elif args.command == "predict":
            dest = run_prediction(smiles=args.smiles, structure=args.structure, batch=args.batch, engine=args.engine,
                                  solvent=args.solvent, conformers=args.conformers, temperature_k=args.temperature_k,
                                  plot=not args.no_plot, correlations=args.correlations, layout=args.layout,
                                  output=args.out, executable=args.engine_python,
                                  worker_timeout_s=args.worker_timeout_seconds)
            print(dest)
        elif args.command == "measure":
            print(run_measurement(args.spectrum, args.recipe, args.out))
        elif args.command == "correlate":
            print(run_correlations(args.spectrum, args.recipe, args.out))
        elif args.command == "plot":
            if args.out.exists():
                raise FileExistsError(args.out)
            import matplotlib
            matplotlib.use("Agg")
            from .plotting import plot_spectrum, overlay
            spectra = [load_spectrum(p) for p in args.spectra]
            labels = read_json(args.annotations) if args.annotations else None
            region = args.region
            if args.yregion is not None:
                if len(spectra) != 1 or not isinstance(spectra[0], Spectrum2D):
                    raise ValueError("--yregion requires one 2D spectrum")
                region = [args.region or [spectra[0].ppm_x[0], spectra[0].ppm_x[-1]], args.yregion]
            elif (args.region is not None and len(spectra) == 1
                  and isinstance(spectra[0], Spectrum2D)
                  and spectra[0].nucleus_x != spectra[0].nucleus_y):
                region = [args.region, [spectra[0].ppm_y[0], spectra[0].ppm_y[-1]]]
            if len(spectra) == 1:
                display = spectra[0].metadata.get("display", {})
                fig = plot_spectrum(spectra[0], region=region, labels=labels, map_name=args.map_name or display.get("map_name"),
                                    contour_fraction=args.contour_fraction if args.contour_fraction is not None else display.get("contour_fraction", .02))
            else:
                fig = overlay(spectra, region=args.region, labels=labels)
            _savefig(fig, args.out)
            print(args.out.resolve())
        elif args.command == "view":
            from .viewer import demo_spectrum, launch
            annotations = read_json(args.annotations) if args.annotations else None
            launch(args.spectra or demo_spectrum(), annotations=annotations, state_path=args.state)
        return 0
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
        print(f"nmr: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
