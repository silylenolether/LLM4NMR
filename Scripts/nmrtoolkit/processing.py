"""Explicit 1D processing; complex data and every consequential stage survive."""
from copy import deepcopy
import numpy as np
import nmrglue as ng
from scipy.optimize import least_squares
from .models import Spectrum1D
from ._common import integer, known_keys, positive
from ._multiplets import COUPLINGS, line_pattern
from .reading import read_jdf
from .storage import versions

ANCHOR_KINDS = ("s", "d", "t", "q", "q5", "dd", "td", "dt", "tt")
ANCHOR_KEYS = {"center", "width", "kind", "j_hz", "center_bounds", "j_bounds_hz", "gamma_ppm", "max_rms"}


def transform_fid(fid, sw_hz, obs_mhz, offset_ppm, skip, lb_hz, nfft):
    """FFT of real-minus-imaginary JEOL data; positive frequency increases ppm."""
    fid = np.asarray(fid, dtype=complex)
    skip, nfft = integer(skip, "skip"), integer(nfft, "nfft", 2)
    if fid.ndim != 1 or len(fid) < skip + 2 or not np.isfinite(fid).all():
        raise ValueError("FID must be finite and leave at least two points after skip")
    if nfft < len(fid) - skip:
        raise ValueError("nfft cannot truncate acquired points; choose nfft >= len(FID)-skip")
    if not np.isfinite([sw_hz, obs_mhz, offset_ppm, lb_hz]).all() or sw_hz <= 0 or obs_mhz <= 0 or lb_hz < 0:
        raise ValueError("Sweep/frequency must be positive, broadening nonnegative, and settings finite")
    time = np.arange(len(fid) - skip) / sw_hz
    windowed = fid[skip:] * np.exp(-np.pi * lb_hz * time)
    z = np.fft.fftshift(np.fft.fft(windowed, nfft))
    x = offset_ppm + np.fft.fftshift(np.fft.fftfreq(nfft, 1 / sw_hz)) / obs_mhz
    return x, z, windowed


def apply_phase(signal, p0_deg=0.0, p1_deg=0.0):
    """nmrglue convention: exp(i*(p0 + p1*index/N)), phase in degrees."""
    if not np.isfinite([p0_deg, p1_deg]).all():
        raise ValueError("Phase corrections must be finite")
    return ng.proc_base.ps(np.asarray(signal, dtype=complex), p0=p0_deg, p1=p1_deg)


def fit_complex_anchor(ppm, signal, obs_mhz, config):
    """Fit a configured first-order Lorentz multiplet plus complex linear baseline.

    Estimates phase and reference position. ``kind`` is one of ANCHOR_KINDS;
    q5 (1:2:3:2:1) suits residual MeOD/DMSO.
    For td/dt/tt, the two ``j_hz`` values follow the order of the letters.
    """
    tolerance = positive(config.get("max_rms", .08), "max_rms")
    center, width = float(config["center"]), float(config["width"])
    kind = config.get("kind", "s")
    if kind not in ANCHOR_KINDS:
        raise ValueError(f"Unsupported anchor multiplet kind: {kind}")
    js = np.asarray(config.get("j_hz", []), dtype=float)
    if len(js) != COUPLINGS[kind] or not np.isfinite(js).all() or np.any(js <= 0):
        raise ValueError(f"{kind} requires {COUPLINGS[kind]} positive j_hz values")
    if not np.isfinite([center, width, obs_mhz]).all() or width <= 0 or obs_mhz <= 0:
        raise ValueError("Anchor width and frequency must be positive and finite")
    x, z = np.asarray(ppm, dtype=float), np.asarray(signal, dtype=complex)
    if x.ndim != 1 or x.shape != z.shape or not np.all(np.diff(x) > 0) or not np.isfinite(z).all():
        raise ValueError("Anchor input must have an ascending axis and matching finite complex signal")
    mask = np.abs(x - center) < width
    xx, zz = x[mask], z[mask]
    if len(xx) < max(20, 2 * (8 + len(js))):
        raise ValueError("Anchor window contains too few points")
    scale = float(np.max(np.abs(zz)))
    if scale <= np.finfo(float).tiny:
        raise ValueError("Cannot fit an empty/zero anchor")
    zz = zz / scale
    # Express the local baseline slope across a unit-width window for conditioning.
    t = (xx - center) / width
    njs = len(js)
    lo_c, hi_c = config.get("center_bounds", [center - width * .65, center + width * .65])
    if not xx[0] <= lo_c < hi_c <= xx[-1]:
        raise ValueError("center_bounds must lie within the anchor window")
    jlo, jhi = config.get("j_bounds_hz", [.1, 5.] if kind == "q5" else [.1, 30.])
    if not 0 < jlo < jhi or np.any(js <= jlo) or np.any(js >= jhi):
        raise ValueError("Initial couplings must lie inside positive j_bounds_hz")
    gmin = max(float(np.median(np.diff(xx))) * .05, 1e-7)
    gmax = width * .8
    def calc(q):
        c, gamma, amplitude, phase = q[:4]
        offsets, weights = line_pattern(kind, q[4:4+njs] / obs_mhz)
        lines = sum(w * gamma / (gamma + 1j * (xx - c - off)) for off, w in zip(offsets, weights))
        return amplitude * lines * np.exp(1j * phase) + q[-4] + 1j*q[-3] + (q[-2]+1j*q[-1])*t
    def residual(q):
        error = calc(q) - zz
        return np.r_[error.real, error.imag]
    lower = [lo_c, gmin, 0, -2*np.pi] + [jlo]*njs + [-20]*4
    upper = [hi_c, gmax, 100, 2*np.pi] + [jhi]*njs + [20]*4
    peak = float(xx[np.argmax(np.abs(zz))])
    trials = []
    for initial_center in dict.fromkeys([center, peak]):
        initial_center = np.clip(initial_center, lo_c + 1e-10, hi_c - 1e-10)
        initial_gamma = np.clip(config.get("gamma_ppm", .001), gmin*1.1, gmax*.9)
        at_peak = int(np.argmin(np.abs(xx-initial_center)))
        q0 = [initial_center, initial_gamma, 1.5, float(np.angle(zz[at_peak]))] + js.tolist() + [0]*4
        trials.append(least_squares(residual, q0, bounds=(lower, upper), max_nfev=2500,
                                    ftol=1e-10, xtol=1e-10, gtol=1e-10))
    fit = min(trials, key=lambda f: np.dot(f.fun, f.fun))
    q = fit.x
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    if not fit.success or not np.isfinite(rms) or rms > tolerance:
        raise ValueError(f"Anchor {center:g} ppm fit failed quality check: success={fit.success}, normalized RMS={rms:.4g}, limit={tolerance:g}")
    active = np.flatnonzero(fit.active_mask).tolist()
    if active:
        raise ValueError(f"Anchor {center:g} ppm fit reached parameter bounds {active}; review its window and model")
    # Values within 0.1% of a center/J bound indicate a constrained solution too.
    critical = [0] + list(range(4, 4+njs))
    for k in critical:
        margin = (upper[k]-lower[k]) * .001
        if q[k]-lower[k] < margin or upper[k]-q[k] < margin:
            raise ValueError(f"Anchor {center:g} ppm fit is too close to a center/coupling bound")
    record = dict(center=float(q[0]), gamma_ppm=float(q[1]), phase_rad=float(np.angle(np.exp(1j*q[3]))),
                  j_hz=q[4:4+njs].tolist(), area=float(q[2]*np.pi*q[1]*scale),
                  linewidth_hz=float(2*q[1]*obs_mhz), normalized_rms=rms, kind=kind,
                  success=bool(fit.success), window=[center-width, center+width], config=deepcopy(config))
    return record, {"ppm": xx, "observed": z[mask], "model": calc(q)*scale,
                    "residual": (zz-calc(q))*scale}


def polynomial_baseline(ppm, real, config):
    """Fit only declared quiet regions; return correction separately for plotting."""
    degree = integer(config.get("degree", 0), "baseline degree")
    if degree > 3:
        raise ValueError("Use baseline degree 0–3 and inspect the resulting correction")
    regions = config.get("regions", [])
    if not regions:
        raise ValueError("Baseline correction requires explicit quiet regions")
    x, y = np.asarray(ppm, dtype=float), np.asarray(real, dtype=float)
    mask = np.zeros(len(x), dtype=bool)
    for lo, hi in regions:
        if not np.isfinite([lo, hi]).all() or not x[0] <= lo < hi <= x[-1]:
            raise ValueError("Baseline regions must be increasing and inside the spectrum")
        region = (x >= lo) & (x <= hi)
        if np.count_nonzero(region) < 5:
            raise ValueError("Each quiet baseline region needs at least five data points")
        mask |= region
    if np.count_nonzero(mask) < max(10, degree+1):
        raise ValueError("Too few baseline samples")
    if degree == 0:
        correction = np.full(len(x), np.median(y[mask]))
        coefficients = [float(correction[0])]
        origin = 0.
    else:
        origin = float(np.mean(x[mask]))
        coefficients = np.polynomial.polynomial.polyfit(x[mask]-origin, y[mask], degree)
        correction = np.polynomial.polynomial.polyval(x-origin, coefficients)
        coefficients = coefficients.tolist()
    return correction, dict(degree=degree, regions=regions, origin_ppm=origin,
                            coefficients_ascending=coefficients, corrected_component="real only",
                            quiet_region_noise_sd=float(np.std(y[mask]-correction[mask])))


def process_1d(path, settings):
    """Read/transform/phase/reference/refine/baseline a raw JEOL proton FID.

    Reference fitting occurs before anchors, so anchor centers use the final ppm
    convention. No solvent, startup skip, or baseline is guessed from a filename.
    """
    known_keys(settings, {"skip", "lb_hz", "nfft", "phase", "reference", "anchors", "baseline",
                          "max_anchor_residual_deg"}, "processing", required={"skip", "lb_hz", "nfft"})
    limit = positive(settings.get("max_anchor_residual_deg", 10.), "max_anchor_residual_deg")
    reference = settings.get("reference")
    anchors = settings.get("anchors", [])
    if reference:
        known_keys(reference, ANCHOR_KEYS | {"target_ppm", "source"}, "reference",
                   required={"center", "width", "target_ppm"})
        positive(reference.get("max_rms", .08), "max_rms")
    for config in anchors or []:
        known_keys(config, ANCHOR_KEYS, "anchor", required={"center", "width"})
        positive(config.get("max_rms", .08), "max_rms")
    if "phase" in settings:
        known_keys(settings["phase"], {"method", "p0_deg", "p1_deg"}, "phase")
    if settings.get("baseline"):
        known_keys(settings["baseline"], {"degree", "regions"}, "baseline")
    data = read_jdf(path)
    if data.summary["mode"] != "1d_fid":
        raise ValueError("process_1d requires a complex 1D proton FID")
    p = data.parameters
    obs = float(p["x_freq"]) / 1e6
    x, z, windowed = transform_fid(data.signal, p["x_sweep"], obs, p["x_offset"],
                                  settings["skip"], settings["lb_hz"], settings["nfft"])
    stages = {"fid": data.signal, "windowed_fid": windowed, "fft_ppm": x.copy(), "fft_complex": z.copy()}
    phase_config = settings.get("phase", {"method": "manual", "p0_deg": 0, "p1_deg": 0})
    method = phase_config.get("method", "manual")
    if method == "acme":
        if np.max(abs(z)) == 0:
            raise ValueError("Cannot autophase an all-zero spectrum")
        z, phases = ng.proc_autophase.autops(z, "acme", return_phases=True, disp=False)
        phase_record = dict(method="acme", p0_deg=float(phases[0]), p1_deg=float(phases[1]))
    elif method == "manual":
        p0, p1 = phase_config.get("p0_deg", 0.), phase_config.get("p1_deg", 0.)
        z = apply_phase(z, p0, p1)
        phase_record = dict(method="manual", p0_deg=p0, p1_deg=p1)
    else:
        raise ValueError("phase.method must be 'acme' or 'manual'")
    stages["initial_phased_complex"] = z.copy()
    diagnostics = {"initial_phase": phase_record}
    if reference:
        target = float(reference["target_ppm"])
        if not np.isfinite(target):
            raise ValueError("Reference target must be finite")
        record, arrays = fit_complex_anchor(x, z, obs, reference)
        shift = target-record["center"]
        diagnostics["reference"] = dict(**record, target_ppm=target, shift_ppm=shift,
                                         source=reference.get("source", "configured reference"))
        stages.update({f"reference_{k}": a for k, a in arrays.items()})
        x = x+shift
    else:
        diagnostics["reference"] = {"shift_ppm": 0., "source": "uncorrected instrument axis"}
    stages["referenced_ppm"] = x.copy()
    if anchors:
        if len(anchors) < 2:
            raise ValueError("Linear phase refinement needs at least two separated anchors")
        fits = []
        for i, config in enumerate(anchors):
            fit, arrays = fit_complex_anchor(x, z, obs, config)
            fits.append(fit)
            stages.update({f"anchor_{i}_{k}": a for k, a in arrays.items()})
        positions = np.array([f["center"] for f in fits])
        order = np.argsort(positions)
        if np.min(np.diff(positions[order])) <= .02:
            raise ValueError("Phase anchors must have distinct centers separated by >0.02 ppm")
        phases = np.unwrap([fits[i]["phase_rad"] for i in order])
        line = np.polyfit(positions[order], phases, 1)
        residuals = phases-np.polyval(line, positions[order])
        if np.max(np.abs(np.rad2deg(residuals))) > limit:
            raise ValueError("Phase anchors disagree with one linear correction; review their models")
        z = z*np.exp(-1j*np.polyval(line, x))
        diagnostics["anchors"] = dict(fits=fits, phase_line_rad_per_ppm=line.tolist(),
                                      residual_degrees=np.rad2deg(residuals).tolist(),
                                      anchor_count=len(fits), consistency_check_available=len(fits) > 2,
                                      consistency_degrees_of_freedom=len(fits) - 2)
    stages["phase_refined_complex"] = z.copy()
    if settings.get("baseline"):
        baseline, record = polynomial_baseline(x, z.real, settings["baseline"])
        stages["baseline_real"] = baseline
        z = z-baseline
        diagnostics["baseline"] = record
    if not np.isfinite(z).all():
        raise ValueError("Processing produced nonfinite spectrum values")
    metadata = dict(source=data.summary, settings=deepcopy(settings), diagnostics=diagnostics,
                    versions=versions(), intensity_units="arbitrary units",
                    phase_convention="nmrglue degrees; anchor correction exp(-i*linear_phase(ppm))",
                    quantitative_caution="Relative integrals require proton counts and suitable acquisition/regions; not calibrated qNMR")
    return Spectrum1D(x, z, obs, "1H", metadata), stages
