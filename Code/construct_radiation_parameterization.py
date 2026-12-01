"""Construct and verify moisture and vertical-motion radiation parameterizations.

Edit the settings below, then run:
    python Code/construct_radiation_parameterization.py

By default, use 2013-2015 for fitting and year-grouped tuning, 2016-2017 for
verification, then refit on 2013-2017. The 2007-2010 entry script reuses these
calculations with its own dates, verification year, cache, and output directory.
Both Q and w are processed.
Every complete column on every shared daily timestamp enters once, without
OLR data or Kelvin-wave selection. ERA5 and CloudSat daily products are aligned
by calendar day. Verification applies the final Jacobians to saved w/Q composite
profiles and compares with LW/SW composites, as in select_valid_column.py.
"""

import os
for thread_setting in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ.setdefault(thread_setting, "1")

import ast
from contextlib import ExitStack
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import netCDF4 as nc
import numpy as np
from scipy.interpolate import interp1d
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ====================================================
# 1. Settings
# ====================================================

project_dir = Path(__file__).resolve().parents[1]
w_file = Path("/data92/b11209013/ERA5_GRIB/Data/tropical_-10_10/w.nc")
humidity_file = Path("/data92/b11209013/ERA5_GRIB/Data/tropical_-10_10/Q.nc")
heating_file = Path("/data92/b11209013/CloudSat/DATA/QR_gridded_15layer_-5_5.nc")

start_date = np.datetime64("2013-01-01", "D")
end_date = np.datetime64("2017-12-31", "D")
chunk_days = 8
test_years = [2016, 2017]
cv_folds = 3
sampling_scope = "Daytime CloudSat stable-epoch calibration; not a 24-hour mean."
test_status = "Diagnostic: 2016-2017 outcomes were inspected in earlier workflow analysis."
latitude_bound = 5.0
ridge_alphas = np.logspace(-10, 8, 19).tolist()
bootstrap_samples = 200
random_seed = 42
make_plots = True
verification_longitude_width = 5.0  # Degrees per bin in held-out longitude-mean panels.
composite_dir = project_dir / "Files" / "Composites" / "k=1~13"
comparison_window = (-50.0, 50.0)  # Relative longitude, as in select_valid_column.py.
observation_contour_interval = 0.1  # K/day in composite panels; label every second contour.
# Shared across LW/SW and both all-date periods to resolve the 500-hPa region.
# Native-unit values beyond these limits saturate; use None for the full range.
jacobian_color_limits = {"Q": 1000., "w": 10.}

cache_file = project_dir / "Files" / "Radiation_column_cache" / "all_dates_2013_2017.npz"
rebuild_cache = False
output_root = project_dir / "Files" / "Radiation_parameterization" / "all_dates_2013_2017"
figure_root = project_dir / "Figure"
reference_params = project_dir.parent / "Kuang-python/src/Configuration/Params.py"
run_name = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d_%H-%M-%S-%f")


CACHE_VERSION = 2
STRATEGIES = ("native_fixed", "native_tuned", "standardized_tuned")
VARIABLES = ("Q", "w", "LW", "SW")
CP, LV = 1004.5, 2.5e6  # Match calc_kuang_coefficients.py exactly.
PRIMARY = "standardized_tuned"
COMPONENTS = ("LW", "SW", "NET")


# ====================================================
# 2. Column preparation, regression, and modal projection
# ====================================================

def calendar_days(variable):
    """Read CF dates or ERA5 day-as-YYYYMMDD dates, as calendar days."""
    values = np.ma.asarray(variable[:])
    if np.ma.getmaskarray(values).any():
        raise ValueError("Time coordinates must not be missing.")
    if variable.units.startswith("day as %Y%m%d"):
        dates = [datetime.strptime(str(int(v)), "%Y%m%d") for v in values]
    else:
        dates = nc.num2date(values, variable.units,
                           calendar=getattr(variable, "calendar", "standard"))
    return np.array([d.strftime("%Y-%m-%d") for d in dates], dtype="datetime64[D]")


def year_labels(days):
    return days.astype("datetime64[Y]").astype(int) + 1970


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def year_string(years):
    return ",".join(str(int(y)) for y in sorted(years))


def validate_settings():
    if np.isnat(start_date) or np.isnat(end_date) or start_date > end_date:
        raise ValueError("Choose a valid inclusive date range.")
    years = set(range(int(str(start_date)[:4]), int(str(end_date)[:4]) + 1))
    if not test_years or not set(test_years) < years:
        raise ValueError("Test years must be a nonempty proper subset of the analysis years.")
    if not 2 <= cv_folds <= len(years - set(test_years)):
        raise ValueError("CV folds must be between 2 and the number of development years.")
    if not 0 < latitude_bound <= 90 or chunk_days < 1:
        raise ValueError("Latitude bound and chunk size must be positive.")
    if not len(ridge_alphas) or not np.isfinite(ridge_alphas).all() or np.any(np.asarray(ridge_alphas) <= 0):
        raise ValueError("Ridge penalties must be positive and finite.")
    if bootstrap_samples < 2:
        raise ValueError("Need at least two bootstrap refits.")
    if (not np.isfinite(verification_longitude_width) or not 0 < verification_longitude_width <= 180
            or not np.isclose(360 / verification_longitude_width, round(360 / verification_longitude_width))):
        raise ValueError("Verification longitude-bin width must divide 360 degrees.")
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        raise ValueError("run_name must be a simple directory name.")
    for name in ("w_composite.txt", "Q_composite.txt", "LW_composite.txt", "SW_composite.txt", "plev.txt"):
        if not (composite_dir / name).is_file():
            raise FileNotFoundError(f"Saved-composite verification requires {composite_dir / name}.")


def source_signature():
    paths = [w_file, humidity_file, heating_file]
    return {
        "version": CACHE_VERSION, "start": str(start_date), "end": str(end_date),
        "selection": "all_available_dates_once", "time_alignment": "calendar_day",
        "latitude_bound": latitude_bound,
        "sources": [{"path": str(p.resolve()), "size": p.stat().st_size,
                     "mtime_ns": p.stat().st_mtime_ns} for p in paths],
    }


def selected_latitudes(values, bound):
    indices = np.flatnonzero(np.abs(values) <= bound)
    if not indices.size or np.any(np.diff(indices) != 1):
        raise ValueError("Selected latitude rows must be nonempty and contiguous.")
    return indices, slice(int(indices[0]), int(indices[-1]) + 1)


def field_units(variable, expected, label):
    units = getattr(variable, "units", "")
    compact = units.lower().replace(" ", "").replace("**", "^")
    allowed = {
        "Q": {"kgkg^-1", "kgkg-1", "kg/kg", "1"},
        "w": {"ms^-1", "ms-1", "m/s"},
        "LW": {"kday^-1", "kday-1", "k/day", "kd^-1", "kd-1"},
        "SW": {"kday^-1", "kday-1", "k/day", "kd^-1", "kd-1"},
    }
    if units and compact not in allowed[label]:
        raise ValueError(f"{label}: expected {expected}, found units={units!r}; convert upstream.")
    return units or f"{expected} (assumed: source has no units attribute)"


def extract_columns(*, start=None, end=None, bound=None, sources=None,
                    chunk_size=None, sample_days=None):
    """Read shared daily records and collect finite-column/reference statistics.

    Optional sample_days limits stored columns, while reference statistics still
    use every shared day in the requested period. The event workflow uses this
    to share preprocessing without retaining non-event regression samples.
    """
    start = start_date if start is None else start
    end = end_date if end is None else end
    bound = latitude_bound if bound is None else bound
    chunk_size = chunk_days if chunk_size is None else chunk_size
    sources = {"Q": humidity_file, "w": w_file, "heat": heating_file} if sources is None else sources
    if np.isnat(start) or np.isnat(end) or start > end:
        raise ValueError("Choose a valid inclusive date range.")
    if not 0 < bound <= 90 or chunk_size < 1:
        raise ValueError("Latitude bound and chunk size must be positive.")
    parts = {p: {k: [] for k in ("X", "LW", "SW", "day", "lat", "lon")} for p in ("Q", "w")}

    with ExitStack() as stack:
        datasets = {p: stack.enter_context(nc.Dataset(path)) for p, path in sources.items()}
        w, q, heat = datasets["w"], datasets["Q"], datasets["heat"]
        lon = np.asarray(w["lon"][:], dtype=float)
        lat = np.asarray(w["lat"][:], dtype=float)
        plev = np.asarray(w["plev"][:], dtype=float)
        if (lon.ndim != 1 or lon.size < 2 or not np.isfinite(lon).all()
                or not np.allclose(np.diff(lon), lon[1] - lon[0])
                or lon[1] <= lon[0] or not np.isclose((lon[1] - lon[0]) * lon.size, 360)):
            raise ValueError("Target longitude must be an ascending, evenly spaced global grid.")
        if (plev.ndim != 1 or plev.size < 2 or not np.isfinite(plev).all()
                or not np.all(np.diff(plev) > 0)):
            raise ValueError("Pressure must be finite, strictly increasing, and in Pa.")
        wi, wlat_slice = selected_latitudes(lat, bound)
        hlat = np.asarray(heat["latitude"][:], dtype=float)
        hi, hlat_slice = selected_latitudes(hlat, bound)
        for coord, expected in (("lon", lon), ("lat", lat), ("plev", plev)):
            actual = np.asarray(q[coord][:], dtype=float)
            if actual.shape != expected.shape or not np.allclose(actual, expected):
                raise ValueError(f"Humidity and w must share the {coord} grid.")
        for actual, expected in ((np.asarray(heat["longitude"][:]) % 360, lon % 360),
                                 (hlat[hi], lat[wi]), (np.asarray(heat["lev"][:]), plev)):
            if actual.shape != expected.shape or not np.allclose(actual, expected):
                raise ValueError("ERA5 and CloudSat must share selected latitude, longitude, and pressure grids.")
        variables = {"Q": q["Q"], "w": w["w"], "LW": heat["QLW"], "SW": heat["QSW"]}
        source_days = {}
        for label, ds in datasets.items():
            dates = calendar_days(ds["time"])
            if np.any(np.diff(dates) <= np.timedelta64(0, "D")):
                raise ValueError(f"{label}: daily timestamps must be unique and strictly increasing.")
            source_days[label] = dates
        days = source_days["w"]
        days = days[(days >= start) & (days <= end)]
        for label in ("Q", "heat"):
            days = np.intersect1d(days, source_days[label])
        if not days.size:
            raise ValueError("No shared daily timestamps in the requested date range.")
        time_indices = {label: np.searchsorted(dates, days) for label, dates in source_days.items()}
        years = np.unique(year_labels(days))
        print(f"Using all {days.size:,} shared dates from {days[0]} to {days[-1]}.", flush=True)
        units = {}
        for label, variable in variables.items():
            expected_dims = (("time", "plev", "lat", "lon") if label in ("Q", "w")
                             else ("time", "lev", "latitude", "longitude"))
            if variable.dimensions != expected_dims:
                raise ValueError(f"{label}: expected dimensions {expected_dims}.")
            expected_units = "kg/kg" if label == "Q" else "m/s" if label == "w" else "K/day"
            units[label] = field_units(variable, expected_units, label)
        shape = (years.size, plev.size, wi.size)
        result = {f"sum_{v}": np.zeros(shape) for v in VARIABLES}
        result.update({f"count_{v}": np.zeros(shape, dtype=np.int64) for v in VARIABLES})
        result.update({f"{p}_valid_count": np.zeros(days.size, dtype=np.int64) for p in ("Q", "w")})
        previous_year = None
        for offset in range(0, days.size, chunk_size):
            stop = min(offset + chunk_size, days.size)
            chunk_years = year_labels(days[offset:stop])
            if int(chunk_years[0]) != previous_year:
                previous_year = int(chunk_years[0])
                print(f"Reading {days[offset]} onward; collecting reference means and valid columns.", flush=True)
            fields = {}
            for label, variable in variables.items():
                owner = label if label in ("Q", "w") else "heat"
                lat_slice = wlat_slice if label in ("Q", "w") else hlat_slice
                field = np.ma.asarray(variable[time_indices[owner][offset:stop], :, lat_slice, :],
                                      dtype=np.float32).filled(np.nan)
                field[~np.isfinite(field)] = np.nan
                fields[label] = field
                for year in np.unique(chunk_years):
                    yi = int(np.searchsorted(years, year))
                    block = field[chunk_years == year]
                    result[f"sum_{label}"][yi] += np.nansum(block, axis=(0, 3), dtype=np.float64)
                    result[f"count_{label}"][yi] += np.isfinite(block).sum(axis=(0, 3))
            heating_valid = np.all(np.isfinite(fields["LW"]) & np.isfinite(fields["SW"]), axis=1)
            for predictor in ("Q", "w"):
                valid = heating_valid & np.all(np.isfinite(fields[predictor]), axis=1)
                if sample_days is not None:
                    valid &= np.isin(days[offset:stop], sample_days)[:, None, None]
                local_time, lat_index, lon_index = np.nonzero(valid)
                result[f"{predictor}_valid_count"][offset:stop] = valid.sum(axis=(1, 2))
                if not local_time.size:
                    continue
                for target, source in (("X", predictor), ("LW", "LW"), ("SW", "SW")):
                    parts[predictor][target].append(fields[source].transpose(0, 2, 3, 1)[valid])
                parts[predictor]["day"].append(days[offset:stop][local_time])
                parts[predictor]["lat"].append(lat_index)
                parts[predictor]["lon"].append(lon_index)
        for predictor in ("Q", "w"):
            if not parts[predictor]["X"]:
                raise ValueError(f"{predictor}: no complete, collocated columns.")
            for name, arrays in parts[predictor].items():
                result[f"{predictor}_{name}"] = np.concatenate(arrays)
            print(f"{predictor}: {result[f'{predictor}_X'].shape[0]:,} complete profiles.", flush=True)
        result.update(plev=plev, latitudes=lat[wi], longitudes=lon, years=years,
                      days=days, time_indices=np.column_stack([time_indices[p] for p in ("w", "Q", "heat")]),
                      units_json=np.array(json.dumps(units)))
    return result


def load_columns():
    signature = source_signature()
    cache = cache_file
    if cache.exists() and not rebuild_cache:
        with np.load(cache, allow_pickle=False) as saved:
            if json.loads(str(saved["signature_json"])) != signature:
                raise ValueError(f"Cache inputs/settings changed: {cache}. Set rebuild_cache=True.")
            data = {k: saved[k] for k in saved.files if k != "signature_json"}
        print(f"Using column cache: {cache}", flush=True)
        return data, signature
    data = extract_columns()
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".writing.npz")
    np.savez_compressed(temporary, **data, signature_json=np.array(json.dumps(signature)))
    temporary.replace(cache)
    print(f"Saved column cache: {cache}", flush=True)
    return data, signature


def reference_mean(data, variable, years):
    """Time-zonal climatology per level/latitude, using these years only."""
    selected = np.isin(data["years"], years)
    if not selected.any():
        raise ValueError("No reference years selected.")
    total = data[f"sum_{variable}"][selected].sum(axis=0)
    count = data[f"count_{variable}"][selected].sum(axis=0)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def anomalies(data, predictor, years):
    lat = data[f"{predictor}_lat"]
    means = {v: reference_mean(data, v, years) for v in (predictor, "LW", "SW")}
    arrays = {}
    for target, source in (("X", predictor), ("LW", "LW"), ("SW", "SW")):
        mean = means[source][:, lat].T
        if not np.isfinite(mean).all():
            raise ValueError(f"{source}: training years lack a finite reference mean at a sampled latitude/level.")
        arrays[target] = data[f"{predictor}_{target}"].astype(float) - mean
    return arrays, means


def fit_regression(X, Y, strategy, alpha):
    scaler = StandardScaler() if strategy in ("standardized_fixed", "standardized_tuned") else "passthrough"
    model = Pipeline([("scale", scaler), ("ridge", Ridge(alpha=float(alpha), solver="svd"))])
    return model.fit(X, Y)


def native_parameters(model):
    """Return native-unit Jacobian/intercept, plus the fitted scaler statistics."""
    ridge = model.named_steps["ridge"]
    scaler = model.named_steps["scale"]
    n = ridge.coef_.shape[-1]
    if isinstance(scaler, StandardScaler):
        mean, scale = scaler.mean_, scaler.scale_
    else:
        mean, scale = np.zeros(n), np.ones(n)
    jacobian = np.atleast_2d(ridge.coef_) / scale[None, :]
    intercept = np.atleast_1d(ridge.intercept_) - jacobian @ mean
    return jacobian, intercept, mean, scale


def metrics(predicted, observed):
    predicted, observed = np.asarray(predicted).ravel(), np.asarray(observed).ravel()
    valid = np.isfinite(predicted) & np.isfinite(observed)
    predicted, observed = predicted[valid], observed[valid]
    if not observed.size:
        return dict(rmse=np.nan, bias=np.nan, r=np.nan, r2=np.nan, amplitude_ratio=np.nan, n_pairs=0)
    difference = predicted - observed
    pc, oc = predicted - predicted.mean(), observed - observed.mean()
    pn, on = np.linalg.norm(pc), np.linalg.norm(oc)
    return {
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "bias": float(difference.mean()),
        "r": float(np.clip(pc @ oc / (pn * on), -1, 1)) if pn > 0 and on > 0 else np.nan,
        "r2": float(1 - difference @ difference / (on * on)) if on > 0 else np.nan,
        "amplitude_ratio": float(pn / on) if on > 0 else np.nan,
        "n_pairs": int(observed.size),
    }


def project_response(jacobian, plev, predictor):
    """Use the original velocity inputs, 1-K Q500 input, and two heating modes."""
    z = np.linspace(0, 14000, 141)
    T = 300 - .0065 * z
    p = 1e5 * (T / 300) ** (9.81 / (287.5 * .0065))
    rho = p / (287.5 * T)
    G = np.column_stack([(np.pi / 2) * np.sin(j * np.pi * z / z[-1]) for j in (1, 2)])
    B = G * (9.81 / CP - .0065)
    if p.min() < plev.min() or p.max() > plev.max():
        raise ValueError("Pressure grid must cover the full 0-14 km projection domain.")
    if predictor == "Q":
        matches = np.flatnonzero(np.isclose(plev, 50000, rtol=0, atol=1e-6))
        if matches.size != 1:
            raise ValueError("Q projection requires exactly one 500-hPa input level.")
        inputs = np.zeros((plev.size, 1))
        inputs[int(matches[0]), 0] = CP / LV
    else:
        inputs = interp1d(p, G / (86400 * rho[:, None]), axis=0,
                          bounds_error=False, fill_value=0)(plev)
    pressure_response = jacobian @ inputs
    response = interp1d(plev, pressure_response, axis=0, bounds_error=True)(p)
    coefficients = np.linalg.lstsq(B, rho[:, None] * response, rcond=None)[0]
    reconstructed = B @ coefficients / rho[:, None]
    denominator = np.linalg.norm(rho[:, None] * response, axis=0)
    errors = np.divide(np.linalg.norm(rho[:, None] * (reconstructed - response), axis=0),
                       denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)
    return dict(z=z, p=p, rho=rho, G_stack=G, G_J_stack=B, plev=plev, input_ERA5=inputs,
                pressure_response=pressure_response, response=response,
                reconstructed=reconstructed, coefficients=coefficients, relative_error=errors)


def export_fit(root, predictor, component, model, means, years, plev, latitudes, n_samples):
    jacobian, intercept, mean, scale = native_parameters(model)
    directory = root / "Jacobian" / predictor
    directory.mkdir(parents=True, exist_ok=True)
    np.savetxt(directory / f"Jacob_{component}.txt", jacobian,
               header=f"Native units: (K/day)/(kg/kg)" if predictor == "Q"
               else "Native units: (K/day)/(m/s)")
    np.savetxt(directory / f"intercept_{component}.txt", intercept)
    np.savetxt(directory / "plev.txt", plev)
    np.savez_compressed(
        directory / f"fit_{component}.npz", jacobian=jacobian, intercept=intercept,
        scaler_mean=mean, scaler_scale=scale, predictor_reference=means[predictor],
        heating_reference=means[component], reference_years=np.asarray(years),
        latitudes=latitudes, plev=plev, n_samples=n_samples,
        alpha=model.named_steps["ridge"].alpha)
    profiles = project_response(jacobian, plev, predictor)
    projected_dir = root / "Kuang_coefficients" / predictor
    projected_dir.mkdir(parents=True, exist_ok=True)
    description = ("per K of q=(Lv/Cp)*Q500, with other humidity levels fixed" if predictor == "Q"
                   else "w(z)=G(z)/(86400*rho(z)), exactly as calc_kuang_coefficients.py")
    np.savetxt(projected_dir / f"{component}_coefficients.txt", profiles["coefficients"],
               header=f"Rows: output modes 1,2; columns: inputs; {description}")
    if predictor == "Q":
        np.savetxt(projected_dir / f"{component}_coefficients_per_kgkg.txt",
                   profiles["coefficients"] * LV / CP)
        np.savetxt(projected_dir / f"{component}_coefficients_per_gkg.txt",
                   profiles["coefficients"] * LV / CP / 1000)
    np.savez_compressed(projected_dir / f"{component}_profiles.npz", **profiles,
                        heat_capacity=CP, latent_heat=LV)
    (projected_dir / "normalization.txt").write_text(
        description + "\nHeating reconstruction: G_J_stack @ coefficient / rho, in K/day.\n"
        "Means/scales affect regression fitting only; exported Jacobians use native input units.\n")
    return profiles

# ====================================================
# 3. Parameter construction and verification
# ====================================================

def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def sampling_audit(data, fit_years):
    rows = []
    for predictor in ("Q", "w"):
        labels = year_labels(data[f"{predictor}_day"])
        for year in np.unique(labels):
            mask = labels == year
            sw = data[f"{predictor}_SW"][mask]
            rows.append(dict(
                predictor=predictor, year=int(year), selected=bool(year in fit_years),
                n_profiles=int(mask.sum()), n_dates=int(np.unique(data[f"{predictor}_day"][mask]).size),
                zero_sw_fraction=float(np.mean(np.max(np.abs(sw), axis=1) < 1e-8)),
                mean_sw_K_day=float(sw.mean()), mean_lw_K_day=float(data[f"{predictor}_LW"][mask].mean())))
    return rows


def select_years(data, years):
    """Filter raw samples and annual reference statistics to the fitting years."""
    result = dict(data)
    for predictor in ("Q", "w"):
        labels = year_labels(data[f"{predictor}_day"])
        if not np.isin(years, np.unique(labels)).all():
            raise ValueError(f"{predictor}: a requested fit year has no complete columns.")
        mask = np.isin(labels, years)
        for name in ("X", "LW", "SW", "day", "lat", "lon"):
            result[f"{predictor}_{name}"] = data[f"{predictor}_{name}"][mask]
    selected = np.isin(data["years"], years)
    result["years"] = data["years"][selected]
    for variable in VARIABLES:
        for name in ("sum", "count"):
            result[f"{name}_{variable}"] = data[f"{name}_{variable}"][selected]
    selected = np.isin(year_labels(data["days"]), years)
    for name in ("days", "time_indices", "Q_valid_count", "w_valid_count"):
        result[name] = data[name][selected]
    return result


def modal_projector(plev):
    """Linear map from a native pressure-level heating profile to J1,J2."""
    template = project_response(np.eye(plev.size), plev, "Q")
    interpolation = interp1d(plev, np.eye(plev.size), axis=0, bounds_error=True)(template["p"])
    return np.linalg.lstsq(template["G_J_stack"],
                          template["rho"][:, None] * interpolation, rcond=None)[0]


def model_input_projector(plev, predictor):
    """Map native predictor anomalies to the inputs used by the reduced model."""
    template = project_response(np.eye(plev.size), plev, predictor)
    inputs = template["input_ERA5"]
    if predictor == "Q":
        # q500 = (Lv/Cp)*Q500, in model kelvin; all other levels are ignored.
        return np.linalg.pinv(inputs)
    # Fit rho*w to the two stored velocity profiles on native pressure levels.
    # Levels outside 0-14 km have zero weight. This also recovers unit inputs
    # exactly, without introducing another interpolation of observed profiles.
    rho = interp1d(template["p"], template["rho"], bounds_error=False, fill_value=0)(plev)
    weighted_inputs = rho[:, None] * inputs
    if np.linalg.matrix_rank(weighted_inputs) != 2:
        raise ValueError("Pressure grid cannot resolve both velocity input modes.")
    return np.linalg.pinv(weighted_inputs) * rho[None, :]


def joint_loss(error_lw, error_sw):
    """Candidate x candidate losses; each candidate error is (sample, mode)."""
    left = np.mean(error_lw ** 2, axis=(1, 2))
    right = np.mean(error_sw ** 2, axis=(1, 2))
    cross = error_lw.reshape(error_lw.shape[0], -1) @ error_sw.reshape(error_sw.shape[0], -1).T
    cross /= error_lw.shape[1] * error_lw.shape[2]
    net = left[:, None] + right[None, :] + 2 * cross
    return left, right, net, (left[:, None] + right[None, :] + net) / 3


def choose_alphas(data, predictor, projector):
    labels = year_labels(data[f"{predictor}_day"])
    development = np.flatnonzero(~np.isin(labels, test_years))
    splitter = GroupKFold(n_splits=cv_folds)
    grid = sorted(set(ridge_alphas) | {1.0})
    index_one = grid.index(1.0)
    folds = []
    losses = {strategy: [] for strategy in ("native_tuned", "standardized_tuned")}
    fold_rows = []
    for fold, (train_local, valid_local) in enumerate(
            splitter.split(development, groups=labels[development])):
        train, valid = development[train_local], development[valid_local]
        train_years, valid_years = np.unique(labels[train]), np.unique(labels[valid])
        arrays, _ = anomalies(data, predictor, train_years)
        modal = {component: arrays[component] @ projector.T for component in ("LW", "SW")}
        target = np.concatenate([modal[c][train] for c in ("LW", "SW")], axis=1)
        folds.append((train, valid, train_years, valid_years))
        print(f"{predictor}: modal CV fold {fold+1}/{cv_folds}, validate "
              f"{year_string(valid_years)}.", flush=True)
        for strategy in losses:
            error_lw, error_sw = [], []
            for alpha in grid:
                # Ridge is linear in its targets. Fitting modal targets here is
                # exactly equivalent to projecting full-profile Ridge predictions.
                model = fit_regression(arrays["X"][train], target, strategy, alpha)
                prediction = model.predict(arrays["X"][valid])
                error_lw.append(prediction[:, :2] - modal["LW"][valid])
                error_sw.append(prediction[:, 2:] - modal["SW"][valid])
            left, right, net, total = joint_loss(np.asarray(error_lw), np.asarray(error_sw))
            losses[strategy].append((left, right, net, total))
            for i, alpha_lw in enumerate(grid):
                for j, alpha_sw in enumerate(grid):
                    fold_rows.append(dict(
                        predictor=predictor, strategy=strategy, fold=fold,
                        training_years=year_string(train_years),
                        validation_years=year_string(valid_years),
                        alpha_LW=alpha_lw, alpha_SW=alpha_sw,
                        modal_mse_LW=float(left[i]), modal_mse_SW=float(right[j]),
                        modal_mse_NET=float(net[i, j]), joint_loss=float(total[i, j])))
    chosen = {"native_fixed": (1.0, 1.0)}
    summary = []
    candidate_indices = [i for i, alpha in enumerate(grid) if alpha in ridge_alphas]
    for strategy, values in losses.items():
        average = np.mean([value[3] for value in values], axis=0)
        restricted = average[np.ix_(candidate_indices, candidate_indices)]
        local_i, local_j = np.unravel_index(np.argmin(restricted), restricted.shape)
        best_i, best_j = candidate_indices[local_i], candidate_indices[local_j]
        chosen[strategy] = (grid[best_i], grid[best_j])
        for i in candidate_indices:
            for j in candidate_indices:
                fold_loss = np.array([value[3][i, j] for value in values])
                summary.append(dict(
                    predictor=predictor, strategy=strategy, alpha_LW=grid[i], alpha_SW=grid[j],
                    modal_mse_LW=float(np.mean([value[0][i] for value in values])),
                    modal_mse_SW=float(np.mean([value[1][j] for value in values])),
                    modal_mse_NET=float(np.mean([value[2][i, j] for value in values])),
                    joint_loss=float(fold_loss.mean()),
                    fold_standard_error=float(fold_loss.std(ddof=1) / np.sqrt(len(values))),
                    selected=bool(i == best_i and j == best_j)))
        for component, alpha in zip(("LW", "SW"), chosen[strategy]):
            if alpha in (min(ridge_alphas), max(ridge_alphas)):
                print(f"{predictor} {strategy} {component}: optimum alpha={alpha:g} "
                      "is on the supplied grid boundary.", flush=True)
    # Record the fixed baseline in the same scoring coordinates.
    fixed = losses["native_tuned"]
    summary.append(dict(
        predictor=predictor, strategy="native_fixed", alpha_LW=1., alpha_SW=1.,
        modal_mse_LW=float(np.mean([v[0][index_one] for v in fixed])),
        modal_mse_SW=float(np.mean([v[1][index_one] for v in fixed])),
        modal_mse_NET=float(np.mean([v[2][index_one, index_one] for v in fixed])),
        joint_loss=float(np.mean([v[3][index_one, index_one] for v in fixed])),
        fold_standard_error=float(np.std([v[3][index_one, index_one] for v in fixed], ddof=1)
                                  / np.sqrt(len(fixed))), selected=True))
    return chosen, folds, fold_rows, summary


def parameter_dictionary(profiles):
    values = {}
    for component in ("LW", "SW"):
        q = profiles["Q", component]["coefficients"][:, 0]
        w = profiles["w", component]["coefficients"]
        values.update({f"beta1_{component}": float(q[0]), f"beta2_{component}": float(q[1]),
                       f"alpha11_{component}": float(w[0, 0]), f"alpha12_{component}": float(w[0, 1]),
                       f"alpha21_{component}": float(w[1, 0]), f"alpha22_{component}": float(w[1, 1])})
    return values


def existing_parameters(path):
    """Read numeric Radiation dataclass defaults without importing model code."""
    if not path.exists():
        return {}
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Radiation":
            values = {}
            for entry in node.body:
                if isinstance(entry, ast.AnnAssign) and isinstance(entry.target, ast.Name):
                    try:
                        value = ast.literal_eval(entry.value)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(value, (int, float)):
                        values[entry.target.id] = float(value)
            return values
    raise ValueError(f"No Radiation class found in {path}.")


def coefficient_rows(predictor, component, coefficients, strategy, partition, **extra):
    return [dict(predictor=predictor, component=component, strategy=strategy, partition=partition,
                 output_mode=output+1, input_mode=input_mode+1,
                 coefficient=float(coefficients[output, input_mode]), **extra)
            for output in range(coefficients.shape[0]) for input_mode in range(coefficients.shape[1])]


def weighted_native_jacobians(X, Y, alphas, weights):
    """One weighted standardized multi-output fit, with separate LW/SW penalties."""
    scaler = StandardScaler().fit(X, sample_weight=weights)
    standardized = scaler.transform(X)
    nlevel = Y.shape[1] // 2
    ridge = Ridge(alpha=np.repeat(np.asarray(alphas), nlevel), solver="svd").fit(
        standardized, Y, sample_weight=weights)
    return ridge.coef_ / scaler.scale_[None, :]


def bootstrap_coefficients(data, predictor, alphas, projector):
    years = data["years"]
    arrays, _ = anomalies(data, predictor, years)
    X = arrays["X"]
    Y = np.concatenate([arrays[c] for c in ("LW", "SW")], axis=1)
    blocks, membership = np.unique(data[f"{predictor}_day"].astype("datetime64[M]"), return_inverse=True)
    if blocks.size < 3:
        raise ValueError("Need at least three occupied calendar-month blocks for bootstrap uncertainty.")
    rng = np.random.default_rng(random_seed + (0 if predictor == "Q" else 1))
    nlevel = data["plev"].size
    inputs = project_response(np.eye(nlevel), data["plev"], predictor)["input_ERA5"]
    results = []
    for replicate in range(bootstrap_samples):
        multiplicity = np.bincount(rng.integers(0, blocks.size, size=blocks.size), minlength=blocks.size)
        weights = multiplicity[membership].astype(float)
        J = weighted_native_jacobians(X, Y, alphas, weights)
        component_coefficients = [projector @ J[i*nlevel:(i+1)*nlevel] @ inputs for i in range(2)]
        results.append(np.stack([*component_coefficients,
                                 component_coefficients[0] + component_coefficients[1]]))
        if (replicate + 1) % 50 == 0 or replicate + 1 == bootstrap_samples:
            print(f"{predictor}: calendar-month coefficient bootstrap {replicate+1}/{bootstrap_samples}.", flush=True)
    return np.asarray(results), blocks


def prediction_rows(predictor, strategy, alphas, prediction, observed, projector):
    rows = []
    for component in COMPONENTS:
        for space in ("profile", "modal"):
            predicted = prediction[component]
            target = observed[component]
            if space == "modal":
                predicted, target = predicted @ projector.T, target @ projector.T
            rows.append(dict(
                predictor=predictor, strategy=strategy, component=component, space=space,
                alpha_LW=alphas[0], alpha_SW=alphas[1],
                **metrics(predicted, target)))
    return rows


def parameterization_rows(predictor, strategy, alphas, prediction, observed, projector):
    """Score the exported reduced form in heating-mode coordinates."""
    return [dict(predictor=predictor, strategy=strategy, component=component, space="modal",
                 alpha_LW=alphas[0], alpha_SW=alphas[1],
                 **metrics(prediction[component], observed[component] @ projector.T))
            for component in COMPONENTS]


VERIFICATION_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 16, "mathtext.fontset": "dejavusans",
    "axes.labelsize": 17, "axes.titlesize": 17, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#667085", "axes.labelcolor": "#243447",
    "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.color": "#475467", "ytick.color": "#475467", "figure.facecolor": "white",
    "figure.dpi": 120, "savefig.dpi": 300,
}


def plot_jacobians(root):
    """Plot native-unit Jacobians with a clipped scale focused near 500 hPa."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    # Keep the matrix figures consistent with the original verification plots.
    with plt.rc_context(VERIFICATION_STYLE):
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#E9EDF2")
        for predictor in ("Q", "w"):
            figure_dir = figure_root / "Jacobian" / predictor / root.parent.name / root.name
            figure_dir.mkdir(parents=True, exist_ok=True)
            directory = root / PRIMARY / "final" / "Jacobian" / predictor
            pressure_hpa = np.loadtxt(directory / "plev.txt", ndmin=1) / 100
            matrices = [np.loadtxt(directory / f"Jacob_{c}.txt", ndmin=2) for c in ("LW", "SW")]
            if any(J.shape != (pressure_hpa.size, pressure_hpa.size) or not np.isfinite(J).all()
                   for J in matrices):
                raise ValueError("Jacobian matrices must be finite and match the pressure levels.")
            limit = jacobian_color_limits[predictor]
            if limit is None:
                peak = max(float(np.max(np.abs(J))) for J in matrices)
                step = 10. ** np.floor(np.log10(peak)) / 2 if peak > 0 else 1.
                limit = float(np.ceil(peak / step) * step) if peak > 0 else 1.
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError("Jacobian color limits must be positive and finite, or None.")
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit)
            below = any(np.any(J < -limit) for J in matrices)
            above = any(np.any(J > limit) for J in matrices)
            extend = "both" if below and above else "min" if below else "max" if above else "neither"
            index = np.arange(pressure_hpa.size)
            labels = [f"{value:g}" for value in pressure_hpa]
            predictor_label = "specific-humidity" if predictor == "Q" else "vertical-velocity"
            jacobian_label = (r"$\partial Q_i / \partial q_j$  [(K day$^{-1}$) / (kg kg$^{-1}$)]"
                              if predictor == "Q" else
                              r"$\partial Q_i / \partial w_j$  [(K day$^{-1}$) / (m s$^{-1}$)]")
            fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.4), sharey=True, layout="constrained")
            for ax, J, title in zip(axes, matrices, ("(a) Longwave", "(b) Shortwave")):
                mesh = ax.imshow(J, cmap=cmap, norm=norm, interpolation="nearest",
                                 origin="upper", aspect="equal")
                ax.set_xlim(pressure_hpa.size - .5, -.5)
                ax.set_ylim(pressure_hpa.size - .5, -.5)
                ax.set_xticks(index, labels, rotation=55, ha="right", rotation_mode="anchor")
                ax.set_yticks(index, labels)
                for tick, pressure in zip(ax.get_xticklabels(), pressure_hpa):
                    if np.isclose(pressure, 500.):
                        tick.set_fontweight("bold")
                for tick, pressure in zip(ax.get_yticklabels(), pressure_hpa):
                    if np.isclose(pressure, 500.):
                        tick.set_fontweight("bold")
                ax.tick_params(axis="both", which="major", length=0, labelsize=14)
                ax.set_xticks(np.arange(-.5, pressure_hpa.size, 1), minor=True)
                ax.set_yticks(np.arange(-.5, pressure_hpa.size, 1), minor=True)
                ax.grid(which="minor", color="white", lw=.45, alpha=.55)
                ax.tick_params(which="minor", bottom=False, left=False)
                ax.plot(index, index, color="#475467", ls=":", lw=1.1, alpha=.75)
                ax.set_xlabel(f"Input {predictor_label} pressure (hPa)", labelpad=10)
                ax.set_title(title, pad=12)
                ax.text(.98, 1.025, f"max |J| = {np.max(np.abs(J)):.3g}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=14, color="#667085")
            axes[0].set_ylabel("Heating-response pressure (hPa)", labelpad=10)
            colorbar = fig.colorbar(mesh, ax=axes, orientation="horizontal", shrink=.73,
                                    pad=.05, fraction=.045, aspect=42, extend=extend,
                                    ticks=np.linspace(-limit, limit, 5))
            colorbar.set_label(jacobian_label, labelpad=7)
            if below or above:
                colorbar.ax.set_title("Values beyond the color limits are saturated", fontsize=12,
                                      fontweight="normal", color="#667085", pad=8)
            colorbar.outline.set_visible(False)
            fig.savefig(figure_dir / "Jacobian.png", bbox_inches="tight", facecolor="white")
            plt.close(fig)


def plot_verification_field(figure_dir, component, longitude, pressure_hpa,
                            predicted_mean, observed_mean, prediction, observation, norm, title,
                            relative_longitude=False):
    """Match the original LW/SW overlay and mean-profile verification layout."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig = plt.figure(figsize=(14.8, 6.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1., .045), width_ratios=(3.6, 1.15), hspace=.12)
    ax = fig.add_subplot(grid[0, 0])
    profile_ax = fig.add_subplot(grid[0, 1], sharey=ax)
    mesh = ax.pcolormesh(longitude, pressure_hpa, np.ma.masked_invalid(predicted_mean),
                         cmap="RdBu_r", norm=norm, shading="nearest", rasterized=True)
    finite = observed_mean[np.isfinite(observed_mean)]
    if finite.size and finite.min() < finite.max():
        interval = observation_contour_interval
        if relative_longitude:
            if not np.isfinite(interval) or interval <= 0:
                raise ValueError("Observation contour interval must be positive and finite.")
            levels = interval * np.arange(np.floor(finite.min() / interval),
                                           np.ceil(finite.max() / interval) + 1)
        else:
            bound = float(np.max(np.abs(finite)))
            levels = MaxNLocator(nbins=8, symmetric=True, steps=[1, 2, 5, 10]).tick_values(-bound, bound)
        levels = levels[~np.isclose(levels, 0.) & (levels > finite.min()) & (levels < finite.max())]
        stride = 3 if relative_longitude else 1
        if levels.size and longitude[::stride].size >= 2:
            major = (np.isclose(levels / (2 * interval), np.round(levels / (2 * interval)))
                     if relative_longitude else np.ones(levels.size, dtype=bool))
            contours = ax.contour(longitude[::stride], pressure_hpa,
                                  np.ma.masked_invalid(observed_mean[:, ::stride]),
                                  levels=levels, colors="#202020",
                                  linewidths=np.where(major, 1., .6) if relative_longitude else 1.15,
                                  linestyles=["dashed" if value < 0 else "solid" for value in levels])
            labels = levels[major] if major.any() else levels
            ax.clabel(contours, levels=labels, inline=True, fontsize=10, fmt="%.2f", inline_spacing=4)
        if relative_longitude and finite.min() < 0 < finite.max() and longitude[::stride].size >= 2:
            ax.contour(longitude[::stride], pressure_hpa, np.ma.masked_invalid(observed_mean[:, ::stride]),
                       levels=[0.], colors="#667085", linewidths=.7, linestyles=":")
    if relative_longitude:
        ax.set(xlim=comparison_window, xlabel="Relative longitude (°)", ylabel="Pressure (hPa)")
        ax.set_xticks(np.linspace(*comparison_window, 5))
        ax.axvline(0., color="#475467", ls=":", lw=1., alpha=.8)
        ax.text(.98, .03, f"Observed contours: {observation_contour_interval:g} K/day",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=11, color="#243447",
                zorder=10, bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
    else:
        ax.set(xlim=(0, 360), xlabel="Longitude (°E)", ylabel="Pressure (hPa)")
        ax.set_xticks(np.arange(0, 361, 60))
    ax.set_title("(a) Prediction (shading), observation (contours)", fontsize=16, pad=12)
    score = metrics(prediction, observation)
    annotation = (f"Pattern r = {score['r']:.3f}" if relative_longitude else
                  f"Held-out column r = {score['r']:.3f}\n"
                  f"$R^2$ = {score['r2']:.3f}; RMSE = {score['rmse']:.3f} K/day")
    ax.text(.02, .04, annotation,
            transform=ax.transAxes, fontsize=13, color="#243447", va="bottom", zorder=10,
            bbox=dict(boxstyle="round,pad=.4", facecolor="white", edgecolor="#D0D5DD", alpha=.94))
    valid = np.isfinite(prediction) & np.isfinite(observation)
    count = valid.sum(axis=0)
    predicted_profile = np.divide(np.where(valid, prediction, 0).sum(axis=0), count,
                                  out=np.full(pressure_hpa.size, np.nan), where=count > 0)
    observed_profile = np.divide(np.where(valid, observation, 0).sum(axis=0), count,
                                 out=np.full(pressure_hpa.size, np.nan), where=count > 0)
    profile_ax.axvline(0., color="#98A2B3", ls=":", lw=1.)
    profile_ax.fill_betweenx(pressure_hpa, observed_profile, predicted_profile, color="#98A2B3", alpha=.2)
    profile_ax.plot(observed_profile, pressure_hpa, color="#243447", lw=2, marker="o", ms=3, label="Observed")
    profile_ax.plot(predicted_profile, pressure_hpa, color="#D55E00", lw=2, ls="--", marker="s", ms=3,
                    label="Predicted")
    profile_ax.set_title("(b) Longitude mean" if relative_longitude else "(b) Mean profile", fontsize=16, pad=12)
    profile_ax.set_xlabel(r"Heating (K day$^{-1}$)")
    profile_ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    profile_ax.grid(color="#D0D5DD", lw=.6, alpha=.55)
    profile_ax.tick_params(labelleft=False)
    for panel in (ax, profile_ax):
        panel.set_ylim(pressure_hpa.max(), pressure_hpa.min())
        panel.set_yticks(np.arange(100, 1001, 100))
    legend_ax = fig.add_subplot(grid[1, 1])
    legend_ax.set_axis_off()
    legend_ax.legend(*profile_ax.get_legend_handles_labels(), loc="center", ncol=2, fontsize=13)
    colorbar = fig.colorbar(mesh, cax=fig.add_subplot(grid[1, 0]), orientation="horizontal")
    colorbar.set_label(r"Predicted heating-rate anomaly (K day$^{-1}$)", labelpad=5)
    colorbar.locator = MaxNLocator(nbins=7, symmetric=True)
    colorbar.update_ticks()
    colorbar.outline.set_visible(False)
    fig.suptitle(title, fontsize=15)
    fig.savefig(figure_dir / f"{component}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_verification_scatter(figure_dir, stem, prediction, observation, units, title, percentile_zoom=True):
    """Use finite pairs; retain the original full-range axes for composite checks."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    # Scores retain every pair, including extremes outside the displayed limits.
    pairs = {}
    for component in ("LW", "SW"):
        valid = np.isfinite(prediction[component]) & np.isfinite(observation[component])
        pairs[component] = (prediction[component][valid], observation[component][valid])
    bounds = [np.percentile(values, [.5, 99.5] if percentile_zoom else [0, 100])
              for pair in pairs.values() for values in pair if values.size]
    lower, upper = (min(v[0] for v in bounds), max(v[1] for v in bounds)) if bounds else (-1., 1.)
    padding = .06 * (upper - lower) if upper > lower else .1 * max(abs(lower), 1.)
    limits = (lower - padding, upper + padding)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.9), sharex=True, sharey=True, layout="constrained")
    densities = []
    for ax, component, label in zip(axes, ("LW", "SW"), ("(a) Longwave", "(b) Shortwave")):
        predicted, observed = pairs[component]
        score = metrics(predicted, observed)
        densities.append(ax.hexbin(observed, predicted, gridsize=46, mincnt=1,
                                   extent=(*limits, *limits), cmap="viridis", linewidths=0, rasterized=True))
        shown = np.mean((observed >= limits[0]) & (observed <= limits[1])
                        & (predicted >= limits[0]) & (predicted <= limits[1])) if observed.size else np.nan
        ax.plot(limits, limits, color="#475467", ls="--", lw=1.2, label="1:1 agreement")
        ax.axhline(0., color="#98A2B3", lw=.5, alpha=.5)
        ax.axvline(0., color="#98A2B3", lw=.5, alpha=.5)
        ax.set(xlim=limits, ylim=limits, aspect="equal", xlabel=f"Observed {units}")
        ax.set_title(label, pad=12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.legend(loc="lower right", fontsize=13)
        annotation = (f"Pattern r = {score['r']:.3f}\n$R^2$ = {score['r2']:.3f}\nRMSE = {score['rmse']:.3f}\n"
                      f"Bias = {score['bias']:.3f}\n"
                      rf"$\sigma_P / \sigma_O$ = {score['amplitude_ratio']:.3f}"
                      f"\nN = {score['n_pairs']:,}")
        if percentile_zoom:
            annotation += f"\nShown = {shown:.1%} (axes zoom)"
        ax.text(.04, .96, annotation, transform=ax.transAxes, ha="left", va="top", fontsize=13,
                linespacing=1.35, color="#243447",
                bbox=dict(boxstyle="round,pad=.55", facecolor="white", edgecolor="#D0D5DD", alpha=.96))
    max_count = max((float(d.get_array().max()) for d in densities if d.get_array().size), default=2.)
    for density in densities:
        density.set_norm(LogNorm(vmin=1., vmax=max(2., max_count)))
    colorbar = fig.colorbar(densities[0], ax=axes, shrink=.82, pad=.025, aspect=30)
    colorbar.set_label("Paired values per hexagon")
    colorbar.outline.set_visible(False)
    axes[0].set_ylabel(f"Predicted {units}")
    caption = "\nScores use all pairs; axes use a 0.5–99.5 percentile zoom" if percentile_zoom else ""
    fig.suptitle(title + caption, fontsize=14)
    fig.savefig(figure_dir / f"{stem}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_prediction_verification(root, data):
    """Apply final native-unit Jacobians to the original saved composite profiles."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plev = np.loadtxt(composite_dir / "plev.txt", ndmin=1)
    if plev.shape != data["plev"].shape or not np.allclose(plev, data["plev"]):
        raise ValueError("Composite pressure levels must match the fitted Jacobians.")
    longitudes = data["longitudes"]
    if longitudes.size < 2 or not np.allclose(np.diff(longitudes), longitudes[1] - longitudes[0]):
        raise ValueError("Composite verification needs a uniformly spaced longitude grid.")
    relative_lon = (np.arange(longitudes.size) - longitudes.size // 2) * (longitudes[1] - longitudes[0])
    window = (relative_lon >= comparison_window[0]) & (relative_lon <= comparison_window[1])
    if not window.any():
        raise ValueError("No composite longitude points in the verification window.")
    expected = (plev.size, longitudes.size)
    observation = {c: np.loadtxt(composite_dir / f"{c}_composite.txt", ndmin=2) for c in ("LW", "SW")}
    if any(field.shape != expected for field in observation.values()):
        raise ValueError("Heating composites must match the pressure and longitude grids.")
    config = json.loads((root / "run_config.json").read_text())
    rows = []
    with plt.rc_context(VERIFICATION_STYLE):
        for predictor in ("Q", "w"):
            composite = np.loadtxt(composite_dir / f"{predictor}_composite.txt", ndmin=2)
            if composite.shape != expected:
                raise ValueError(f"{predictor} composite must match the pressure and longitude grids.")
            directory = root / PRIMARY / "final" / "Jacobian" / predictor
            model_pressure = np.loadtxt(directory / "plev.txt", ndmin=1)
            if model_pressure.shape != plev.shape or not np.allclose(model_pressure, plev):
                raise ValueError("Composite pressure levels must match the fitted Jacobians.")
            figure_dir = figure_root / "Jacobian" / predictor / root.parent.name / root.name
            figure_dir.mkdir(parents=True, exist_ok=True)
            prediction = {}
            for component in ("LW", "SW"):
                jacobian = np.loadtxt(directory / f"Jacob_{component}.txt", ndmin=2)
                # The composites are already anomalies in native kg/kg or m/s.
                # Match the original verification: J @ profile, without intercept
                # or another climatology subtraction or humidity conversion.
                prediction[component] = jacobian @ composite
                np.savetxt(directory / f"{component}_prediction.txt", prediction[component])
            np.savetxt(directory / "relative_longitude.txt", relative_lon)
            predicted_window = {c: prediction[c][:, window] for c in ("LW", "SW")}
            observed_window = {c: observation[c][:, window] for c in ("LW", "SW")}
            peaks = [np.max(np.abs(values[np.isfinite(values)])) for values in predicted_window.values()
                     if np.isfinite(values).any()]
            peak = max(peaks, default=0.)
            step = 10. ** np.floor(np.log10(peak)) / 2 if peak > 0 else 1.
            limit = float(np.ceil(peak / step) * step) if peak > 0 else 1.
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit)
            for component, stem in (("LW", "Longwave"), ("SW", "Shortwave")):
                if make_plots:
                    plot_verification_field(
                        figure_dir, stem, relative_lon[window], plev / 100,
                        predicted_window[component], observed_window[component],
                        predicted_window[component].T, observed_window[component].T, norm,
                        f"{predictor} → {stem}: saved-composite verification, final {year_string(config['fit_years'])}",
                        relative_longitude=True)
                rows.append(dict(predictor=predictor, component=component, verification="saved_composite",
                                 fit_years=year_string(config["fit_years"]), intercept_applied=False,
                                 longitude_min=comparison_window[0], longitude_max=comparison_window[1],
                                 **metrics(predicted_window[component], observed_window[component])))
            if make_plots:
                plot_verification_scatter(
                    figure_dir, "LW_SW_prediction_scatter", predicted_window, observed_window,
                    r"heating anomaly (K day$^{-1}$)", f"{predictor}: saved-composite verification; no intercept",
                    percentile_zoom=False)
            write_csv(directory / "verification_metrics.csv", [r for r in rows if r["predictor"] == predictor])
    write_csv(root / "composite_verification_metrics.csv", rows)


def plot_holdout_verification(root, data):
    """Verify saved evaluation fits against all held-out columns, without refitting."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    config = json.loads((root / "run_config.json").read_text())
    evaluation_years = config["test_years"]
    with np.load(root / "modal_projection.npz") as saved:
        projector = saved["projector"]
    with np.load(root / "model_input_projection.npz") as saved:
        input_projectors = {p: saved[p] for p in ("Q", "w")}
    rows = []
    with plt.rc_context(VERIFICATION_STYLE):
        for predictor in ("Q", "w"):
            figure_dir = figure_root / "Jacobian" / predictor / root.parent.name / root.name / "heldout"
            figure_dir.mkdir(parents=True, exist_ok=True)
            selected = np.isin(year_labels(data[f"{predictor}_day"]), evaluation_years)
            latitude = data[f"{predictor}_lat"][selected]
            directory = root / PRIMARY / "evaluation"
            prediction, observation, reduced = {}, {}, {}
            for component in ("LW", "SW"):
                with np.load(directory / "Jacobian" / predictor / f"fit_{component}.npz") as fit:
                    X = data[f"{predictor}_X"][selected].astype(float) - fit["predictor_reference"][:, latitude].T
                    observation[component] = (data[f"{predictor}_{component}"][selected].astype(float)
                                              - fit["heating_reference"][:, latitude].T)
                    prediction[component] = X @ fit["jacobian"].T + fit["intercept"]
                    training_years = fit["reference_years"]
                    plev = fit["plev"]
                coefficients = np.loadtxt(directory / "Kuang_coefficients" / predictor
                                           / f"{component}_coefficients.txt", ndmin=2)
                reduced[component] = (X @ input_projectors[predictor].T) @ coefficients.T
            modal_observation = {c: observation[c] @ projector.T for c in ("LW", "SW")}
            width = verification_longitude_width
            longitude = (np.arange(round(360 / width)) + .5) * width
            sample_lon = data["longitudes"][data[f"{predictor}_lon"][selected]] % 360
            bins = np.floor(sample_lon / width).astype(int)
            count = np.bincount(bins, minlength=longitude.size)
            mean_fields = {}
            for label, fields in (("prediction", prediction), ("observation", observation)):
                mean_fields[label] = {component: np.stack([
                    np.divide(np.bincount(bins, weights=values[:, level], minlength=longitude.size), count,
                              out=np.full(longitude.size, np.nan), where=count > 0)
                    for level in range(plev.size)]) for component, values in fields.items()}
            peak = max(float(np.nanmax(np.abs(field))) for field in mean_fields["prediction"].values())
            norm = TwoSlopeNorm(vmin=-max(peak, 1e-12), vcenter=0., vmax=max(peak, 1e-12))
            period = year_string(evaluation_years)
            for component, stem in (("LW", "Longwave"), ("SW", "Shortwave")):
                plot_verification_field(
                    figure_dir, stem, longitude, plev / 100, mean_fields["prediction"][component],
                    mean_fields["observation"][component], prediction[component], observation[component], norm,
                    f"{predictor} → {stem}: {width:g}° longitude means, held-out {period}")
            plot_verification_scatter(figure_dir, "LW_SW_prediction_scatter", prediction, observation,
                                      r"heating anomaly (K day$^{-1}$)",
                                      f"{predictor}: full-profile regression, held-out {period}")
            plot_verification_scatter(figure_dir, "LW_SW_parameterization_scatter", reduced, modal_observation,
                                      "heating-mode amplitude", f"{predictor}: reduced model, held-out {period}; modes 1–2 pooled")
            for model, space, estimated, observed in (
                    ("full_profile_regression", "profile", prediction, observation),
                    ("reduced_parameterization", "modal", reduced, modal_observation)):
                estimated["NET"], observed["NET"] = estimated["LW"] + estimated["SW"], observed["LW"] + observed["SW"]
                for component in COMPONENTS:
                    rows.append(dict(predictor=predictor, model=model, space=space, component=component,
                                     training_years=year_string(training_years), test_years=period,
                                     n_profiles=int(selected.sum()), **metrics(estimated[component], observed[component])))
    write_csv(root / "prediction_verification_metrics.csv", rows)


def plot_parameterization_metrics(root, full_rows, reduced_rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure_dir = figure_root / "Radiation_parameterization" / root.parent.name / root.name
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for row, predictor in enumerate(("Q", "w")):
        for col, component in enumerate(COMPONENTS):
            values = [next(r["rmse"] for r in rows if r["predictor"] == predictor
                           and r["strategy"] == PRIMARY and r["component"] == component
                           and r["space"] == "modal") for rows in (full_rows, reduced_rows)]
            axes[row, col].bar(range(2), values, color=("#0072B2", "#D55E00"))
            axes[row, col].set(title=f"{predictor} → {component}", xticks=[0, 1],
                               xticklabels=["Full predictor profile", "Reduced model inputs"],
                               ylabel="RMSE [modal heating units]")
    fig.suptitle("Held-out heating: full regression and exported reduced parameterization")
    fig.savefig(figure_dir / "parameterization_holdout.png", dpi=180)
    plt.close(fig)


def make_figures(root, holdout_rows, profiles, interval_rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    colors = dict(zip(STRATEGIES, ("#555555", "#0072B2", "#D55E00")))
    figure_dir = figure_root / "Radiation_parameterization" / root.parent.name / root.name
    figure_dir.mkdir(parents=True, exist_ok=True)
    for space in ("profile", "modal"):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        for row, predictor in enumerate(("Q", "w")):
            for col, component in enumerate(COMPONENTS):
                ax = axes[row, col]
                values = [next(r["rmse"] for r in holdout_rows if r["predictor"] == predictor
                               and r["strategy"] == strategy and r["component"] == component
                               and r["space"] == space) for strategy in STRATEGIES]
                ax.bar(range(3), values, color=[colors[s] for s in STRATEGIES])
                ax.set_xticks(range(3), ("Fixed", "Native tuned", "Standardized"), rotation=15)
                ax.set(title=f"{predictor} → {component}", ylabel="RMSE [K/day]" if space == "profile"
                       else "RMSE [modal heating units]")
        fig.suptitle(f"{year_string(test_years)} evaluation: {space}")
        fig.savefig(figure_dir / f"holdout_{space}.png", dpi=180)
        plt.close(fig)
    for predictor in ("Q", "w"):
        ninputs = 1 if predictor == "Q" else 2
        fig, axes = plt.subplots(3, ninputs, figsize=(6*ninputs, 11), squeeze=False, layout="constrained")
        for row, component in enumerate(COMPONENTS):
            for col in range(ninputs):
                ax = axes[row, col]
                for strategy in STRATEGIES:
                    p = profiles[predictor, strategy, component]
                    ax.plot(p["response"][:, col], p["z"]/1000, color=colors[strategy], label=strategy)
                    ax.plot(p["reconstructed"][:, col], p["z"]/1000, "--", color=colors[strategy])
                ax.set(title=f"{component}, input {col+1}", xlabel="Heating response [K/day]",
                       ylabel="Height [km]")
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Final 1-K Q500 responses" if predictor == "Q" else "Final original velocity-mode responses")
        fig.savefig(figure_dir / f"{predictor}_unit_responses.png", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, component in zip(axes, COMPONENTS):
        rows = [r for r in interval_rows if r["predictor"] == "Q" and r["component"] == component]
        for row in rows:
            x = row["output_mode"]
            ax.plot([x, x], [row["lower_2_5"], row["upper_97_5"]], color="#0072B2", linewidth=2)
            ax.plot(x, row["estimate"], "o", color="#D55E00")
        ax.set(title=f"Q → {component}", xticks=[1, 2], xlabel="Output mode",
               ylabel="Coefficient per K of model moisture")
        ax.axhline(0, color=".5", linewidth=.7)
    fig.suptitle("Final standardized coefficients; 95% conditional month-block bootstrap intervals")
    fig.savefig(figure_dir / "Q_coefficient_intervals.png", dpi=180)
    plt.close(fig)


def run(data, signature):
    fit_years = list(range(int(str(start_date)[:4]), int(str(end_date)[:4]) + 1))
    sampling = sampling_audit(data, fit_years)
    filtered = select_years(data, fit_years)
    projector = modal_projector(filtered["plev"])
    root = output_root / run_name
    root.mkdir(parents=True, exist_ok=False)
    write_csv(root / "sampling_by_year.csv", sampling)
    write_csv(root / "date_mapping.csv", [
        dict(date=str(day), w_time_idx=int(indices[0]), Q_time_idx=int(indices[1]),
             cloudsat_time_idx=int(indices[2]), n_valid_Q=int(q_count), n_valid_w=int(w_count))
        for day, indices, q_count, w_count in zip(filtered["days"], filtered["time_indices"],
                                                 filtered["Q_valid_count"], filtered["w_valid_count"])])
    np.savez_compressed(root / "modal_projection.npz", projector=projector, plev=filtered["plev"])
    input_projectors = {p: model_input_projector(filtered["plev"], p) for p in ("Q", "w")}
    np.savez_compressed(root / "model_input_projection.npz", plev=filtered["plev"],
                        Q=input_projectors["Q"], w=input_projectors["w"])
    holdout_rows, annual_rows, cv_fold_rows, cv_summary = [], [], [], []
    reduced_rows, reduced_annual_rows, projection_rows = [], [], []
    coefficient_table, stability, intervals = [], [], []
    final_profiles, primary_profiles, alpha_export = {}, {}, {}
    for predictor in ("Q", "w"):
        labels = year_labels(filtered[f"{predictor}_day"])
        test = np.isin(labels, test_years)
        train = ~test
        development_years = np.unique(labels[train])
        if not test.any() or development_years.size < cv_folds:
            raise ValueError(f"{predictor}: insufficient development or test years.")
        print(f"\n{predictor}: {train.sum():,} development columns on "
              f"{np.unique(filtered[f'{predictor}_day'][train]).size} dates; {test.sum():,} "
              f"test columns on {np.unique(filtered[f'{predictor}_day'][test]).size} dates.", flush=True)
        chosen, folds, scores, summary = choose_alphas(filtered, predictor, projector)
        cv_fold_rows.extend(scores)
        cv_summary.extend(summary)
        arrays, means = anomalies(filtered, predictor, development_years)
        full, full_means = anomalies(filtered, predictor, filtered["years"])
        observed = {component: arrays[component][test] for component in ("LW", "SW")}
        observed["NET"] = observed["LW"] + observed["SW"]
        model_inputs = arrays["X"][test] @ input_projectors[predictor].T
        for baseline in ("zero_anomaly", "training_mean"):
            prediction = {component: np.broadcast_to(
                np.zeros(filtered["plev"].size) if baseline == "zero_anomaly"
                else arrays[component][train].mean(axis=0), observed[component].shape)
                for component in ("LW", "SW")}
            prediction["NET"] = prediction["LW"] + prediction["SW"]
            holdout_rows.extend(prediction_rows(predictor, baseline, ("", ""), prediction, observed, projector))
        for strategy in STRATEGIES:
            alphas = chosen[strategy]
            alpha_export[f"{predictor}/{strategy}"] = dict(zip(("LW", "SW"), alphas))
            prediction = {}
            reduced_prediction = {}
            for component, alpha in zip(("LW", "SW"), alphas):
                model = fit_regression(arrays["X"][train], arrays[component][train], strategy, alpha)
                prediction[component] = model.predict(arrays["X"][test])
                evaluation_profile = export_fit(
                    root / strategy / "evaluation", predictor, component, model, means, development_years,
                    filtered["plev"], filtered["latitudes"], int(train.sum()))
                coefficient_table.extend(coefficient_rows(
                    predictor, component, evaluation_profile["coefficients"], strategy, "evaluation"))
                # Match the reduced dynamical model: apply its coefficients to
                # Q500 or the two w amplitudes, without a regression intercept.
                reduced_prediction[component] = model_inputs @ evaluation_profile["coefficients"].T
                final = fit_regression(full["X"], full[component], strategy, alpha)
                final_profile = export_fit(
                    root / strategy / "final", predictor, component, final, full_means, filtered["years"],
                    filtered["plev"], filtered["latitudes"], full["X"].shape[0])
                final_profiles[predictor, strategy, component] = final_profile
                coefficient_table.extend(coefficient_rows(
                    predictor, component, final_profile["coefficients"], strategy, "final"))
                for partition, profile in (("evaluation", evaluation_profile), ("final", final_profile)):
                    for index, error in enumerate(profile["relative_error"]):
                        projection_rows.append(dict(
                            predictor=predictor, component=component, strategy=strategy,
                            partition=partition, input_mode=index+1,
                            density_weighted_relative_error=float(error)))
                if strategy == PRIMARY:
                    primary_profiles[predictor, component] = final_profile
                for fold, (ti, vi, ty, vy) in enumerate(folds):
                    fold_arrays, fold_means = anomalies(filtered, predictor, ty)
                    fold_model = fit_regression(fold_arrays["X"][ti], fold_arrays[component][ti],
                                                    strategy, alpha)
                    fold_profile = export_fit(
                        root / "fold_stability" / f"fold_{fold}" / strategy, predictor, component,
                        fold_model, fold_means, ty, filtered["plev"], filtered["latitudes"], ti.size)
                    stability.extend(coefficient_rows(
                        predictor, component, fold_profile["coefficients"], strategy, "development_fold",
                        fold=fold, training_years=year_string(ty), validation_years=year_string(vy)))
            prediction["NET"] = prediction["LW"] + prediction["SW"]
            reduced_prediction["NET"] = reduced_prediction["LW"] + reduced_prediction["SW"]
            holdout_rows.extend(prediction_rows(predictor, strategy, alphas, prediction, observed, projector))
            reduced_rows.extend(parameterization_rows(
                predictor, strategy, alphas, reduced_prediction, observed, projector))
            for year in test_years:
                mask = labels[test] == year
                for row in prediction_rows(
                        predictor, strategy, alphas, {c: prediction[c][mask] for c in COMPONENTS},
                        {c: observed[c][mask] for c in COMPONENTS}, projector):
                    annual_rows.append(dict(year=year, **row))
                for row in parameterization_rows(
                        predictor, strategy, alphas, {c: reduced_prediction[c][mask] for c in COMPONENTS},
                        {c: observed[c][mask] for c in COMPONENTS}, projector):
                    reduced_annual_rows.append(dict(year=year, **row))
            pleft = final_profiles[predictor, strategy, "LW"]
            pright = final_profiles[predictor, strategy, "SW"]
            final_profiles[predictor, strategy, "NET"] = {
                **pleft, "response": pleft["response"] + pright["response"],
                "reconstructed": pleft["reconstructed"] + pright["reconstructed"],
                "coefficients": pleft["coefficients"] + pright["coefficients"]}
        draws, blocks = bootstrap_coefficients(filtered, predictor, chosen[PRIMARY], projector)
        np.savez_compressed(root / f"{predictor}_bootstrap.npz", coefficients=draws, blocks=blocks,
                            components=np.array(COMPONENTS), seed=random_seed)
        for component_index, component in enumerate(COMPONENTS):
            estimate = final_profiles[predictor, PRIMARY, component]["coefficients"]
            for output in range(estimate.shape[0]):
                for input_mode in range(estimate.shape[1]):
                    values = draws[:, component_index, output, input_mode]
                    lower, upper = np.percentile(values, [2.5, 97.5])
                    intervals.append(dict(
                        predictor=predictor, component=component, strategy=PRIMARY,
                        output_mode=output+1, input_mode=input_mode+1,
                        estimate=float(estimate[output, input_mode]),
                        lower_2_5=float(lower), upper_97_5=float(upper), bootstrap_std=float(values.std(ddof=1)),
                        n_month_blocks=int(blocks.size), n_bootstrap=bootstrap_samples))
    parameters = parameter_dictionary(primary_profiles)
    code_paths = sorted((project_dir / "Code").glob("*.py"))
    metadata = {
        "scope": sampling_scope,
        "sampling": "All complete columns on every shared daily timestamp; each column enters once.",
        "kelvin_event_selection": False, "start_date": str(start_date), "end_date": str(end_date),
        "time_alignment": "Calendar-day matching of the ERA5 and CloudSat daily products.",
        "n_shared_dates": int(filtered["days"].size),
        "fit_years": fit_years, "test_years": test_years,
        "development_years": sorted(set(fit_years) - set(test_years)),
        "test_status": test_status,
        "primary_strategy": PRIMARY, "selected_alphas": alpha_export,
        "selection_loss": "(MSE of LW modes + MSE of SW modes + MSE of NET modes)/3; equal CV-fold weights",
        "target_mode_weights": [1, 1], "model_LW_SW_weights": [1, 1],
        "cv_folds": cv_folds, "alpha_candidates": ridge_alphas,
        "bootstrap": {"replicates": bootstrap_samples, "seed": random_seed, "block": "occupied calendar month",
                      "reference": "held fixed; scaler and regression refitted per replicate",
                      "interval": "2.5/97.5 percentile; conditional sampling uncertainty"},
        "source_cache": str(cache_file.resolve()), "source_cache_sha256": digest(cache_file),
        "source_signature": signature,
        "source_units": json.loads(str(data["units_json"])),
        "workflow_sha256": digest(Path(__file__)),
        "code_sha256": {str(p): digest(p) for p in code_paths},
        "reference_model_params": ({"path": str(reference_params.resolve()),
                                   "sha256": digest(reference_params)}
                                  if reference_params.exists() else None),
        "conditional_moisture_response": "Q500 only; delta Q500=(Cp/Lv)*1K, others fixed",
        "reduced_verification": {
            "coefficients": "Evaluation fits only; final refits are not scored on their training data.",
            "moisture_input": "q500=(Lv/Cp)*Q500 anomaly, in model K",
            "velocity_inputs": "Least squares of rho*w on the two original rho*w input profiles; "
                               "native pressure levels within 0-14 km, equal level weights",
            "intercept_applied": False,
            "prediction": "model_inputs @ coefficients.T; compared with observed heating modes",
            "input_projection_file": "model_input_projection.npz",
        },
        "heat_capacity_J_kg_K": CP, "latent_heat_J_kg": LV,
        "reference_time_s": 86400, "diurnal_correction_applied": False,
        "final_refit": "All selected years, using development-selected penalties.",
    }
    (root / "run_config.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    bundle = {"metadata": metadata, "radiation_parameters": parameters}
    (root / "radiation_parameters.json").write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
    (root / "parameters_assignment.txt").write_text(
        f"# {sampling_scope}\n"
        "# No 24-hour averaging correction applied.\n"
        + "\n".join(f"{key} = {value:.12g}" for key, value in parameters.items()) + "\n")
    old_parameters = existing_parameters(reference_params)
    write_csv(root / "parameter_changes.csv", [
        dict(parameter=name, previous=old_parameters.get(name, ""), modified=value,
             difference=value-old_parameters[name] if name in old_parameters else "",
             reference_file=str(reference_params))
        for name, value in parameters.items()])
    for filename, rows in (
        ("holdout_metrics.csv", holdout_rows), ("holdout_by_year.csv", annual_rows),
        ("parameterization_metrics.csv", reduced_rows), ("parameterization_by_year.csv", reduced_annual_rows),
        ("projection_errors.csv", projection_rows),
        ("cv_fold_scores.csv", cv_fold_rows), ("cv_summary.csv", cv_summary),
        ("coefficients.csv", coefficient_table), ("coefficient_fold_stability.csv", stability),
        ("coefficient_intervals.csv", intervals),
    ):
        write_csv(root / filename, rows)
    (root / "README.txt").write_text(
        f"Construction: {start_date} through {end_date}.\n"
        f"Verification years: {year_string(test_years)}.\nScope: {sampling_scope}\n\n"
        + __doc__ + "\n\nEvaluation and final outputs use different fitting years.\n"
        "The exported parameter bundle is not automatically applied to Kuang-python or old runs.\n"
        "To apply explicitly to an operator: for name,value in bundle['radiation_parameters'].items(): "
        "setattr(operator,name,value). Record the bundle path/hash with the model run.\n"
        "Native Jacobians act on anomalies defined by each fit's saved latitude-dependent references.\n"
        "holdout_metrics.csv scores full predictor profiles; parameterization_metrics.csv scores "
        "the reduced Q500/two-w-mode form, in modal coordinates without intercepts.\n"
        "For reduced verification, first subtract the evaluation fit's predictor_reference at each "
        "sample latitude, then apply model_input_projection.npz and the evaluation coefficients.\n"
        "For the final parameterization, use the final fit's references and coefficients instead.\n"
        f"Verification figures: {figure_root / 'Radiation_parameterization' / root.parent.name / root.name}.\n"
        f"Jacobian figures: {figure_root / 'Jacobian'}/{{Q,w}}/{root.parent.name}/{root.name}/Jacobian.png.\n"
        "Longwave/Shortwave and LW_SW_prediction_scatter apply final J to saved w/Q composite profiles, without intercept.\n"
        f"Composite inputs: {composite_dir}; comparison window: {comparison_window} relative longitude.\n"
        "The saved composites are already anomalies; their catalogue/years may differ from construction.\n"
        "These are composite diagnostics, not an independent held-out evaluation.\n"
        "Individual-column evaluation and reduced-model plots are retained separately under heldout/.\n"
        "Intercepts cancel for perturbations. Solid response curves: full Jacobian; dashed: two-mode projection.\n")
    plot_prediction_verification(root, filtered)
    if make_plots:
        make_figures(root, holdout_rows, final_profiles, intervals)
        plot_parameterization_metrics(root, holdout_rows, reduced_rows)
        plot_jacobians(root)
        plot_holdout_verification(root, filtered)
    print(f"\nPRIMARY FINAL PARAMETERS ({start_date} through {end_date})", flush=True)
    for key, value in parameters.items():
        print(f"  {key} = {value:.10g}", flush=True)
    print("\nPrimary held-out physical-profile metrics:", flush=True)
    for row in holdout_rows:
        if row["strategy"] == PRIMARY and row["space"] == "profile":
            print(f"  {row['predictor']}->{row['component']}: RMSE={row['rmse']:.6g}, "
                  f"bias={row['bias']:.6g}, R2={row['r2']:.6g}", flush=True)
    print("\nPrimary held-out reduced-parameterization metrics (modal coordinates):", flush=True)
    for row in reduced_rows:
        if row["strategy"] == PRIMARY:
            print(f"  {row['predictor']}->{row['component']}: RMSE={row['rmse']:.6g}, "
                  f"R2={row['r2']:.6g}", flush=True)
    print(f"\nSaved radiation parameterization: {root}", flush=True)
    return root

# ====================================================
# 4. Run both moisture and vertical-motion parameterizations
# ====================================================

def main():
    validate_settings()
    data, signature = load_columns()
    return run(data, signature)


if __name__ == "__main__":
    main()
