"""Check the effect of removing the 100/150-hPa moisture input columns.

Edit the settings below, then run:
    python Code/check_moisture_top_levels.py

This is a post-fit sensitivity check, without refitting or changing the original
models. Composite verification uses the final 2013-2017 Jacobians without an
intercept. Held-out verification uses the 2013-2015 fits, their saved reference
means and intercepts, and complete 2016-2017 columns.
"""

import json
from pathlib import Path

import construct_radiation_parameterization as radiation
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm


# ====================================================
# 1. Settings
# ====================================================

project_dir = Path(__file__).resolve().parents[1]
run_dir = (project_dir / "Files/Radiation_parameterization/all_dates_2013_2017"
           / "2026-11-30_09-01-22-585594")
cache_file = project_dir / "Files/Radiation_column_cache/all_dates_2013_2017.npz"
composite_dir = project_dir / "Files" / "Composites" / "k=1~13"
comparison_window = (-50., 50.)
top_pressure_hpa = (100., 150.)
test_years = (2016, 2017)
strategy = "standardized_tuned"
output_dir = run_dir / "moisture_top_levels_sensitivity"
figure_dir = (project_dir / "Figure/Jacobian/Q" / run_dir.parent.name
              / run_dir.name / "top_levels_sensitivity")


# ====================================================
# 2. Predictions and sensitivity metrics
# ====================================================

def modified_jacobian(jacobian, columns):
    """Rows are heating outputs; columns are humidity inputs."""
    result = jacobian.copy()
    result[:, columns] = 0.
    return result


def compare_predictions(dataset, X, observed, fits, variants, pressure, rows, level_rows):
    predictions = {}
    for name, columns in variants.items():
        prediction = {}
        for component in ("LW", "SW"):
            fit = fits[component]
            J = modified_jacobian(fit["jacobian"], columns)
            intercept = 0. if dataset == "composite" else fit["intercept"]
            prediction[component] = X @ J.T + intercept
        prediction["NET"] = prediction["LW"] + prediction["SW"]
        if name == "baseline":
            baseline = prediction
        for component in radiation.COMPONENTS:
            pred, target = prediction[component], observed[component]
            change = pred - baseline[component]
            score = radiation.metrics(pred, target)
            base_score = radiation.metrics(baseline[component], target)
            rms_change = float(np.sqrt(np.mean(change ** 2)))
            rms_baseline = float(np.sqrt(np.mean(baseline[component] ** 2)))
            rows.append(dict(
                dataset=dataset, variant=name, component=component,
                n_profiles=X.shape[0], **score,
                rmse_change_percent=100 * (score["rmse"] / base_score["rmse"] - 1),
                prediction_change_rms=rms_change,
                prediction_change_percent=100 * rms_change / rms_baseline,
                prediction_change_max=float(np.max(np.abs(change)))))
            if dataset in ("composite", "heldout_2016_2017"):
                for level, p in enumerate(pressure):
                    level_rows.append(dict(
                        dataset=dataset, variant=name, component=component, pressure_hpa=p,
                        **radiation.metrics(pred[:, level], target[:, level]),
                        prediction_change_rms=float(np.sqrt(np.mean(change[:, level] ** 2))),
                        prediction_change_max=float(np.max(np.abs(change[:, level])))))
        if dataset == "composite":
            predictions[name] = prediction
        if name == "zero_100_150":
            # Removing the input contributions must exactly explain the change.
            for component in ("LW", "SW"):
                removed = X[:, columns] @ fits[component]["jacobian"][:, columns].T
                np.testing.assert_allclose(baseline[component] - prediction[component],
                                           removed, rtol=1e-10, atol=1e-12)
    return predictions


def save_figure(fig, stem):
    fig.savefig(figure_dir / f"{stem}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ====================================================
# 3. Jacobian and verification figures
# ====================================================

def plot_jacobians(fits, pressure):
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), sharex=True, sharey=True,
                             layout="constrained")
    for row in range(2):
        matrices = [fits[c]["jacobian"] * (fits[c]["scaler_scale"][None, :] if row else 1.)
                    for c in ("LW", "SW")]
        peak = max(np.max(np.abs(J)) for J in matrices)
        norm = TwoSlopeNorm(vmin=-peak, vcenter=0., vmax=peak)
        for ax, J, component in zip(axes[row], matrices, ("Longwave", "Shortwave")):
            mesh = ax.imshow(J, origin="upper", interpolation="nearest", aspect="equal",
                             cmap="RdBu_r", norm=norm)
            index = np.arange(pressure.size)
            ax.set_xlim(pressure.size - .5, -.5)
            ax.set_ylim(pressure.size - .5, -.5)
            ax.set_xticks(index, [f"{p:g}" for p in pressure], rotation=55, ha="right")
            ax.set_yticks(index, [f"{p:g}" for p in pressure])
            ax.tick_params(length=0, labelsize=12, labelbottom=True)
            ax.plot(index, index, ls=":", color="#475467", lw=.8)
            ax.set_title(f"{component}: " + ("one-sigma response" if row else "native Jacobian"))
            ax.set_xlabel("Humidity input pressure (hPa)")
        axes[row, 0].set_ylabel("Heating output pressure (hPa)")
        bar = fig.colorbar(mesh, ax=axes[row], orientation="horizontal", shrink=.85, pad=.03)
        bar.set_label(r"$J_{ij}\,\sigma(q_j)$ (K day$^{-1}$)" if row else
                      r"$J_{ij}$ [(K day$^{-1}$) / (kg kg$^{-1}$)]")
    fig.suptitle("Moisture Jacobian: native units and response per input standard deviation",
                 fontsize=17)
    save_figure(fig, "Jacobian_native_and_one_sigma")


def plot_composites(longitude, pressure, predictions, observed):
    baseline = predictions["baseline"]
    modified = predictions["zero_100_150"]
    for component, title in (("LW", "Longwave"), ("SW", "Shortwave")):
        fields = [baseline[component], modified[component]]
        fields.append(fields[1] - fields[0])
        peak = max(np.max(np.abs(f)) for f in fields[:2])
        norm = TwoSlopeNorm(vmin=-peak, vcenter=0., vmax=peak)
        delta_peak = np.max(np.abs(fields[2]))
        delta_norm = TwoSlopeNorm(vmin=-delta_peak, vcenter=0., vmax=delta_peak)
        fig, axes = plt.subplots(2, 2, figsize=(16, 11), layout="constrained")
        for ax, field, label, color_norm in zip(
                axes.flat[:3], fields, ("(a) Original prediction", "(b) 100/150 hPa inputs removed",
                                       "(c) Modified minus original"), (norm, norm, delta_norm)):
            mesh = ax.pcolormesh(longitude, pressure, field.T, shading="nearest",
                                 cmap="RdBu_r", norm=color_norm, rasterized=True)
            if ax is not axes[1, 0]:
                contours = ax.contour(longitude, pressure, observed[component].T,
                                      levels=[-.4, -.2, .2, .4, .6], colors="#202020", linewidths=.8)
                ax.clabel(contours, fontsize=9, fmt="%.1f")
                score = radiation.metrics(field, observed[component])
                ax.text(.02, .03, f"r = {score['r']:.3f}; RMSE = {score['rmse']:.4f}",
                        transform=ax.transAxes, fontsize=12,
                        bbox=dict(facecolor="white", edgecolor="#D0D5DD", alpha=.9))
            ax.set(xlabel="Relative longitude (°)", ylabel="Pressure (hPa)",
                   ylim=(pressure.max(), pressure.min()), title=label)
            ax.axvline(0, ls=":", color="#475467", lw=.8)
            bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=.08)
            bar.set_label("Heating change (K/day)" if ax is axes[1, 0] else "Heating anomaly (K/day)")
        ax = axes[1, 1]
        for field, label, color, style in (
                (observed[component], "Observed", "#243447", "-"),
                (baseline[component], "Original", "#0072B2", "-"),
                (modified[component], "100/150 hPa removed", "#D55E00", "--")):
            ax.plot(field.mean(axis=0), pressure, label=label, color=color, ls=style, lw=2)
        ax.set(xlabel="Mean heating anomaly (K/day)", ylabel="Pressure (hPa)",
               ylim=(pressure.max(), pressure.min()), title="(d) Longitude mean")
        ax.axvline(0, ls=":", color="#98A2B3", lw=.8)
        ax.legend(fontsize=12)
        fig.suptitle(f"{title}: saved-composite sensitivity; observed contours in (a, b)\n"
                     "Final 2013–2017 fit; no intercept; difference uses its own color scale", fontsize=16)
        save_figure(fig, f"{title}_top_two_comparison")


def plot_level_errors(level_rows, pressure):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharey=True, layout="constrained")
    for row, dataset in enumerate(("composite", "heldout_2016_2017")):
        for ax, component in zip(axes[row], ("LW", "SW")):
            for name, label, color, style in (
                    ("baseline", "Original", "#0072B2", "-"),
                    ("zero_100_150", "100/150 hPa removed", "#D55E00", "--")):
                selected = [r for r in level_rows if r["dataset"] == dataset
                            and r["component"] == component and r["variant"] == name]
                ax.plot([r["rmse"] for r in selected], pressure, label=label,
                        color=color, ls=style, lw=2, marker="o", ms=3)
            ax.set(xlabel="RMSE (K/day)", ylim=(pressure.max(), pressure.min()),
                   title=f"{component}: " + ("saved composite" if row == 0 else "2016–2017 held out"))
            ax.grid(color="#D0D5DD", lw=.6, alpha=.55)
        axes[row, 0].set_ylabel("Heating output pressure (hPa)")
        axes[row, 1].legend(fontsize=12)
    save_figure(fig, "RMSE_by_output_level")


# ====================================================
# 4. Run the saved-model comparison
# ====================================================

def main():
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    fits = {}
    sources = {}
    for partition in ("final", "evaluation"):
        fits[partition] = {}
        for component in ("LW", "SW"):
            path = run_dir / strategy / partition / "Jacobian/Q" / f"fit_{component}.npz"
            sources[str(path)] = radiation.digest(path)
            with np.load(path) as saved:
                fits[partition][component] = dict(saved)
            expected_years = [2013, 2014, 2015, 2016, 2017] if partition == "final" else [2013, 2014, 2015]
            np.testing.assert_array_equal(fits[partition][component]["reference_years"], expected_years)
    pressure = fits["final"]["LW"]["plev"] / 100.
    top = [int(np.flatnonzero(np.isclose(pressure, p)).item()) for p in top_pressure_hpa]
    variants = {"baseline": [], "zero_100": top[:1], "zero_150": top[1:], "zero_100_150": top}
    for partition in fits.values():
        for fit in partition.values():
            np.testing.assert_allclose(fit["plev"] / 100., pressure)
    np.testing.assert_allclose(np.loadtxt(composite_dir / "plev.txt") / 100., pressure)
    with np.load(cache_file) as cache:
        np.testing.assert_allclose(cache["plev"] / 100., pressure)
        for partition in fits.values():
            for fit in partition.values():
                np.testing.assert_allclose(cache["latitudes"], fit["latitudes"])
        longitudes = cache["longitudes"]
        if not np.allclose(np.diff(longitudes), longitudes[1] - longitudes[0]):
            raise ValueError("The longitude grid must be uniformly spaced.")
        longitude = (np.arange(longitudes.size) - longitudes.size // 2) * (longitudes[1] - longitudes[0])
        window = (longitude >= comparison_window[0]) & (longitude <= comparison_window[1])
        years = radiation.year_labels(cache["Q_day"])
        selected = np.isin(years, test_years)
        lat = cache["Q_lat"][selected]
        raw_X = cache["Q_X"][selected].astype(float)
        raw_Y = {c: cache[f"Q_{c}"][selected].astype(float) for c in ("LW", "SW")}
    X = np.loadtxt(composite_dir / "Q_composite.txt").T
    observed = {c: np.loadtxt(composite_dir / f"{c}_composite.txt").T for c in ("LW", "SW")}
    if X.shape != (longitudes.size, pressure.size) or any(y.shape != X.shape for y in observed.values()):
        raise ValueError("Composites must match the cached longitude and pressure grids.")
    observed = {c: y[window] for c, y in observed.items()}
    observed["NET"] = observed["LW"] + observed["SW"]
    rows, level_rows = [], []
    composite_predictions = compare_predictions("composite", X[window], observed, fits["final"],
                                                variants, pressure, rows, level_rows)
    evaluation = fits["evaluation"]
    np.testing.assert_allclose(evaluation["LW"]["predictor_reference"],
                               evaluation["SW"]["predictor_reference"])
    X_test = raw_X - evaluation["LW"]["predictor_reference"][:, lat].T
    Y_test = {c: raw_Y[c] - evaluation[c]["heating_reference"][:, lat].T for c in ("LW", "SW")}
    Y_test["NET"] = Y_test["LW"] + Y_test["SW"]
    print(f"Composite: {window.sum()} longitudes; held out: {X_test.shape[0]} columns", flush=True)
    compare_predictions("heldout_2016_2017", X_test, Y_test, evaluation, variants, pressure, rows, level_rows)
    for year in test_years:
        keep = years[selected] == year
        compare_predictions(f"heldout_{year}", X_test[keep], {c: y[keep] for c, y in Y_test.items()},
                            evaluation, variants, pressure, rows, level_rows)
    radiation.write_csv(output_dir / "prediction_metrics.csv", rows)
    radiation.write_csv(output_dir / "metrics_by_output_level.csv", level_rows)
    np.savez_compressed(output_dir / "composite_predictions.npz", pressure_hpa=pressure,
                        relative_longitude=longitude[window],
                        **{f"{name}_{c}": y.T for name, pred in composite_predictions.items() for c, y in pred.items()},
                        **{f"observed_{c}": y.T for c, y in observed.items()})
    scale_rows, fold_rows, projection_changes = [], [], {}
    for component in ("LW", "SW"):
        fit = fits["final"][component]
        J, scale = fit["jacobian"], fit["scaler_scale"]
        modified = modified_jacobian(J, top)
        np.savetxt(output_dir / f"Jacob_{component}_zero_100_150.txt", modified)
        original_coefficients = radiation.project_response(J, pressure * 100., "Q")["coefficients"]
        modified_coefficients = radiation.project_response(modified, pressure * 100., "Q")["coefficients"]
        np.testing.assert_array_equal(original_coefficients, modified_coefficients)
        projection_changes[component] = float(np.max(np.abs(modified_coefficients - original_coefficients)))
        for level, p in enumerate(pressure):
            contribution = X[window, level, None] * J[:, level]
            scale_rows.append(dict(component=component, input_pressure_hpa=p,
                                   humidity_std_kgkg=scale[level],
                                   max_abs_native_jacobian=float(np.max(np.abs(J[:, level]))),
                                   max_abs_one_sigma_response=float(np.max(np.abs(J[:, level] * scale[level]))),
                                   composite_contribution_rms=float(np.sqrt(np.mean(contribution ** 2)))))
        peak = np.unravel_index(np.abs(J).argmax(), J.shape)
        for fold in range(3):
            path = (run_dir / "fold_stability" / f"fold_{fold}" / strategy
                    / "Jacobian/Q" / f"fit_{component}.npz")
            with np.load(path) as saved:
                fold_rows.append(dict(component=component, fold=fold,
                                      output_pressure_hpa=pressure[peak[0]], input_pressure_hpa=pressure[peak[1]],
                                      native_jacobian=float(saved["jacobian"][peak]),
                                      one_sigma_response=float((saved["jacobian"] * saved["scaler_scale"])[peak])))
    radiation.write_csv(output_dir / "input_level_scales.csv", scale_rows)
    radiation.write_csv(output_dir / "fold_peak_coefficients.csv", fold_rows)
    with plt.rc_context(radiation.VERIFICATION_STYLE):
        plot_jacobians(fits["final"], pressure)
        plot_composites(longitude[window], pressure, composite_predictions, observed)
        plot_level_errors(level_rows, pressure)
    for path, digest in sources.items():
        if radiation.digest(Path(path)) != digest:
            raise RuntimeError(f"Source fit changed during the analysis: {path}")
    config = dict(run_dir=str(run_dir), source_fit_sha256=sources,
                  operation="Zero 100/150-hPa humidity INPUT columns; retain output rows; no refitting",
                  comparison_window=list(comparison_window), composite_intercept_applied=False,
                  composite_fit_years=[2013, 2014, 2015, 2016, 2017],
                  heldout_fit_years=[2013, 2014, 2015], heldout_years=list(test_years),
                  heldout_intercept_applied=True, Q500_coefficient_max_change=projection_changes,
                  caveat="Saved composite catalogue/date range is unknown; composite scores are not independent validation.")
    (output_dir / "analysis_config.json").write_text(json.dumps(config, indent=2) + "\n")
    for row in rows:
        if row["dataset"] in ("composite", "heldout_2016_2017") and row["variant"] in ("baseline", "zero_100_150"):
            print(f"{row['dataset']} {row['component']} {row['variant']}: "
                  f"RMSE={row['rmse']:.6f}, change={row['rmse_change_percent']:+.3f}%, "
                  f"prediction change RMS={row['prediction_change_rms']:.6f}")
    print(f"Figures: {figure_dir}\nMetrics: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
