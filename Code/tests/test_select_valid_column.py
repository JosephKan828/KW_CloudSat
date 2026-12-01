"""Check shared daily preprocessing with event-selected regression samples."""

import ast
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import netCDF4 as nc
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT = Path(__file__).resolve().parents[1] / "select_valid_column.py"
sys.path.insert(0, str(SCRIPT.parent))


class CoordinateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load only imports and reusable functions; do not run the analysis.
        tree = ast.parse(SCRIPT.read_text())
        nodes = [node for node in tree.body
                 if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
        cls.functions = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"),
             cls.functions)

    def test_longitude_mapping_uses_values_instead_of_reusing_indices(self):
        olr_longitude = np.arange(576) * 0.625 + 0.3125
        target_longitude = np.arange(1440) * 0.25
        indices = self.functions["nearest_longitude"](olr_longitude[[112, 129]],
                                                       target_longitude)
        np.testing.assert_array_equal(indices, [281, 324])

    def test_longitude_mapping_crosses_dateline_and_accepts_negative_longitude(self):
        target = np.array([0.0, 90.0, 180.0, 270.0])
        indices = self.functions["nearest_longitude"](
            np.array([359.9, -90.1, -179.9, 360.1]), target)
        np.testing.assert_array_equal(indices, [0, 3, 2, 0])

    def test_event_columns_preserve_catalogue_order_and_repeated_dates(self):
        days = np.repeat(np.arange("2006-01-01", "2006-01-04", dtype="datetime64[D]"), 2)
        events = np.array(["2006-01-03", "2006-01-01", "2006-01-03"], dtype="datetime64[D]")
        indices = self.functions["event_column_indices"]({"w_day": days}, "w", events)
        np.testing.assert_array_equal(indices, [4, 5, 0, 1, 4, 5])

    def test_metrics_use_only_matching_finite_pairs(self):
        observed = np.array([1.0, 3.0, np.nan, 5.0])
        predicted = np.array([1.0, 3.0, 100.0, 5.0])
        result = self.functions["calculate_comparison_metrics"](predicted, observed)
        self.assertEqual(result["n_pairs"], 3)
        for name in ("r", "r2", "amplitude_ratio"):
            self.assertAlmostEqual(result[name], 1.0)
        self.assertEqual(result["rmse"], 0.0)
        self.assertEqual(result["bias"], 0.0)

    def test_smoothing_uses_degrees_and_wraps_at_the_longitude_boundary(self):
        for spacing, cells in ((.25, 40), (.5, 20)):
            impulse = np.zeros((1, int(360 / spacing)))
            impulse[0, 0] = 1.
            result = self.functions["smooth_composite"](impulse, spacing, 10.)
            self.assertEqual(np.count_nonzero(result), cells)
            np.testing.assert_allclose(result[result > 0], 1. / cells)
            self.assertAlmostEqual(result.sum(), 1.)
            self.assertGreater(result[0, -1], 0.)

    def test_smoothing_ignores_missing_values_and_preserves_level_means(self):
        values = np.ones((2, 1440)) * np.array([[2.], [-3.]])
        values[:, 100:180] = np.nan
        result = self.functions["smooth_composite"](values, .25, 10.)
        self.assertTrue(np.isnan(result[:, 140]).all())
        np.testing.assert_allclose(result[:, 100], [2., -3.])
        np.testing.assert_allclose(result[:, 300], [2., -3.])
        np.testing.assert_array_equal(self.functions["smooth_composite"](values, .25, 0.), values)

    def test_smoothing_predictor_profiles_matches_smoothing_linear_predictions(self):
        generator = np.random.default_rng(19)
        profiles = generator.normal(size=(3, 1440))
        jacobian = generator.normal(size=(3, 3))
        smooth = self.functions["smooth_composite"]
        np.testing.assert_allclose(jacobian @ smooth(profiles, .25, 10.),
                                   smooth(jacobian @ profiles, .25, 10.), atol=1e-14)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.composites = self.root / "Composites" / "k=1~13"
        self.composites.mkdir(parents=True)
        self.n_time, self.n_level, self.n_lat, self.n_lon = 8, 3, 3, 32
        self.pressure = np.array([10000.0, 50000.0, 100000.0])
        self.rows = np.array([[1, 0], [3, 3], [6, 7]])
        generator = np.random.default_rng(21)
        self.w = generator.normal(size=(8, 3, 3, 32)).astype(np.float32)
        self.true_lw = np.array([[1, 2, 0], [0, -1, 3], [2, 0, -2]], dtype=np.float32)
        self.true_sw = np.array([[2, 0, -1], [-1, 1, 0], [0, 2, 1]], dtype=np.float32)
        self.lw = np.einsum("ij,tjyx->tiyx", self.true_lw, self.w) + 20.0
        self.sw = np.einsum("ij,tjyx->tiyx", self.true_sw, self.w) - 5.0
        self.q = (0.001 * (0.5 * self.w + generator.normal(size=self.w.shape))).astype(np.float32)
        self.w[1, 0, 0, 0] = np.nan
        self.lw[3, 2, 2, 12] = np.nan
        self.sw[6, 1, 1, 28] = np.nan
        # Q has different missing columns. Its mask must not alter the w fit.
        self.q[1, 0, 1, 1] = np.nan
        self.q[3, 1, 0, 14] = np.nan

        with nc.Dataset(self.root / "olr.nc", "w") as dataset:
            dataset.createDimension("time", 8)
            dataset.createDimension("lon", 8)
            time = dataset.createVariable("time", "f8", ("time",))
            time.units = "days since 2006-01-01"
            time[:] = np.arange(8)
            dataset.createVariable("lon", "f8", ("lon",))[:] = np.arange(8) * 45 + 0.3125

        for filename, dimensions, values in (
            ("w.nc", ("time", "plev", "lat", "lon"), {"w": self.w}),
            ("Q.nc", ("time", "plev", "lat", "lon"), {"Q": self.q}),
            ("heating.nc", ("time", "lev", "latitude", "longitude"),
             {"QLW": self.lw, "QSW": self.sw}),
        ):
            with nc.Dataset(self.root / filename, "w") as dataset:
                for name, size in zip(dimensions, (8, 3, 3, 32)):
                    dataset.createDimension(name, size)
                time = dataset.createVariable("time", "f8", ("time",))
                if filename in ("w.nc", "Q.nc"):
                    time.units = "day as %Y%m%d.%f"
                    time[:] = 20060101 + np.arange(8) + 0.375
                else:
                    time.units = "days since 2006-01-01"
                    time[:] = np.arange(8)
                dataset.createVariable(dimensions[1], "f8", (dimensions[1],))[:] = self.pressure
                dataset.createVariable(dimensions[2], "f8", (dimensions[2],))[:] = [5, 0, -5]
                dataset.createVariable(dimensions[3], "f8", (dimensions[3],))[:] = np.arange(32) * 11.25
                for name, array in values.items():
                    variable = dataset.createVariable(name, "f4", dimensions, fill_value=-9999)
                    variable[:] = np.where(np.isfinite(array), array, -9999)
                    if name == "Q":
                        variable.units = "kg kg**-1"
                    elif name == "w":
                        variable.units = "m s-1"

        np.savetxt(self.root / "events.csv", self.rows, delimiter=",", fmt="%d",
                   header="time_idx,lon_idx", comments="")
        w_composite = generator.normal(size=(3, 32))
        for name, values in (
            ("w_composite", w_composite), ("LW_composite", self.true_lw @ w_composite),
            ("SW_composite", self.true_sw @ w_composite), ("plev", self.pressure),
            ("Q_composite", generator.normal(size=(3, 32)) * 0.001),
        ):
            np.savetxt(self.composites / f"{name}.txt", values)

    def run_analysis(self, *, save_figures=False, **settings):
        setup, analysis = SCRIPT.read_text().split(
            "# 3. Read event indices and map them to the physical data grids\n", 1)
        namespace = {"__file__": str(SCRIPT)}
        exec(compile(setup, str(SCRIPT), "exec"), namespace)
        namespace.update(event_file=self.root / "events.csv", olr_file=self.root / "olr.nc",
                         w_file=self.root / "w.nc", heating_file=self.root / "heating.nc",
                         humidity_file=self.root / "Q.nc", composite_dir=self.composites,
                         output_root=self.root / "output", figure_root=self.root / "figures",
                         event_start=np.datetime64("2006-01-01", "D"),
                         event_end=np.datetime64("2006-01-08", "D"))
        namespace.update(settings)
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if not save_figures:
                stack.enter_context(mock.patch("matplotlib.figure.Figure.savefig"))
            exec(compile(analysis, str(SCRIPT), "exec"), namespace)
        return namespace

    def test_end_to_end_matches_shared_scaling_and_writes_all_figures(self):
        for name in ("LW_composite", "SW_composite", "w_composite", "Q_composite", "plev"):
            (self.composites / f"{name}.txt").unlink()
        result = self.run_analysis(generate_composites=True, save_figures=True)
        centered = []
        for data in (self.w, self.q, self.lw, self.sw):
            data = data.astype(float)
            anomaly = data - np.nanmean(data, axis=(0, -1), keepdims=True)
            samples = [np.roll(anomaly[time], 16 - lon * 4, axis=-1)
                       for time, lon in self.rows]
            centered.append(np.asarray(samples).transpose(1, 3, 0, 2))
        for name, values in zip(("w", "Q", "LW", "SW"), centered):
            path = self.composites / f"{name}_composite.txt"
            np.testing.assert_allclose(np.loadtxt(path),
                                       np.nanmean(values, axis=(2, 3), dtype=np.float64),
                                       rtol=2e-5, atol=2e-6)
            self.assertIn("3 events", path.read_text())
            self.assertIn("zero at index 16", path.read_text())
            self.assertIn("Longitude smoothing: 10 degrees", path.read_text())
        np.testing.assert_array_equal(np.loadtxt(self.composites / "plev.txt"), self.pressure)
        for predictor_name, predictor in zip(("w", "Q"), centered[:2]):
            mask = np.all(np.isfinite(predictor) & np.isfinite(centered[2])
                          & np.isfinite(centered[3]), axis=0)
            directory = self.root / "output" / predictor_name / "event_selected" / "k=1~13"
            for name, heating in zip(("LW", "SW"), centered[2:]):
                model = make_pipeline(StandardScaler(), Ridge(alpha=1, solver="svd"))
                model.fit(predictor[:, mask].T, heating[:, mask].T)
                expected = model[-1].coef_ / model[0].scale_[None, :]
                actual = np.loadtxt(directory / f"Jacob_{name}.txt")
                np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
                intercept = np.loadtxt(directory / f"intercept_{name}.txt")
                np.testing.assert_allclose(
                    predictor[:, mask].T @ actual.T + intercept,
                    model.predict(predictor[:, mask].T), atol=1e-12)
                with np.load(directory / f"fit_{name}.npz") as saved:
                    np.testing.assert_allclose(saved["scaler_scale"], model[0].scale_)
                    np.testing.assert_array_equal(saved["reference_years"], [2006])
                composite = np.loadtxt(self.composites / f"{predictor_name}_composite.txt")
                prediction = np.loadtxt(directory / f"{name}_prediction.txt")
                np.testing.assert_allclose(prediction, actual @ composite)
            fit_info = (directory / "fit_info.txt").read_text()
            self.assertIn(f"Complete profiles: {np.count_nonzero(mask)}\n", fit_info)
            if predictor_name == "Q":
                self.assertIn("Units: kg kg**-1", fit_info)
        np.testing.assert_array_equal(result["w_time_idx"], self.rows[:, 0])
        np.testing.assert_array_equal(result["w_lon_idx"], self.rows[:, 1] * 4)
        with (self.root / "output" / "w" / "event_selected" / "k=1~13" / "event_grid_mapping.csv").open() as stream:
            mappings = list(csv.DictReader(stream))
        self.assertEqual(mappings[1]["olr_lon_idx"], "3")
        self.assertEqual(mappings[1]["era5_lon_idx"], "12")
        self.assertEqual(mappings[1]["date"], "2006-01-04")
        for predictor_name in ("w", "Q"):
            for stem in ("Longwave", "Shortwave", "LW_SW_prediction_scatter", "Jacobian"):
                image = self.root / "figures" / predictor_name / "event_selected" / "k=1~13" / f"{stem}.png"
                self.assertGreater(image.stat().st_size, 0)
            self.assertTrue((self.root / "output" / predictor_name / "event_selected" / "k=1~13"
                             / "verification_metrics.csv").exists())
        self.assertFalse(any((self.root / "figures").rglob("*.pdf")))
        self.assertIn("humidity", result["fig"].axes[0].get_xlabel())
        self.assertIn("kg kg", result["fig"].axes[-1].get_xlabel())

    def test_existing_composites_are_reused_by_default(self):
        paths = [self.composites / f"{name}.txt"
                 for name in ("LW_composite", "SW_composite", "w_composite", "Q_composite", "plev")]
        original = {path: path.read_bytes() for path in paths}
        result = self.run_analysis()
        self.assertFalse(result["generate_composites"])
        for path, content in original.items():
            self.assertEqual(path.read_bytes(), content)

    def test_repeated_event_dates_keep_weighting_and_composite_centering(self):
        self.rows = np.array([[3, 3], [1, 0], [3, 6], [6, 7]])
        np.savetxt(self.root / "events.csv", self.rows, delimiter=",", fmt="%d",
                   header="time_idx,lon_idx", comments="")
        result = self.run_analysis(generate_composites=True)
        np.testing.assert_array_equal(result["olr_time_idx"], self.rows[:, 0])
        w_anomaly = self.w.astype(float) - np.nanmean(self.w.astype(float), axis=(0, 3), keepdims=True)
        lw_anomaly = self.lw.astype(float) - np.nanmean(self.lw.astype(float), axis=(0, 3), keepdims=True)
        centered = [np.roll(w_anomaly[t], 16 - lon * 4, axis=-1) for t, lon in self.rows]
        np.testing.assert_allclose(np.loadtxt(self.composites / "w_composite.txt"),
                                   np.nanmean(centered, axis=(0, 2)), atol=1e-12)
        times = self.rows[:, 0]
        valid = np.all(np.isfinite(self.w[times]) & np.isfinite(self.lw[times])
                       & np.isfinite(self.sw[times]), axis=1)
        X = w_anomaly[times].transpose(0, 2, 3, 1)[valid]
        Y = lw_anomaly[times].transpose(0, 2, 3, 1)[valid]
        model = make_pipeline(StandardScaler(), Ridge(alpha=1, solver="svd")).fit(X, Y)
        directory = self.root / "output/w/event_selected/k=1~13"
        np.testing.assert_allclose(np.loadtxt(directory / "Jacob_LW.txt"),
                                   model[-1].coef_ / model[0].scale_[None, :], atol=1e-12)
        with np.load(directory / "fit_LW.npz") as saved:
            self.assertEqual(int(saved["n_samples"]), int(valid.sum()))

    def test_missing_non_event_date_is_excluded_from_reference(self):
        with nc.Dataset(self.root / "heating.nc", "a") as dataset:
            dataset.variables["time"][-1] = 9
        result = self.run_analysis()
        np.testing.assert_array_equal(result["columns"]["days"],
                                      np.arange("2006-01-01", "2006-01-08", dtype="datetime64[D]"))
        for name, values in (("w", self.w), ("Q", self.q), ("LW", self.lw), ("SW", self.sw)):
            np.testing.assert_allclose(result["references"][name],
                                       np.nanmean(values[:7].astype(float), axis=(0, 3)), atol=1e-12)

    def test_out_of_bounds_olr_index_is_rejected(self):
        np.savetxt(self.root / "events.csv", [[1, 8]], delimiter=",", fmt="%d",
                   header="time_idx,lon_idx", comments="")
        with self.assertRaisesRegex(ValueError, "outside the selected OLR"):
            self.run_analysis()

    def test_missing_humidity_event_date_is_skipped_using_calendar_days(self):
        with nc.Dataset(self.root / "Q.nc", "a") as dataset:
            # Remove Jan 2 from Q while retaining an ascending daily coordinate.
            dataset.variables["time"][1:] += 1
        result = self.run_analysis()
        np.testing.assert_array_equal(result["olr_time_idx"], [3, 6])
        np.testing.assert_array_equal(result["w_time_idx"], [3, 6])
        np.testing.assert_array_equal(result["q_time_idx"], [2, 5])
        self.assertNotIn(np.datetime64("2006-01-02"), result["columns"]["days"])

    def test_humidity_pressure_grid_must_match_w(self):
        with nc.Dataset(self.root / "Q.nc", "a") as dataset:
            dataset.variables["plev"][0] += 100
        with self.assertRaisesRegex(ValueError, "Humidity and w must share the plev grid"):
            self.run_analysis()

    def test_infinity_does_not_contaminate_reference_and_zero_heating_is_valid(self):
        self.w[1, 1, 2, 5] = np.inf
        self.sw[1, :, 0, 10] = 0.
        with nc.Dataset(self.root / "w.nc", "a") as dataset:
            dataset["w"][1, 1, 2, 5] = np.inf
        with nc.Dataset(self.root / "heating.nc", "a") as dataset:
            dataset["QSW"][1, :, 0, 10] = 0.
        result = self.run_analysis()
        finite_w = np.where(np.isfinite(self.w), self.w, np.nan).astype(float)
        np.testing.assert_allclose(result["references"]["w"],
                                   np.nanmean(finite_w, axis=(0, 3)), atol=1e-12)
        for name, values in (("w", self.w), ("Q", self.q)):
            selected = [1, 3, 6]
            valid = np.all(np.isfinite(values[selected]) & np.isfinite(self.lw[selected])
                           & np.isfinite(self.sw[selected]), axis=1)
            self.assertEqual(result["columns"][f"{name}_X"].shape[0], int(valid.sum()))
            columns = result["columns"]
            zero_column = ((columns[f"{name}_day"] == np.datetime64("2006-01-02"))
                           & (columns[f"{name}_lat"] == 0) & (columns[f"{name}_lon"] == 10))
            self.assertEqual(zero_column.sum(), 1)
            np.testing.assert_array_equal(columns[f"{name}_SW"][zero_column], np.zeros((1, 3)))

    def test_duplicate_daily_records_are_rejected(self):
        with nc.Dataset(self.root / "heating.nc", "a") as dataset:
            dataset["time"][2] = dataset["time"][1]
        with self.assertRaisesRegex(ValueError, "daily timestamps must be unique"):
            self.run_analysis()

    def test_masked_time_is_rejected(self):
        with nc.Dataset(self.root / "Q.nc", "a") as dataset:
            dataset["time"][1] = np.ma.masked
        with self.assertRaisesRegex(ValueError, "Time coordinates must not be missing"):
            self.run_analysis()

    def test_unit_metadata_is_validated(self):
        with nc.Dataset(self.root / "Q.nc", "a") as dataset:
            dataset["Q"].units = "g/kg"
        with self.assertRaisesRegex(ValueError, "expected kg/kg"):
            self.run_analysis()

    def test_pressure_must_be_increasing(self):
        with nc.Dataset(self.root / "w.nc", "a") as dataset:
            dataset["plev"][0] = 60000.
        with self.assertRaisesRegex(ValueError, "Pressure must be finite, strictly increasing"):
            self.run_analysis()

    def test_native_scaling_remains_available(self):
        result = self.run_analysis(standardize_predictors=False)
        data = result["columns"]
        arrays, _ = result["anomalies"](data, "Q", data["years"])
        for component in ("LW", "SW"):
            expected = Ridge(alpha=1, solver="svd").fit(arrays["X"], arrays[component])
            directory = self.root / "output/Q/event_selected/k=1~13"
            np.testing.assert_allclose(np.loadtxt(directory / f"Jacob_{component}.txt"),
                                       expected.coef_, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
