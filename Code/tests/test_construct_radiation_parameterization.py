"""Check epoch selection, modal scoring, physical units, and bootstrap exports."""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import netCDF4 as nc
import numpy as np


CODE = Path(__file__).resolve().parent
if not (CODE / "construct_radiation_parameterization.py").exists():
    CODE = CODE.parent
sys.path.insert(0, str(CODE))
SPEC = importlib.util.spec_from_file_location("radiation_parameterization", CODE / "construct_radiation_parameterization.py")
workflow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workflow)


def synthetic_cache():
    rng = np.random.default_rng(23)
    plev = np.array([10000, 15000, 20000, 25000, 30000, 40000, 50000,
                     60000, 70000, 80000, 85000, 90000, 92500, 95000, 100000.])
    years = np.arange(2013, 2018)
    days = np.repeat(np.array([f"{year}-{month:02d}-10" for year in years
                               for month in (1, 6)], dtype="datetime64[D]"), 12)
    labels = workflow.year_labels(days)
    lat = np.tile(np.repeat(np.arange(3), 4), years.size * 2)
    lon = np.tile(np.arange(4), days.size // 4)
    latent = rng.normal(size=(days.size, 15))
    q = latent * np.geomspace(1e-6, 1e-3, 15)
    w = latent * .03 + rng.normal(size=latent.shape) * .003
    matrix = rng.normal(size=(15, 15))
    lw = latent @ matrix * .02 - 1.5 + lat[:, None] * .1
    sw = -latent @ matrix * .01 + 1.5 + lat[:, None] * .2
    arrays = {"Q": q, "w": w, "LW": lw, "SW": sw}
    data = dict(plev=plev, years=years, latitudes=np.array([5., 0., -5.]),
                longitudes=np.arange(4) * 90., days=np.unique(days),
                time_indices=np.tile(np.arange(np.unique(days).size)[:, None], (1, 3)),
                Q_valid_count=np.full(np.unique(days).size, 12),
                w_valid_count=np.full(np.unique(days).size, 12),
                units_json=np.array(json.dumps({"Q": "kg/kg", "w": "m/s", "LW": "K/day", "SW": "K/day"})))
    for predictor in ("Q", "w"):
        for name, array in (("X", arrays[predictor]), ("LW", lw), ("SW", sw),
                            ("day", days), ("lat", lat), ("lon", lon)):
            data[f"{predictor}_{name}"] = array.copy()
    for variable, array in arrays.items():
        sums = np.zeros((years.size, 15, 3))
        counts = np.zeros_like(sums, dtype=np.int64)
        for yi, year in enumerate(years):
            for li in range(3):
                take = (labels == year) & (lat == li)
                sums[yi, :, li] = array[take].sum(axis=0)
                counts[yi, :, li] = take.sum()
        data[f"sum_{variable}"] = sums
        data[f"count_{variable}"] = counts
    return data


class ProjectionAndFitTests(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_cache()
        self.projector = workflow.modal_projector(self.data["plev"])

    def test_projection_matches_original_single_level_and_velocity_inputs(self):
        rng = np.random.default_rng(2)
        J = rng.normal(size=(15, 15))
        for predictor in ("Q", "w"):
            original = workflow.project_response(J, self.data["plev"], predictor)
            actual = self.projector @ J @ original["input_ERA5"]
            np.testing.assert_allclose(actual, original["coefficients"], atol=1e-13, rtol=1e-12)

    def test_fitting_modes_equals_projecting_full_profile_fit(self):
        X, Y = self.data["Q_X"], self.data["Q_LW"]
        physical = workflow.fit_regression(X, Y, "standardized_tuned", .1)
        modal = workflow.fit_regression(X, Y @ self.projector.T, "standardized_tuned", .1)
        np.testing.assert_allclose(physical.predict(X) @ self.projector.T,
                                   modal.predict(X), atol=1e-11, rtol=1e-11)

    def test_model_input_projection_recovers_original_units_and_velocity_modes(self):
        plev = self.data["plev"]
        for predictor in ("Q", "w"):
            inputs = workflow.project_response(np.eye(plev.size), plev, predictor)["input_ERA5"]
            projection = workflow.model_input_projector(plev, predictor)
            np.testing.assert_allclose(projection @ inputs, np.eye(inputs.shape[1]), atol=1e-14)
        q_projection = workflow.model_input_projector(plev, "Q")
        perturbation = np.ones((1, plev.size)) * .001
        perturbation[:, plev == 50000] = workflow.CP / workflow.LV
        np.testing.assert_allclose(perturbation @ q_projection.T, [[1.]])
        w_projection = workflow.model_input_projector(plev, "w")
        np.testing.assert_equal(w_projection[:, plev == 10000], 0)

    def test_velocity_projection_rejects_a_grid_with_only_one_resolved_mode(self):
        with self.assertRaisesRegex(ValueError, "cannot resolve both velocity"):
            workflow.model_input_projector(np.array([10000., 50000., 100000.]), "w")

    def test_joint_score_includes_lw_sw_and_correlated_net_errors(self):
        rng = np.random.default_rng(12)
        left, right = rng.normal(size=(3, 20, 2)), rng.normal(size=(3, 20, 2))
        _, _, net, loss = workflow.joint_loss(left, right)
        for i in range(3):
            for j in range(3):
                expected_net = np.mean((left[i] + right[j]) ** 2)
                self.assertAlmostEqual(net[i, j], expected_net)
                self.assertAlmostEqual(loss[i, j], (np.mean(left[i]**2)
                                                     + np.mean(right[j]**2) + expected_net)/3)

    def test_weighted_bootstrap_matches_explicit_cluster_repetition(self):
        X = self.data["Q_X"][:60]
        Y = np.concatenate([self.data["Q_LW"][:60], self.data["Q_SW"][:60]], axis=1)
        weights = np.arange(60) % 3
        alphas = (.1, 10.)
        J = workflow.weighted_native_jacobians(X, Y, alphas, weights)
        for index, alpha in enumerate(alphas):
            model = workflow.fit_regression(np.repeat(X, weights, axis=0),
                                        np.repeat(Y[:, index*15:(index+1)*15], weights, axis=0),
                                        "standardized_tuned", alpha)
            expected, _, _, _ = workflow.native_parameters(model)
            np.testing.assert_allclose(J[index*15:(index+1)*15], expected, rtol=1e-10, atol=1e-9)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="radiation-parameterization-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = synthetic_cache()
        self.signature = {"version": workflow.CACHE_VERSION, "start": "2013-01-01", "end": "2017-12-31",
                          "selection": "all_available_dates_once", "sources": []}
        self.cache = self.root / "columns.npz"
        np.savez_compressed(self.cache, **self.data, signature_json=np.array(json.dumps(self.signature)))
        composites = self.root / "composites"
        composites.mkdir()
        rng = np.random.default_rng(63)
        shape = (self.data["plev"].size, self.data["longitudes"].size)
        np.savetxt(composites / "plev.txt", self.data["plev"])
        for name, scale in (("Q", .0001), ("w", .02), ("LW", .1), ("SW", .08)):
            np.savetxt(composites / f"{name}_composite.txt", rng.normal(size=shape) * scale)
        patcher = mock.patch.multiple(workflow, project_dir=self.root, cache_file=self.cache,
                                      output_root=self.root / "results", run_name="synthetic",
                                      figure_root=self.root / "Figure",
                                      composite_dir=composites,
                                      reference_params=self.root / "Params.py",
                                      ridge_alphas=[.01, 1., 100.], bootstrap_samples=6)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_year_filter_preserves_original_arrays_and_reference_years(self):
        before = self.data["Q_day"].copy()
        selected = workflow.select_years(self.data, [2014, 2015, 2016])
        self.assertEqual(set(workflow.year_labels(selected["Q_day"])), {2014, 2015, 2016})
        self.assertEqual(selected["years"].tolist(), [2014, 2015, 2016])
        np.testing.assert_array_equal(self.data["Q_day"], before)
        audit = workflow.sampling_audit(self.data, [2014, 2015, 2016])
        self.assertTrue(all(r["zero_sw_fraction"] == 0 for r in audit))
        self.assertTrue(any(not r["selected"] for r in audit))

    def test_holdout_data_cannot_change_selected_penalties_or_cv_scores(self):
        selected = workflow.select_years(self.data, list(range(2013, 2018)))
        projector = workflow.modal_projector(selected["plev"])
        with contextlib.redirect_stdout(io.StringIO()):
            choices, folds, _, scores = workflow.choose_alphas(selected, "Q", projector)
        altered = {k: v.copy() for k, v in selected.items()}
        mask = np.isin(workflow.year_labels(altered["Q_day"]), workflow.test_years)
        for name in ("Q_X", "Q_LW", "Q_SW"):
            altered[name][mask] += 1e4
        for variable in ("Q", "LW", "SW"):
            altered[f"sum_{variable}"][np.isin(altered["years"], workflow.test_years)] += 1e12
        with contextlib.redirect_stdout(io.StringIO()):
            new_choices, _, _, new_scores = workflow.choose_alphas(altered, "Q", projector)
        self.assertEqual(choices, new_choices)
        self.assertEqual(scores, new_scores)
        for _, _, train_years, valid_years in folds:
            self.assertFalse(np.intersect1d(train_years, workflow.test_years).size)
            self.assertFalse(np.intersect1d(valid_years, workflow.test_years).size)
            self.assertFalse(np.intersect1d(train_years, valid_years).size)

    def test_composite_verification_rejects_a_different_pressure_grid(self):
        np.savetxt(workflow.composite_dir / "plev.txt", self.data["plev"] + 100.)
        with self.assertRaisesRegex(ValueError, "Composite pressure levels must match"):
            workflow.plot_prediction_verification(self.root / "unused", self.data)

    def test_cache_provenance_rejects_modified_source(self):
        sources = [self.root / name for name in ("w.nc", "Q.nc", "heating.nc")]
        for path in sources:
            path.write_text("source fingerprint")
        with mock.patch.multiple(workflow, w_file=sources[0], humidity_file=sources[1], heating_file=sources[2]):
            signature = workflow.source_signature()
            np.savez_compressed(self.cache, **self.data, signature_json=np.array(json.dumps(signature)))
            sources[0].write_text("modified source fingerprint")
            with self.assertRaisesRegex(ValueError, "Cache inputs/settings changed"):
                workflow.load_columns()

    def test_end_to_end_exports_versioned_coefficients_and_uncertainty(self):
        code = self.root / "Code"
        code.mkdir()
        original = code / "select_valid_column.py"
        original.write_text("# original unchanged\n")
        before = workflow.digest(original)
        with contextlib.redirect_stdout(io.StringIO()):
            root = workflow.run(self.data, self.signature)
        self.assertEqual(workflow.digest(original), before)
        self.assertEqual(root, workflow.output_root / "synthetic")
        bundle = json.loads((root / "radiation_parameters.json").read_text())
        self.assertEqual(len(bundle["radiation_parameters"]), 12)
        self.assertFalse(bundle["metadata"]["diurnal_correction_applied"])
        self.assertEqual(bundle["metadata"]["fit_years"], list(range(2013, 2018)))
        self.assertIn(str(original), bundle["metadata"]["code_sha256"])
        for predictor in ("Q", "w"):
            with np.load(root / f"{predictor}_bootstrap.npz") as draws:
                self.assertEqual(draws["coefficients"].shape[:3], (6, 3, 2))
                np.testing.assert_allclose(draws["coefficients"][:, 2],
                                           draws["coefficients"][:, 0] + draws["coefficients"][:, 1])
        with (root / "coefficient_intervals.csv").open() as stream:
            intervals = list(csv.DictReader(stream))
        self.assertEqual(len(intervals), 18)
        self.assertTrue(all(float(r["lower_2_5"]) <= float(r["upper_97_5"]) for r in intervals))
        for filename in ("sampling_by_year.csv", "holdout_metrics.csv", "holdout_by_year.csv",
                         "cv_summary.csv", "cv_fold_scores.csv", "coefficient_fold_stability.csv",
                         "parameters_assignment.txt", "parameter_changes.csv", "README.txt",
                         "parameterization_metrics.csv", "parameterization_by_year.csv",
                         "model_input_projection.npz", "projection_errors.csv", "date_mapping.csv",
                         "prediction_verification_metrics.csv", "composite_verification_metrics.csv"):
            self.assertGreater((root / filename).stat().st_size, 0)
        figure_dir = workflow.figure_root / "Radiation_parameterization" / root.parent.name / root.name
        self.assertEqual(len(list(figure_dir.glob("*.png"))), 6)
        self.assertFalse((root / "figures").exists())
        for predictor in ("Q", "w"):
            jacobian_dir = workflow.figure_root / "Jacobian" / predictor / root.parent.name / root.name
            for stem in ("Jacobian", "Longwave", "Shortwave", "LW_SW_prediction_scatter"):
                self.assertGreater((jacobian_dir / f"{stem}.png").stat().st_size, 0)
            for stem in ("Longwave", "Shortwave", "LW_SW_prediction_scatter", "LW_SW_parameterization_scatter"):
                self.assertGreater((jacobian_dir / "heldout" / f"{stem}.png").stat().st_size, 0)
            self.assertFalse(any(jacobian_dir.rglob("*.pdf")))
            model_dir = root / workflow.PRIMARY / "final/Jacobian" / predictor
            composite = np.loadtxt(workflow.composite_dir / f"{predictor}_composite.txt")
            for component in ("LW", "SW"):
                expected = np.loadtxt(model_dir / f"Jacob_{component}.txt") @ composite
                np.testing.assert_allclose(np.loadtxt(model_dir / f"{component}_prediction.txt"), expected,
                                           rtol=1e-12, atol=1e-14)
            self.assertTrue((model_dir / "verification_metrics.csv").is_file())
        with (root / "composite_verification_metrics.csv").open() as stream:
            composite_scores = list(csv.DictReader(stream))
        self.assertEqual(len(composite_scores), 4)
        relative_lon = ((np.arange(self.data["longitudes"].size) - self.data["longitudes"].size // 2)
                        * (self.data["longitudes"][1] - self.data["longitudes"][0]))
        window = (relative_lon >= -50) & (relative_lon <= 50)
        for row in composite_scores:
            self.assertEqual(row["intercept_applied"], "False")
            model_dir = root / workflow.PRIMARY / "final/Jacobian" / row["predictor"]
            predicted = np.loadtxt(model_dir / f"{row['component']}_prediction.txt")[:, window]
            observed = np.loadtxt(workflow.composite_dir / f"{row['component']}_composite.txt")[:, window]
            expected = workflow.metrics(predicted, observed)
            for name in ("rmse", "bias", "r", "r2", "amplitude_ratio"):
                self.assertAlmostEqual(float(row[name]), expected[name], places=10)
        with (root / "prediction_verification_metrics.csv").open() as stream:
            plotted_metrics = list(csv.DictReader(stream))
        self.assertEqual(len(plotted_metrics), 12)
        for row in plotted_metrics:
            source = "holdout_metrics.csv" if row["model"] == "full_profile_regression" else "parameterization_metrics.csv"
            with (root / source).open() as stream:
                reference = next(r for r in csv.DictReader(stream) if r["predictor"] == row["predictor"]
                                 and r["strategy"] == workflow.PRIMARY and r["component"] == row["component"]
                                 and r["space"] == row["space"])
            self.assertEqual(row["training_years"], "2013,2014,2015")
            self.assertEqual(row["test_years"], "2016,2017")
            for name in ("rmse", "bias", "r", "r2", "amplitude_ratio"):
                self.assertAlmostEqual(float(row[name]), float(reference[name]), places=10)
        with (root / "parameterization_metrics.csv").open() as stream:
            reduced_rows = list(csv.DictReader(stream))
        self.assertEqual(len(reduced_rows), 18)
        for predictor in ("Q", "w"):
            selected = workflow.select_years(self.data, list(range(2013, 2018)))
            arrays, _ = workflow.anomalies(selected, predictor, [2013, 2014, 2015])
            test = np.isin(workflow.year_labels(selected[f"{predictor}_day"]), workflow.test_years)
            with np.load(root / "model_input_projection.npz") as projections:
                model_inputs = arrays["X"][test] @ projections[predictor].T
            prediction, observed = {}, {}
            for component in ("LW", "SW"):
                directory = root / workflow.PRIMARY / "evaluation"
                coefficients = np.loadtxt(directory / "Kuang_coefficients" / predictor
                                          / f"{component}_coefficients.txt", ndmin=2)
                prediction[component] = model_inputs @ coefficients.T
                observed[component] = arrays[component][test] @ workflow.modal_projector(selected["plev"]).T
                with np.load(directory / "Jacobian" / predictor / f"fit_{component}.npz") as fit:
                    np.testing.assert_array_equal(fit["reference_years"], [2013, 2014, 2015])
                with np.load(root / workflow.PRIMARY / "final/Jacobian" / predictor
                             / f"fit_{component}.npz") as fit:
                    np.testing.assert_array_equal(fit["reference_years"], np.arange(2013, 2018))
            prediction["NET"] = prediction["LW"] + prediction["SW"]
            observed["NET"] = observed["LW"] + observed["SW"]
            for component in workflow.COMPONENTS:
                row = next(r for r in reduced_rows if r["predictor"] == predictor
                           and r["strategy"] == workflow.PRIMARY and r["component"] == component)
                expected = workflow.metrics(prediction[component], observed[component])
                self.assertAlmostEqual(float(row["rmse"]), expected["rmse"])
                self.assertAlmostEqual(float(row["r2"]), expected["r2"])
        with self.assertRaises(FileExistsError):
            workflow.run(self.data, self.signature)
        self.assertFalse((self.root / "Files/Jacobian").exists())
        self.assertFalse((self.root / "Files/Kuang_coefficients").exists())

    def test_main_reuses_all_date_cache_without_event_or_olr_files(self):
        sources = [self.root / name for name in ("w.nc", "Q.nc", "heating.nc")]
        for path in sources:
            path.write_text("source fingerprint")
        with mock.patch.multiple(workflow, w_file=sources[0], humidity_file=sources[1], heating_file=sources[2],
                                 make_plots=False):
            signature = workflow.source_signature()
            np.savez_compressed(self.cache, **self.data, signature_json=np.array(json.dumps(signature)))
            before = workflow.digest(self.cache)
            with contextlib.redirect_stdout(io.StringIO()):
                root = workflow.main()
        self.assertEqual(workflow.digest(self.cache), before)
        bundle = json.loads((root / "radiation_parameters.json").read_text())
        self.assertFalse(bundle["metadata"]["kelvin_event_selection"])
        self.assertEqual(bundle["metadata"]["fit_years"], list(range(2013, 2018)))
        self.assertEqual(bundle["metadata"]["test_years"], [2016, 2017])
        self.assertEqual(len(bundle["radiation_parameters"]), 12)
        for predictor in ("Q", "w"):
            self.assertTrue((root / "standardized_tuned/final/Kuang_coefficients"
                             / predictor / "LW_coefficients.txt").exists())

    def test_2007_2010_refit_and_2010_verification_use_separate_years(self):
        data = {key: value.copy() for key, value in self.data.items()}
        data["years"] -= 6
        for key in ("days", "Q_day", "w_day"):
            data[key] = np.array([f"{int(str(day)[:4])-6}{str(day)[4:]}" for day in data[key]],
                                 dtype="datetime64[D]")
        signature = {**self.signature, "start": "2007-01-01", "end": "2010-12-31"}
        with mock.patch.multiple(workflow, start_date=np.datetime64("2007-01-01"),
                                 end_date=np.datetime64("2010-12-31"), test_years=[2010],
                                 sampling_scope="Daytime and nighttime CloudSat sampling.",
                                 test_status="2010 verification.", make_plots=False):
            workflow.validate_settings()
            with contextlib.redirect_stdout(io.StringIO()):
                root = workflow.run(data, signature)
        bundle = json.loads((root / "radiation_parameters.json").read_text())
        self.assertEqual(bundle["metadata"]["fit_years"], [2007, 2008, 2009, 2010])
        self.assertEqual(bundle["metadata"]["development_years"], [2007, 2008, 2009])
        self.assertEqual(bundle["metadata"]["test_years"], [2010])
        self.assertEqual(bundle["metadata"]["test_status"], "2010 verification.")
        self.assertEqual(len(bundle["radiation_parameters"]), 12)
        self.assertIn("Daytime and nighttime", (root / "parameters_assignment.txt").read_text())
        for predictor in ("Q", "w"):
            for partition, years in (("evaluation", [2007, 2008, 2009]),
                                     ("final", [2007, 2008, 2009, 2010])):
                path = root / workflow.PRIMARY / partition / "Jacobian" / predictor / "fit_LW.npz"
                with np.load(path) as fit:
                    np.testing.assert_array_equal(fit["reference_years"], years)



class ParameterTests(unittest.TestCase):
    def test_metrics_use_matching_finite_pairs_for_composites(self):
        score = workflow.metrics(np.array([1., 20., np.nan, 5.]), np.array([1., np.nan, 3., 4.]))
        self.assertEqual(score["n_pairs"], 2)
        self.assertAlmostEqual(score["rmse"], np.sqrt(.5))
        self.assertAlmostEqual(score["bias"], .5)
        self.assertAlmostEqual(score["r"], 1.)
        self.assertAlmostEqual(score["r2"], 1. - 1. / 4.5)
        self.assertAlmostEqual(score["amplitude_ratio"], 4. / 3.)

    def test_native_parameters_and_one_kelvin_response_reproduce_pipeline(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(100, 15)) * np.geomspace(1e-6, 1e-3, 15)
        Y = rng.normal(size=(100, 15)) + 2
        model = workflow.fit_regression(X, Y, "standardized_tuned", 1)
        J, b, _, _ = workflow.native_parameters(model)
        np.testing.assert_allclose(model.predict(X), X @ J.T + b, atol=1e-12)
        delta = np.zeros(15)
        delta[6] = workflow.CP / workflow.LV
        difference = model.predict(X[:1] + delta) - model.predict(X[:1])
        np.testing.assert_allclose(difference[0], J[:, 6] * delta[6], rtol=1e-11, atol=1e-12)

    def test_standardized_fit_is_invariant_to_humidity_unit_conversion(self):
        rng = np.random.default_rng(9)
        X = rng.normal(size=(120, 15)) * np.geomspace(1e-6, 1e-3, 15)
        Y = rng.normal(size=(120, 15))
        kgkg = workflow.fit_regression(X, Y, "standardized_tuned", 3)
        gkg = workflow.fit_regression(X * 1000, Y, "standardized_tuned", 3)
        Jkg, _, _, _ = workflow.native_parameters(kgkg)
        Jg, _, _, _ = workflow.native_parameters(gkg)
        np.testing.assert_allclose(kgkg.predict(X), gkg.predict(X * 1000), atol=1e-12)
        np.testing.assert_allclose(Jkg, Jg * 1000, rtol=1e-11, atol=1e-9)


class ExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="all-date-radiation-tests-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.days = np.array([
            "2012-12-31", "2013-01-01", "2013-01-02", "2014-01-10", "2014-06-15",
            "2015-01-10", "2015-06-15", "2016-01-10", "2016-06-15", "2017-01-10",
            "2017-12-31", "2018-01-01"], dtype="datetime64[D]")
        cls.plev = np.array([10000, 15000, 20000, 25000, 30000, 40000, 50000,
                             60000, 70000, 80000, 85000, 90000, 92500, 95000, 100000.])
        cls.lat = np.array([5., 0., -5.])
        cls.lon = np.arange(4) * 90.
        rng = np.random.default_rng(11)
        shape = (cls.days.size, cls.plev.size, cls.lat.size, cls.lon.size)
        latent = rng.normal(size=shape).astype(np.float32)
        q = (latent * np.geomspace(1e-6, 1e-3, 15)[None, :, None, None]).astype(np.float32)
        w = (.04 * latent + .01 * rng.normal(size=shape)).astype(np.float32)
        lw = (-1.5 + .2 * latent).astype(np.float32)
        sw = (1.5 - .1 * latent).astype(np.float32)
        sw[1, :, 2, 0] = 0.0  # Finite zero heating is still a valid profile.
        q[1, 0, 0, 0] = np.nan
        w[1, 1, 1, 1] = np.nan
        lw[3, 2, 2, 2] = np.nan
        sw[5, 3, 0, 2] = np.nan
        cls.fields = {"Q": q, "w": w, "LW": lw, "SW": sw}
        cls.indices = {
            "w": np.arange(cls.days.size),
            "Q": np.delete(np.arange(cls.days.size), 2),
            "heat": np.delete(np.arange(cls.days.size), 4)}
        cls.shared = np.array([1, 3, 5, 6, 7, 8, 9, 10])
        composites = cls.root / "composites"
        composites.mkdir()
        np.savetxt(composites / "plev.txt", cls.plev)
        for name, values in cls.fields.items():
            np.savetxt(composites / f"{name}_composite.txt", np.nanmean(values[cls.shared], axis=(0, 2)))
        for filename, owner, names, dimensions in (
            ("Q.nc", "Q", ("Q",), ("time", "plev", "lat", "lon")),
            ("w.nc", "w", ("w",), ("time", "plev", "lat", "lon")),
            ("heating.nc", "heat", ("LW", "SW"), ("time", "lev", "latitude", "longitude")),
        ):
            selected = cls.indices[owner]
            dates = cls.days[selected]
            with nc.Dataset(cls.root / filename, "w") as ds:
                for name, size in zip(dimensions, (selected.size, *shape[1:])):
                    ds.createDimension(name, size)
                time = ds.createVariable("time", "f8", ("time",))
                if owner == "w":
                    time.units = "day as %Y%m%d.%f"
                    time[:] = [float(str(day).replace("-", "")) + .375 for day in dates]
                else:
                    time.units = "days since 2000-01-01"
                    time[:] = (dates - np.datetime64("2000-01-01")).astype(int)
                for name, values in zip(dimensions[1:], (cls.plev, cls.lat, cls.lon)):
                    ds.createVariable(name, "f8", (name,))[:] = values
                for name in names:
                    variable = ds.createVariable("Q"+name if name in ("LW", "SW") else name,
                                                 "f4", dimensions, fill_value=-9999)
                    values = cls.fields[name][selected]
                    variable[:] = np.where(np.isfinite(values), values, -9999)
                    variable.units = "kg kg**-1" if name == "Q" else "m s-1" if name == "w" else "K day-1"
        patcher = mock.patch.multiple(
            workflow, project_dir=cls.root, w_file=cls.root / "w.nc", humidity_file=cls.root / "Q.nc",
            heating_file=cls.root / "heating.nc", cache_file=cls.root / "columns.npz", chunk_days=3,
            output_root=cls.root / "results", reference_params=cls.root / "Params.py", run_name="synthetic",
            figure_root=cls.root / "Figure",
            composite_dir=composites,
            ridge_alphas=[.01, 1., 100.], bootstrap_samples=2, make_plots=False)
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.data, cls.signature = workflow.load_columns()

    def test_all_shared_dates_and_complete_columns_enter_exactly_once(self):
        np.testing.assert_array_equal(self.data["days"], self.days[self.shared])
        self.assertEqual(self.signature["selection"], "all_available_dates_once")
        self.assertEqual(len(self.signature["sources"]), 3)
        for predictor in ("Q", "w"):
            selected_fields = {name: self.fields[name][self.shared] for name in (predictor, "LW", "SW")}
            valid = np.all(np.isfinite(selected_fields[predictor]) & np.isfinite(selected_fields["LW"])
                           & np.isfinite(selected_fields["SW"]), axis=1)
            np.testing.assert_array_equal(self.data[f"{predictor}_X"],
                                          selected_fields[predictor].transpose(0, 2, 3, 1)[valid])
            np.testing.assert_array_equal(self.data[f"{predictor}_valid_count"], valid.sum(axis=(1, 2)))
            keys = np.column_stack([self.data[f"{predictor}_day"].astype(int),
                                    self.data[f"{predictor}_lat"], self.data[f"{predictor}_lon"]])
            self.assertEqual(np.unique(keys, axis=0).shape[0], int(valid.sum()))
        self.assertFalse(np.array_equal(self.data["Q_lat"], self.data["w_lat"]))

    def test_finite_zero_heating_is_retained(self):
        selected = ((self.data["Q_day"] == np.datetime64("2013-01-01"))
                    & (self.data["Q_lat"] == 2) & (self.data["Q_lon"] == 0))
        self.assertEqual(int(selected.sum()), 1)
        np.testing.assert_array_equal(self.data["Q_SW"][selected], np.zeros((1, 15)))

    def test_event_sample_dates_do_not_change_daily_reference_statistics(self):
        requested = self.days[[1, 5, 1]]
        with contextlib.redirect_stdout(io.StringIO()):
            subset = workflow.extract_columns(
                start=workflow.start_date, end=workflow.end_date, bound=workflow.latitude_bound,
                sources={"Q": self.root / "Q.nc", "w": self.root / "w.nc", "heat": self.root / "heating.nc"},
                chunk_size=2, sample_days=requested)
        np.testing.assert_array_equal(subset["days"], self.data["days"])
        for variable in ("Q", "w", "LW", "SW"):
            for statistic in ("sum", "count"):
                np.testing.assert_allclose(subset[f"{statistic}_{variable}"],
                                           self.data[f"{statistic}_{variable}"], atol=1e-12)
        for predictor in ("Q", "w"):
            selected = np.isin(self.data[f"{predictor}_day"], requested)
            for name in ("X", "LW", "SW", "day", "lat", "lon"):
                np.testing.assert_array_equal(subset[f"{predictor}_{name}"],
                                              self.data[f"{predictor}_{name}"][selected])

    def test_inclusive_dates_and_matching_source_indices(self):
        self.assertEqual(self.data["days"][0], np.datetime64("2013-01-01"))
        self.assertEqual(self.data["days"][-1], np.datetime64("2017-12-31"))
        for col, owner in enumerate(("w", "Q", "heat")):
            np.testing.assert_array_equal(self.days[self.indices[owner][self.data["time_indices"][:, col]]],
                                          self.data["days"])

    def test_reference_means_use_only_shared_training_dates(self):
        selected = self.shared[workflow.year_labels(self.days[self.shared]) < 2015]
        for variable in ("Q", "w", "LW", "SW"):
            actual = workflow.reference_mean(self.data, variable, [2013, 2014])
            expected = np.nanmean(self.fields[variable][selected].astype(float), axis=(0, 3))
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_cache_rejects_changed_settings_and_event_selection(self):
        with mock.patch.object(workflow, "latitude_bound", 2.):
            with self.assertRaisesRegex(ValueError, "Cache inputs/settings changed"):
                workflow.load_columns()
        old_cache = self.root / "old_columns.npz"
        signature = {**self.signature, "selection": "kelvin_event_dates", "version": 1}
        np.savez_compressed(old_cache, **self.data, signature_json=np.array(json.dumps(signature)))
        with mock.patch.object(workflow, "cache_file", old_cache):
            with self.assertRaisesRegex(ValueError, "Cache inputs/settings changed"):
                workflow.load_columns()

    def test_main_prepares_columns_and_constructs_without_event_or_olr_files(self):
        fresh_cache = self.root / "fresh_columns.npz"
        with mock.patch.object(workflow, "cache_file", fresh_cache):
            with contextlib.redirect_stdout(io.StringIO()):
                root = workflow.main()
        self.assertTrue(fresh_cache.is_file())
        bundle = json.loads((root / "radiation_parameters.json").read_text())
        self.assertFalse(bundle["metadata"]["kelvin_event_selection"])
        self.assertEqual(bundle["metadata"]["n_shared_dates"], self.shared.size)
        self.assertEqual(len(bundle["radiation_parameters"]), 12)
        with (root / "date_mapping.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), self.shared.size)


if __name__ == "__main__":
    unittest.main()
