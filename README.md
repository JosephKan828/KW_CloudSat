# KW_CloudSat: Kelvin-wave radiative coupling

This project identifies Kelvin-wave events from outgoing longwave radiation
(OLR), fits linear mappings from ERA5 vertical velocity or specific humidity to
CloudSat radiative heating, and projects those mappings onto two vertical modes.
The integrated parameterization workflow uses **2013-01-01 through 2017-12-31**,
within **5°S–5°N**, using complete columns from **all available shared daily
timestamps**, without Kelvin-wave selection. The legacy event-based workflow
uses a separate catalogue indexed against 2006-01-01 through 2017-12-31.
A separate **2007-01-01 through 2010-12-31** all-date run uses the same fitting
and projection routines, with its own cache, data exports, and PNG figures.

This README describes the files currently under `Code/`. Regression uses
**separate Ridge models for velocity and humidity**, each with longwave and
shortwave responses. For construction and verification together, edit the
settings at the top of `Code/construct_radiation_parameterization.py` and run it.
The older Jacobian and coefficient scripts remain available for individual steps.

## Files and workflow

| File | Purpose |
| --- | --- |
| [Code/construct_radiation_parameterization.py](Code/construct_radiation_parameterization.py) | Construct moisture/velocity parameterizations from all complete 2013–2017 daily columns, verify saved composite profiles, and retain held-out diagnostics. Settings are at the top. |
| [Code/construct_radiation_parameterization_2007_2010.py](Code/construct_radiation_parameterization_2007_2010.py) | Reuse the integrated calculation for all complete 2007–2010 columns; tune on 2007–2009, verify on 2010, then refit on all four years. |
| [Code/check_moisture_top_levels.py](Code/check_moisture_top_levels.py) | Compare saved moisture predictions with the 100/150-hPa humidity input columns zeroed, without changing or refitting the original models. |
| [Code/KW_selection.py](Code/KW_selection.py) | Filter OLR in frequency–wavenumber space, select strong local minima, and save event indices and OLR plots. |
| [Code/select_valid_column.py](Code/select_valid_column.py) | Collocate event-centered atmospheric columns, select complete profiles, fit heating Jacobians, and compare predictions with saved composites. |
| [Code/calc_kuang_coefficients.py](Code/calc_kuang_coefficients.py) | Apply the Jacobians to two velocity modes or one 500-hPa humidity perturbation, then fit two heating-mode coefficients. |
| [Code/utils.py](Code/utils.py) | Provide optional plotting style, atmospheric profiles, and sine basis functions. The analysis scripts currently define their own settings and do not import this module. |
| [Code/tests/test_kw_selection_netcdf4.py](Code/tests/test_kw_selection_netcdf4.py) | Synthetic-wave checks for filtering, amplitude preservation, events, dates, and invalid OLR inputs. Contains a legacy script reference; see [Tests](#tests). |
| [Code/tests/test_select_valid_column.py](Code/tests/test_select_valid_column.py) | Check coordinate mapping, finite-pair metrics, separate regression masks, saved outputs, and rejection of inconsistent grids/dates. |
| [Code/tests/test_calc_kuang_coefficients.py](Code/tests/test_calc_kuang_coefficients.py) | Check modal projection, humidity scaling, normalization, and pressure validation. One check depends on a removed notebook; see [Tests](#tests). |
| [Code/tests/test_construct_radiation_parameterization.py](Code/tests/test_construct_radiation_parameterization.py) | Check column extraction, year splits, reduced inputs, evaluation exports, and bootstrap intervals. |

For integrated construction, run:

```bash
python Code/construct_radiation_parameterization.py
```

The script reads ERA5 and CloudSat directly, prepares or reuses the raw-column
cache, and constructs both `Q` and `w` parameterizations without an OLR or event
CSV input. Verification uses the existing `Files/Composites/k=1~13/{w,Q,LW,SW}_composite.txt`
and `Files/Composites/k=1~13/plev.txt`, matching the original verification.

The individual legacy steps are:

1. **OLR → event CSVs:** `KW_selection.py`.
2. **Events + ERA5 + CloudSat → Jacobians:** `select_valid_column.py`.
   It shares the all-date column preparation and predictor standardization,
   retaining event-based sampling and its fixed Ridge penalty. By default it
   reuses existing composites; set `generate_composites=True` to regenerate them.
3. **Jacobians → modal coefficients:** `calc_kuang_coefficients.py`.

The approaches keep separate output subfolders:

| Approach | Jacobian data | Jacobian and verification figures |
| --- | --- | --- |
| `select_valid_column.py`: Kelvin-event columns | `Files/Jacobian/{w,Q}/event_selected/k=1~13/` | `Figure/Jacobian/{w,Q}/event_selected/k=1~13/` |
| `construct_radiation_parameterization.py`: all complete daily columns | `Files/Radiation_parameterization/all_dates_2013_2017/<timestamp>/<strategy>/{evaluation,final}/Jacobian/{w,Q}/` | `Figure/Jacobian/{w,Q}/all_dates_2013_2017/<timestamp>/` |
| `construct_radiation_parameterization_2007_2010.py`: all complete daily columns | `Files/Radiation_parameterization/all_dates_2007_2010/<timestamp>/<strategy>/{evaluation,final}/Jacobian/{w,Q}/` | `Figure/Jacobian/{w,Q}/all_dates_2007_2010/<timestamp>/` |

The standalone coefficient script reads all three sets and groups its exports
under `Files/Kuang_coefficients/<approach>/`, with `w` and `Q` subfolders. The
integrated script also keeps its coefficients and comparison reports inside
the all-date run directory. Both fitting approaches read the same
composite bundle under `Files/Composites/k=1~13/`, containing
`LW_composite.txt`, `SW_composite.txt`, `w_composite.txt`, `Q_composite.txt`, and
`plev.txt`. Changing the selected band changes the composite folder in
`select_valid_column.py`; set `composite_dir` in the integrated and sensitivity
scripts to that same folder when comparing another band.

## Inputs and execution

Dependencies: Python, NumPy, SciPy, Matplotlib, netCDF4, and scikit-learn.
Plots use Matplotlib's noninteractive `Agg` backend. Data paths below are source
defaults and should be edited for another machine.

| Input | Default location | Variables and layout |
| --- | --- | --- |
| OLR anomalies | `/work/DATA/Satellite/OLR/olr_anomaly.nc` | `olr(time, lat, lon)`, normally W m⁻²; daily CF time coordinates. |
| ERA5 geometric vertical velocity | `/data92/b11209013/ERA5_GRIB/Data/tropical_-10_10/w.nc` | `w(time, plev, lat, lon)`, m s⁻¹; `plev` in Pa. |
| ERA5 specific humidity | `/data92/b11209013/ERA5_GRIB/Data/tropical_-10_10/Q.nc` | `Q(time, plev, lat, lon)`, kg kg⁻¹; same dates/grid as `w`. |
| Gridded CloudSat heating | `/data92/b11209013/CloudSat/DATA/QR_gridded_15layer_-5_5.nc` | `QLW`, `QSW`, each `(time, lev, latitude, longitude)`, K day⁻¹; `lev` in Pa. |
| Saved composites | `Files/Composites/k=1~13/{w,Q,LW,SW}_composite.txt`, plus `Files/Composites/k=1~13/plev.txt` | Composites are `(pressure level, relative longitude)` with native predictor units or K day⁻¹ heating; pressure is Pa. |

The scripts expect geometric `w` already. They do not convert pressure velocity
ω to `w` or regrid ERA5/CloudSat. Units
are assumed as above rather than converted from arbitrary unit strings.
For composite verification, composites must already use event-centered
longitude ordering and a compatible event selection; only their shapes and
pressure coordinates are checked.

**For the legacy event-based workflow, connect the event paths before running.** The selector writes to
`Files/KW_events_netcdf4/`, but regression currently reads `Files/KW_events/`.
To use newly selected events, change `event_file` in `select_valid_column.py` to:

```python
event_file = project_dir / "Files" / "KW_events_netcdf4" / f"{band_name}.csv"
```

Keep regression's `event_start`/`event_end` consistent with the selector's
`start_date`/`end_date`. Choose the same `k_min, k_max` in the regression and
coefficient scripts. The selector produces seven bands; the other scripts
process only their configured band, initially `k=1~13`.

After editing settings, run from the repository root:

```bash
python Code/KW_selection.py
python Code/select_valid_column.py
python Code/construct_radiation_parameterization.py
python Code/construct_radiation_parameterization_2007_2010.py
python Code/calc_kuang_coefficients.py
```

The coefficient script processes all three sets by default. For an event-only
workflow, set `approaches=("event_selected",)` at the top of that script and
omit integrated construction from this sequence.

## Separate 2007–2010 construction

Run `python Code/construct_radiation_parameterization_2007_2010.py` to create
the pre-April-2011-anomaly comparison. It calls the existing integrated workflow
with 2007–2009 development years, three year-grouped tuning folds, and 2010
verification. Final Jacobians and coefficients use all complete 2007–2010
columns. Native fixed Ridge, native tuned Ridge, and standardized tuned Ridge
outputs are retained, using the same penalty candidates and 200 month-block
bootstrap replicates as the 2013–2017 workflow.

The cache is `Files/Radiation_column_cache/all_dates_2007_2010.npz`; results use
`Files/Radiation_parameterization/all_dates_2007_2010/<timestamp>/`. The main
set is under `standardized_tuned/final/`. Summary PNGs are under
`Figure/Radiation_parameterization/all_dates_2007_2010/<timestamp>/`; Jacobian
and composite-verification PNGs use the separate paths in the table above.

This period includes daytime and nighttime sampling. No correction to a fully
resolved diurnal mean is applied. Composite verification reuses the existing
2006–2017 event bundle without modifying it; it is a diagnostic, while the
individual-column verification uses the reserved 2010 data.

## Integrated 2013–2017 construction and verification

`Code/construct_radiation_parameterization.py` keeps the existing script style:
paths and scientific settings at the top, followed by column preparation,
regression, projection, and verification functions. It is self-contained and
does not import the superseded calibration or comparison scripts.

The script uses every calendar day shared by ERA5 velocity, ERA5 humidity,
and CloudSat within `start_date` and `end_date`, inclusive. These are daily
products, whose time-of-day labels differ, so records are matched by calendar
day. Missing dates are allowed; duplicate daily records are rejected. Each
complete latitude/longitude column on each shared date enters **once**.

A valid column has finite LW and SW heating at every pressure level, plus a
complete profile of the current predictor. Finite zero heating remains valid.
Moisture and velocity use separate masks and regressions; a missing humidity
profile does not remove a velocity sample. Reference means use shared daily
records in the corresponding training years only.

1. Tune LW/SW Ridge penalties on **2013–2015**, leaving one development year
   out at a time. Reference means and predictor scales use fold-training years
   only. The loss equally weights LW, SW, and net heating in the two original
   heating-mode coordinates.
2. Fit on **2013–2015** and verify on **2016–2017**. Save both the full-profile
   regression scores and the reduced Q500/two-velocity-mode scores. These test
   years were inspected in earlier analyses, so their evaluation is diagnostic.
3. Refit on **2013–2017** using the development-selected penalties. Export
   `beta1`, `beta2`, and the four `alpha` coefficients for both LW and SW.
   `standardized_tuned` supplies the main parameter bundle; native fixed and
   tuned fits remain as comparisons. Bootstrap intervals use calendar months.
4. Apply the final native-unit Jacobians directly to `w_composite.txt` and
   `Q_composite.txt`: `heating_prediction = Jacobian @ predictor_composite`.
   Omit the intercept, additional reference-mean subtraction, and humidity
   conversion, exactly as in `select_valid_column.py`. Compare with the saved
   LW/SW composites over **−50° to +50° relative longitude**, at all levels.

Construction still uses all available valid 2013–2017 columns; the composite
profiles are inputs to verification only. Their catalogue and date range are
not inferred from the text arrays, so these are composite diagnostics rather
than an independent held-out evaluation. Edit `composite_dir` and
`comparison_window` at the top of the script to use other compatible composites.

The Q500 conversion, original density-weighted velocity inputs, and heating-mode
normalization are unchanged. Reduced verification uses `q500=(Lv/Cp)*Q500`
and fits density-weighted velocity anomalies onto the two stored velocity
profiles at native pressure levels within 0–14 km. It applies evaluation
coefficients without an intercept, as in the reduced dynamical model. This
input reduction can lose skill relative to the full-profile regression; its
scores are reported separately. Tuning still scores the full-profile
regression projected onto heating modes.

Results go to `Files/Radiation_parameterization/all_dates_2013_2017/<timestamp>/`.
The earlier event-selected results remain under their original band directory.

- `radiation_parameters.json` and `parameters_assignment.txt`: final parameters
  from all five years. The JSON also records years, penalties, units, and hashes.
- `<strategy>/{evaluation,final}/{Jacobian,Kuang_coefficients}/{Q,w}/`: native
  Jacobians, intercepts, coefficients, references, scales, and unit responses.
- `holdout_metrics.csv`, `holdout_by_year.csv`: full-profile regression scores.
- `parameterization_metrics.csv`, `parameterization_by_year.csv`: reduced-form
  modal scores using held-out data and evaluation coefficients.
- `modal_projection.npz`, `model_input_projection.npz`: reproducible output and
  input maps. The latter maps native predictor anomalies to model amplitudes.
- `projection_errors.csv`, CV reports, fold stability, and coefficient intervals:
  projection, tuning, and sampling uncertainty reports.
- `date_mapping.csv`: every shared date, its original source indices, and the
  number of complete columns for each predictor, including dates with none.
- `composite_verification_metrics.csv`: finite-pair composite pattern r, R²,
  amplitude ratio, RMSE, bias, and pair count for both predictors and LW/SW.
  Each primary final Jacobian directory also contains `LW_prediction.txt`,
  `SW_prediction.txt`, `relative_longitude.txt`, and `verification_metrics.csv`.

Figures are saved as PNG files under the existing `Figure/` directory:

- `Figure/Jacobian/{w,Q}/all_dates_2013_2017/<timestamp>/Jacobian.png`:
  final `standardized_tuned` Jacobians in the original matrix-figure format,
  with LW/SW panels, pressure labels, and a shared symmetric color scale for
  each predictor. The same scales apply to the 2007–2010 plots: ±1,000 for
  humidity and ±10 for velocity, in native units. These linear scales make
  the values near 500 hPa visible while larger coefficients saturate.
  Colorbar extensions mark saturation, panel annotations retain the true
  maximum magnitudes, and the 500-hPa tick labels are bold. Adjust
  `jacobian_color_limits` in the shared script (use `None` for the full range).
- In those same predictor directories, `Longwave.png` and
  `Shortwave.png` compare predicted shading against observed contours,
  with an observed/predicted longitude-mean profile panel. Inputs are the saved
  w/Q composite profiles; targets are the saved LW/SW composites. These plots
  use the original relative-longitude window and native units.
- `LW_SW_prediction_scatter.png` uses the same finite composite pairs,
  the original full-range axes, and the 1:1 agreement line.
- The separate `heldout/` subdirectory retains the individual-column overlays
  and `LW_SW_prediction_scatter.png` for the full regression, plus
  `LW_SW_parameterization_scatter.png` for reduced inputs against observed
  heating modes, pooling modes 1–2. These use evaluation fits trained on
  2013–2015 and complete 2016–2017 test columns. Those scatter axes use a
  labelled 0.5–99.5 percentile zoom; the displayed fraction is reported and
  all pairs, including extremes, enter the annotated scores.
- `Figure/Radiation_parameterization/all_dates_2013_2017/<timestamp>/`:
  holdout scores, unit responses, and coefficient intervals.

`prediction_verification_metrics.csv` retains the individual-column scores
behind the secondary `heldout/` plots. The primary composite verification and
these held-out diagnostics answer different questions: response to the supplied
composite profiles, and predictive skill on individual columns, respectively.

To reproduce a reduced prediction, subtract the saved evaluation fit's
latitude-dependent predictor reference, apply the corresponding input map,
then multiply by the evaluation coefficient matrix transpose. For final-model
predictions, use the final fit's reference and coefficients together. Final
fits include the verification years and are not used for held-out scores.

All exports retain the daytime scope of the selected data; no 24-hour correction
is applied. Existing result directories and the downstream model's parameters
are preserved. Source changes invalidate the cache; set `rebuild_cache=True`
in the integrated script to rebuild it. The cache is
`Files/Radiation_column_cache/all_dates_2013_2017.npz`; its sampling-policy and
source signatures prevent reuse of an event-selected cache. All paths, dates,
and numerical settings are edited directly at the top of the script. There
are no command-line parser layers.

## Moisture upper-level sensitivity

Run `python Code/check_moisture_top_levels.py` after setting `run_dir` at the
top. Jacobian columns are humidity inputs and rows are heating outputs. The
script zeros the 100-hPa column, the 150-hPa column, or both, keeping the fitted
intercepts and all heating output levels. This checks removal from the existing
fit; it does not fit an alternative model without those inputs.

Composite comparisons use the final Jacobians and the original −50° to +50°
window, without an intercept. Individual-column comparisons use the evaluation
fits and their training-only references and intercepts on 2016–2017, also
reported separately by year. LW, SW, net heating, and output-level metrics are
saved under `<run_dir>/moisture_top_levels_sensitivity/`, together with the
modified matrices, composite predictions, input scales, and existing CV-fold
peak coefficients. Original fit files remain unchanged.

Figures go to `Figure/Jacobian/Q/all_dates_2013_2017/<timestamp>/top_levels_sensitivity/`
in PNG format. They compare composite patterns and mean profiles, RMSE by
output level, and native Jacobians with `J[:, j] * std(q_j)`. The latter shows
the partial response to one training standard deviation at each input level;
it helps compare inputs with very different humidity scales. It is not an
independent variance attribution because humidity levels are correlated.
Zeroing the top two input columns leaves the existing reduced Q500 coefficients
exactly unchanged, which the script checks numerically.

## `KW_selection.py`: Kelvin-wave events

### Algorithm

1. Read the requested OLR date/latitude slab, including the entire end date.
   Require finite OLR, uninterrupted daily sampling, paired latitudes across
   the equator, and an ascending, evenly spaced global longitude grid without
   a duplicate cyclic endpoint.
2. Subtract one time–longitude mean at each latitude, symmetrize across the
   equator, and take the arithmetic latitude mean:

   $$
   A=\mathrm{OLR}-\langle\mathrm{OLR}\rangle_{t,\lambda}(\phi),\qquad
   A_s(t,\phi,\lambda)=\frac{A(t,\phi,\lambda)+A(t,-\phi,\lambda)}{2}.
   $$

   `olr_raw = mean(A_s, latitude)` has shape `(time, longitude)`. This uses
   equal latitude weights and removes no additional seasonal climatology.
3. Use FFT over time and IFFT over longitude. Under this convention eastward
   waves have frequency `f` and planetary wavenumber `k` of the same sign.
   Retain conjugate spectral pairs satisfying all of:

   $$
   fk>0,\qquad k_{\min}\le |k|\le k_{\max},\qquad
   \frac{1}{P_{\max}}\le |f|\le\frac{1}{P_{\min}},
   $$

   $$
   \frac{\sqrt{g h_{\min}}\,|k|\,86400}{2\pi R_E}
   \le |f|\le
   \frac{\sqrt{g h_{\max}}\,|k|\,86400}{2\pi R_E}.
   $$

   `f` is cycles/day, `k` counts waves around the globe, and `sqrt(g*h)` is
   phase speed in m s⁻¹. Inversion produces `kw_recon`; the longitude
   transform's `n_lon` factor cancels on inversion, preserving OLR amplitude
   and units. The FFT assumes periodic time; no taper is applied.
4. Select points equal to the local minimum and below or equal to
   `-sigma_multiplier * kw_recon.std()`. Standard deviation uses all selected
   times/longitudes and `ddof=0`. Longitude wraps during the minimum search;
   time does not. Equal minima are retained without tracking or clustering.
   A zero-variance field produces no events.
5. Average filtered and raw OLR at each event's fixed longitude over the
   configured lags. Out-of-range dates are excluded, so sample counts can vary
   with lag. These composites are plotted rather than saved as text arrays.

### Settings, variables, and outputs

| Name | Default / shape | Meaning or scaling |
| --- | --- | --- |
| `k_ranges` | `(1,13), (1,3), (3,5), (5,7), (7,9), (9,11), (11,13)` | Inclusive bands; adjacent narrow bands share endpoints. |
| `period_min`, `period_max` | `2.5`, `30.0` days | Frequency bounds are their reciprocals. |
| `depth_min`, `depth_max` | `8.0`, `90.0` m | Equivalent-depth bounds. |
| `earth_radius`, `gravity` | `6.37122e6` m, `9.80665` m s⁻² | Spectral-filter constants. |
| `sigma_multiplier` | `2.77` | Threshold in each band's filtered standard deviation; OLR itself is not divided by σ. |
| `time_window` | `7` samples | Local-minimum search over ±3 days. |
| `longitude_half_width` | `15.0` degrees | Radius becomes `floor(radius / spacing + 0.5)` grid points on either side; full window is `2 * half_width_points + 1`, not a fixed 31 points. |
| `lag_days` | `10` | Composite spans −10 through +10 days. |
| `olr_raw`, `kw_recon` | `(n_time, n_lon)` | Unfiltered/filtered anomalies, in input OLR units. |
| `spectrum`, `kelvin_mask` | `(n_time, n_lon)` | Complex transform and Boolean band selection. |
| `time_idx`, `lon_idx` | One pair per event | Zero-based indices into selected OLR dates and the original OLR longitude axis; not ERA5 indices. |

Per-band outputs are `Files/KW_events_netcdf4/k=....csv`, with header
`time_idx,lon_idx`, and, when `make_plots=True`,
`Figure/KW_olr_netcdf4/k=.../{reconstruct,histogram,composite}.png`.
Reconstruction plots show at most the first 365 days.

## `select_valid_column.py`: heating Jacobians

### Collocation and sample construction

`calendar_days()` accepts CF time or ERA5's `day as %Y%m%d.fraction` convention
and reduces timestamps to calendar days. Event indices resolve against the
selected OLR dates. `nearest_longitude()` maps each OLR longitude **value** onto
the target grid by minimizing cyclic distance:

$$
d(\lambda_1,\lambda_2)
=\left|((\lambda_2-\lambda_1+180)\bmod360)-180\right|.
$$

OLR may have a different longitude grid. ERA5 velocity, humidity, and CloudSat
must share pressure levels, longitudes, and selected latitude rows. Their
daily timestamps must be unique and increasing. The script uses their shared
calendar days, allowing missing dates and different time-of-day labels. Events
without a shared daily record are skipped; original OLR catalogue indices remain
unchanged, and velocity/humidity/heating retain separate source time indices.

The script imports `extract_columns()`, `anomalies()`, `reference_mean()`,
`calendar_days()`, `fit_regression()`, and `native_parameters()` from the shared
all-date implementation. Extraction reads eight shared dates per chunk, converts
masked/infinite values to NaN, validates units and grids, and keeps a column only
when the current predictor, LW, and SW are finite at every level. Separate
predictor masks retain valid zero heating. Reference sums use float64 and every
shared day in the fitting period, including non-event days; reference means are
computed separately at each pressure and latitude. Anomalies use float64.

Only event dates contribute regression samples. Each event retains every valid
longitude/latitude column on its date. Multiple catalogue entries on a date
repeat those columns, preserving event weighting. Optional composite generation
uses `event_anomalies()` to subtract the same shared-day reference and roll each
event longitude to index `n_lon // 2`. Rolling the full longitude grid only
permutes regression samples, so fitting directly uses native-grid columns.
Regression uses no temporal lag stack or spatial smoothing. The event script
streams its selected columns directly; the all-date workflows' raw caches remain
separate.

| Variable | Shape | Role |
| --- | --- | --- |
| `columns` | Dictionary of raw columns, dates, coordinates, annual sums/counts | Shared preprocessing output, retaining regression columns only on event dates. |
| `predictor_selected` | `(L, N_lon, N_event, N_lat)` | Float64 event-centered anomalies, allocated only for optional composite generation. |
| `predictor_valid`, `LW_valid`, `SW_valid` | `(L, N)` | Complete columns; each longitude/event/latitude combination becomes a sample. |
| `J_LW`, `J_SW` | `(L, L)` | Rows: output heating levels; columns: input predictor levels. |
| `relative_lon` | `(N_lon,)` | `(arange(N_lon) - N_lon // 2) * dlon`, degrees. |
| `pressure_hpa` | `(L,)` | Pressure in Pa divided by 100, for plotting only. |

### Regression and unit scaling

For each predictor (`w`, `Q`), fit separate LW/SW models with
`StandardScaler()` followed by `Ridge(alpha=1.0, solver="svd", fit_intercept=True)`.
This uses the same predictor preprocessing as the primary all-date strategy,
with scales fitted only to the retained complete event columns. With samples in
the rows of standardized `X` and unscaled heating anomalies `Y`, the objective is:

$$
\min_{J,b}\;\|Y-XJ^T-\mathbf{1}b^T\|_F^2+\alpha\|J\|_F^2.
$$

All complete event-date columns enter the fit. Velocity and humidity are
fitted independently; their effects are not separated in a joint model.

| Quantity | Units / normalization |
| --- | --- |
| Velocity `w` | m s⁻¹ anomalies; standardize each input level during regression; no density weighting. |
| Specific humidity `Q` | kg kg⁻¹ anomalies; standardize each input level during regression; no multiplication by 1000 or `L_v/C_p`. |
| Heating `QLW`, `QSW` | K day⁻¹. |
| Velocity Jacobian | `(K day⁻¹) / (m s⁻¹)`. |
| Humidity Jacobian | `(K day⁻¹) / (kg kg⁻¹)`; a 1 g kg⁻¹ perturbation uses `J_Q * 0.001`. |

`ridge_alpha=1.0` applies to standardized inputs. Set
`standardize_predictors=False` for the native-unit fixed-penalty comparison.
Exported Jacobian columns are divided by their fitted predictor scales, and
intercepts are adjusted for scaler centering, so downstream calculations still
receive native-unit matrices. `fit_LW.npz` and `fit_SW.npz` retain the reference
means, reference years, scaler means/scales, intercepts, and sample counts.
The event workflow retains its fixed penalty and full-period fit; it does not
adopt year-grouped tuning or held-out evaluation. Consequently, its full-period
reference corresponds to the all-date workflows' final refit, rather than
their training-only evaluation references.

### Diagnostics and outputs

Composite predictions use `J @ predictor_composite`. Fitted intercepts are
saved but **omitted** from these predictions and subsequent modal responses.
There is no training/validation event split. Generated composites use the fitting
events; reused composites may use another catalogue. These are composite
diagnostics rather than independent validation on held-out events.

With `generate_composites=False` (the default), all three workflows read the same
existing verification bundle. With `generate_composites=True`, the script writes
`Files/Composites/k=1~13/{LW,SW,w,Q}_composite.txt` and `Files/Composites/k=1~13/plev.txt`. For LW, the input is
CloudSat `QLW` in K day⁻¹. At every pressure and latitude, remove the
time–longitude mean over shared days within `event_start` through `event_end`, select event dates,
map each OLR event longitude to the nearest target-grid longitude, and roll
that longitude to the center. `LW_selected` then has axes
`(level, relative longitude, event, latitude)`, so the composite is:

```python
LW_composite = smooth_composite(
    np.nanmean(LW_selected, axis=(2, 3), dtype=np.float64),
    longitude_step, composite_smoothing_degrees)
```

This pools finite event/latitude values, retaining valid zero heating, without
temporal lags or the complete-profile mask used for regression. It then applies
a **10° longitude moving average** (`composite_smoothing_degrees=10.0`), which
uses 40 grid cells at 0.25° spacing. Longitude wraps periodically, missing values
are excluded from each window, and a window with no finite samples remains NaN.
Set the width to zero to disable smoothing. The other three composites follow
the same construction, so LW/SW observations and w/Q inputs use the same filter.
The regression samples and fitted Jacobians are not smoothed. Smoothing happens
once during composite generation; reusing saved composites or reading them in
the integrated/sensitivity scripts applies no additional filter.

Outputs have 15 rows
and 1440 columns on the current data grid; zero relative longitude is column
720 (zero-based), and pressure levels remain in Pa. Headers record the event
catalogue, dates, number of events, units, averaging rule, and smoothing width. These shared
filenames are replaced when generation is enabled; set it to `False` to keep
using a supplied composite set. The exact recipe for the older deleted text
arrays is not documented, so new values may differ from those historical files.

For a **2013–2017** composite set, set the date range to 2013-01-01 through
2017-12-31 in both `KW_selection.py` and `select_valid_column.py`, then run them
in that order. Rebuild the event CSV after changing the selector dates: its time
indices refer to the chosen OLR subset. The legacy defaults remain 2006–2017.
Enable `generate_composites=True` when generating this new composite bundle.
The integrated `construct_radiation_parameterization.py` can then read these
composites while still fitting its Jacobians from all complete 2013–2017 columns.

Metrics use matching finite pairs across all pressure levels and **−50° to
+50°** relative longitude, with equal grid-point weights:

- `r`: centered Pearson pattern correlation.
- `amplitude_ratio`: standard deviation of prediction divided by observation.
- `r2`: `1 - sum((prediction-observation)^2) / sum((observation-mean(observation))^2)`;
  not generally `r**2`.
- `rmse`, `bias`: K day⁻¹; bias is prediction minus observation.
- `n_pairs`: finite-pair count. Undefined metrics are NaN.

Data go to `Files/Jacobian/{w,Q}/event_selected/k=.../`:

- `Jacob_LW.txt`, `Jacob_SW.txt`, `plev.txt`.
- `intercept_LW.txt`, `intercept_SW.txt`, `fit_info.txt`.
- `fit_LW.npz`, `fit_SW.npz`: native parameters, predictor scales, and daily references.
- `event_grid_mapping.csv`, recording dates and OLR/ERA5/CloudSat indices.
- `LW_prediction.txt`, `SW_prediction.txt`, `verification_metrics.csv`.

Figures in `Figure/Jacobian/{w,Q}/event_selected/k=.../` are `Longwave`, `Shortwave`,
`LW_SW_prediction_scatter`, and `Jacobian`, each in PNG format. LW/SW overlays
share a symmetric prediction color scale within each predictor; Jacobian panels
use the same linear scales as the all-date runs: ±1,000 for humidity and ±10
for velocity, in native units. Larger values saturate, colorbar extensions
mark clipping, and 500-hPa tick labels are bold. Set `jacobian_color_limits`
in `select_valid_column.py` to adjust these limits (`None` uses the full range).
Observed contours retain K day⁻¹ units.
Composite observation contours use `observation_contour_interval=0.1` K day⁻¹
in both fitting scripts, with thinner intermediate lines and labels every
0.2 K day⁻¹. Positive contours are solid, negative contours dashed, and the
zero contour dotted gray. Change that setting in both scripts to keep their
composite plots directly comparable.
Display scales do not change saved values or fitted coefficients.

## `calc_kuang_coefficients.py`: modal projection

### Atmosphere and basis

Use `z = linspace(0, 14000, 141)`: **141 heights at 100-m spacing**. Background
temperature, hydrostatic pressure, and density are:

$$
T(z)=T_0-\Gamma_T z,\qquad
p(z)=p_0\left(1-\frac{\Gamma_T z}{T_0}\right)^{g/(R\Gamma_T)},\qquad
\rho(z)=\frac{p(z)}{RT(z)}.
$$

| Setting | Default | Meaning |
| --- | --- | --- |
| `T0` | `300.0` K | Surface temperature. |
| `Gamma_T` | `0.0065` K m⁻¹ | Environmental lapse rate. |
| `gravity` | `9.81` m s⁻² | Gravity for the modal atmosphere. |
| `gas_constant` | `287.5` J kg⁻¹ K⁻¹ | Dry-air gas constant. |
| `p0` | `1.0e5` Pa | Surface pressure. |
| `heat_capacity` | `1004.5` J kg⁻¹ K⁻¹ | `C_p`; sets `Gamma_d = gravity / heat_capacity`. |
| `latent_heat` | `2.5e6` J kg⁻¹ | `L_v`; model-moisture conversion. |
| `humidity_pressure_pa` | `50000.0` Pa | Single perturbed humidity level. |
| `humidity_plot_amplitude_K` | `1.0` K | Model-moisture amplitude used only in plots. |

For `H = 14000 m`, define:

$$
G_1=\frac{\pi}{2}\sin\left(\frac{\pi z}{H}\right),\qquad
G_2=\frac{\pi}{2}\sin\left(\frac{2\pi z}{H}\right),\qquad
B=(\Gamma_d-\Gamma_T)[G_1,G_2].
$$

`G_stack = [G1, G2]` and `G_J_stack = B` both have shape `(141, 2)`.
The π/2, lapse-rate, and density factors define the coefficient normalization.

### Velocity normalization

The two velocity inputs follow the notebook's density-weighted convention:

$$
w_j(z)=\frac{G_j(z)}{86400\,\rho(z)},\qquad j=1,2.
$$

Density division and the day-to-second factor convert the prescribed modes
to geometric velocity in m s⁻¹ before applying the velocity Jacobian. Their peak
velocity is not normalized to 1 m s⁻¹. Linear interpolation maps them from
`p(z)` to ERA5 `plev`; input velocities outside the 0–14-km domain are zero.
`input_ERA5` has shape `(L, 2)`.

### Humidity normalization

`Q` is native ERA5 specific humidity; model moisture is
`q_model = (L_v / C_p) * Q`, expressed in kelvin. This `Q` is distinct from
radiative heating `QLW`/`QSW`.

Perturb **only the 500-hPa humidity input**, holding all other input levels
fixed. The grid must contain exactly one matching level. A unit model-moisture
perturbation requires:

$$
\delta Q_{500}=\frac{C_p}{L_v}\,(1\ \mathrm{K})
=0.0004018\ \mathrm{kg\,kg^{-1}}
=0.4018\ \mathrm{g\,kg^{-1}}.
$$

`input_ERA5` is `(L, 1)` with one nonzero entry. By the chain rule,
`d(heating)/d(q_model) = (C_p/L_v) * J_Q[:, i500]`. This is a single pressure-level
input rather than two humidity input modes.

### Projection and coefficient interpretation

1. Load `Files/Jacobian/{w,Q}/event_selected/k=.../{plev,Jacob_LW,Jacob_SW}.txt`
   for the event-selected approach, or
   `<all-date run>/<strategy>/final/Jacobian/{w,Q}/` for the all-date approach.
   Require finite square Jacobians, strictly increasing pressures in Pa, and
   pressure coverage of the full modal atmosphere.
2. Apply `heating_ERA5 = jacobian @ input_ERA5`, in K day⁻¹, then linearly
   interpolate the response to `p(z)` to obtain `heating_modes`.
3. Fit the density-weighted response with `np.linalg.lstsq` and reconstruct:

   $$
   C=\underset{C}{\arg\min}\;\|BC-\rho\,\mathrm{heating\_modes}\|_F^2,
   \qquad\widehat{\mathrm{heating}}=\frac{BC}{\rho}.
   $$

   All 141 equally spaced heights enter the fit. Density multiplies the
   response before fitting; no extra 86400 factor is applied to K day⁻¹ heating.
4. Save each input's relative projection error:

   $$
   \epsilon_j=
   \frac{\|\rho(\widehat{\mathrm{heating}}_j-\mathrm{heating}_j)\|_2}
        {\|\rho\,\mathrm{heating}_j\|_2}.
   $$

   Zero responses have undefined relative error, saved as NaN.

Coefficient **rows are output heating modes**. Velocity matrices are `(2, 2)`
with velocity input modes in columns; humidity matrices are `(2, 1)` with the
single 500-hPa moisture input in the column. These are amplitudes in the basis
`B/rho`, not heating rates at individual levels. For velocity input amplitudes
`a`, reconstruct `B @ C_w @ a / rho`. For a model-moisture perturbation
`delta_q_K`, reconstruct `B @ C_Q[:, 0] * delta_q_K / rho`, in K day⁻¹.

Humidity coefficient files use three input-unit conventions:

| File suffix | Scaling from default coefficient `C_K` |
| --- | --- |
| `*_coefficients.txt` | `C_K`: output-mode amplitudes per K of model moisture at 500 hPa. |
| `*_coefficients_per_kgkg.txt` | `C_K * (L_v / C_p)`: per kg kg⁻¹ specific humidity. |
| `*_coefficients_per_gkg.txt` | `C_K * (L_v / C_p) / 1000`: per g kg⁻¹. |

Increasing `latent_heat` reduces coefficients per model-moisture kelvin by the
chain rule and leaves velocity coefficients unchanged. Changing
`humidity_plot_amplitude_K` scales only plotted humidity responses and
reconstructions; saved coefficients and profile arrays retain unit amplitude.

Run `python Code/calc_kuang_coefficients.py` to project all three saved Jacobian sets.
It uses the original atmosphere, density weighting, and Q500 conversion for
all sets. `all_dates_run=None` selects the latest 2013–2017 run containing
`run_config.json`; set it to a particular run directory for a fixed source.
`early_dates_root` and `early_dates_run` select the 2007–2010 source in the same
way, independently of the 2013–2017 source.
`all_dates_strategy="standardized_tuned"` selects the primary final fit.

The approach-specific output roots are:

- `Files/Kuang_coefficients/event_selected/k=1~13/`
- `Files/Kuang_coefficients/all_dates_2013_2017/<timestamp>/<strategy>/`
- `Files/Kuang_coefficients/all_dates_2007_2010/<timestamp>/<strategy>/`

Each root contains `parameters_assignment.txt` with all 12 named Kuang
parameters and `radiation_parameters.json` with the same values, input-unit
conventions, source Jacobian paths, and source hashes. Rows of the velocity
matrix map to the first index of `alpha`; columns map to its second index.
The two moisture rows become `beta1` and `beta2` for each heating component.

The `w/` and `Q/` subfolders include LW/SW coefficient files,
`projection_errors.csv`, `normalization.txt`, and `mode_profiles.npz`.
The NPZ retains `z`, `p`, `rho`, `G_stack`, `G_J_stack`, `plev`, `input_ERA5`,
thermodynamic conversion constants, and LW/SW responses/reconstructions.
With `make_plots=True`, `verification.png` goes to
`Figure/Kuang_coefficients/<approach>/<band or run/strategy>/{w,Q}/`.
Projection uses the saved native-unit Jacobians directly; composite smoothing
is confined to verification.

## `utils.py`: helper definitions

- `set_matplotlib_style()` loads `~/KW_CloudSat/scientific.mplstyle`; the path
  uses that home-directory location rather than the script location.
- `get_background_profiles()` returns `(z, T, p, rho)` in m, K, Pa, and kg m⁻³,
  using the same lapse-rate atmosphere. Its grid has **71 heights at 200-m
  spacing**, compared with 141 heights at 100-m spacing in the coefficient script.
- `get_vertical_basis(z)` returns `G1, G2` with π/2 sine normalization and
  `H = z.max()`. It applies no density, time, or lapse-rate scaling itself.

## Computational scaling

OLR processing holds the selected latitude slab and time–longitude transforms
in memory. Each FFT filter costs approximately
`O(N_time * N_lon * (log N_time + log N_lon))`. Event extraction reads input
levels separately but retains `L * N_lon * N_event * N_lat` float32 values per
variable, approximately four bytes per value before masks and regression copies.
Memory therefore increases directly with event count and longitude resolution.
For `N` complete samples and `L` levels, with `N >= L`, each dense SVD Ridge
fit costs approximately `O(N * L^2 + L^3)`.

## Tests

The integrated workflow tests use `unittest` and temporary
synthetic inputs:

```bash
python -m unittest Code/tests/test_construct_radiation_parameterization.py -v
```

These check training-only preprocessing and tuning, original unit conventions,
reduced-input recovery, saved evaluation predictions, and the integrated entry
point's cache reuse and exports for both predictors.

To run the full suite, including the legacy scripts:

```bash
python -m unittest discover -s Code/tests -v
```

Two legacy references need attention before the whole suite can pass with the
present file layout:

- `test_kw_selection_netcdf4.py` points `SCRIPT` at the absent
  `Code/KW_selection_netcdf4.py`; the current selector is `Code/KW_selection.py`.
  The selector's opening docstring retains the old execution filename too.
- `test_calc_kuang_coefficients.py` reads the absent
  `Code/Calc_Kuang's_coefficient.ipynb` in its notebook-equivalence check.
  Its other checks use synthetic Jacobians directly.
