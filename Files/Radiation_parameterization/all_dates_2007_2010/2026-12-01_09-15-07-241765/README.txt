Construction: 2007-01-01 through 2010-12-31.
Verification years: 2010.
Scope: Daytime and nighttime CloudSat sampling before the April 2011 anomaly; not a fully resolved diurnal mean.

Construct and verify moisture and vertical-motion radiation parameterizations.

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


Evaluation and final outputs use different fitting years.
The exported parameter bundle is not automatically applied to Kuang-python or old runs.
To apply explicitly to an operator: for name,value in bundle['radiation_parameters'].items(): setattr(operator,name,value). Record the bundle path/hash with the model run.
Native Jacobians act on anomalies defined by each fit's saved latitude-dependent references.
holdout_metrics.csv scores full predictor profiles; parameterization_metrics.csv scores the reduced Q500/two-w-mode form, in modal coordinates without intercepts.
For reduced verification, first subtract the evaluation fit's predictor_reference at each sample latitude, then apply model_input_projection.npz and the evaluation coefficients.
For the final parameterization, use the final fit's references and coefficients instead.
Verification figures: /home/b11209013/KW_CloudSat/Figure/Radiation_parameterization/all_dates_2007_2010/2026-12-01_09-15-07-241765.
Jacobian figures: /home/b11209013/KW_CloudSat/Figure/Jacobian/{Q,w}/all_dates_2007_2010/2026-12-01_09-15-07-241765/Jacobian.png.
Longwave/Shortwave and LW_SW_prediction_scatter apply final J to saved w/Q composite profiles, without intercept.
Composite inputs: /home/b11209013/KW_CloudSat/Files/Composites/k=1~13; comparison window: (-50.0, 50.0) relative longitude.
The saved composites are already anomalies; their catalogue/years may differ from construction.
These are composite diagnostics, not an independent held-out evaluation.
Individual-column evaluation and reduced-model plots are retained separately under heldout/.
Intercepts cancel for perturbations. Solid response curves: full Jacobian; dashed: two-mode projection.
