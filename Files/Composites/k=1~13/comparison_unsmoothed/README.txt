UNSMOOTHED SNAPSHOT: the new composites analyzed below are now retained in ../unsmoothed/. The active parent bundle has since been smoothed over 10 degrees.

Comparison of historical and regenerated radiative-heating composites

The difference is numerical, not a PNG/PDF conversion or directory-move effect.

Confirmed changes:
- Before automatic generation was added, select_valid_column.py read the historical LW, SW, w and Q text arrays.
- With generate_composites=True, the script now replaces those inputs with composites from the 329 events in Files/KW_events/k=1~13.csv, over 2006-2017.
- The current calculation removes the time-zonal mean at each level/latitude, maps OLR event longitude values onto the atmospheric grid, centers each event, and pools finite event/latitude samples. There is no smoothing or complete-column mask in this average.
- Within -50 to +50 degrees, LW standard deviation changed from 0.249012 to 0.396469 K/day (1.592 times), and SW from 0.200023 to 0.376376 K/day (1.882 times). Old/new correlations are 0.713829 and 0.642368, respectively.
- Moisture and velocity composite profiles also changed. Their old/new correlations are 0.929258 and 0.918394.

Confirmed unchanged:
- All four event-selected Jacobians match the Git reference matrices exactly.
- All four primary final all-date Jacobians match the earlier audited run exactly.
- event_anomalies(), plot_prediction_verification(), the metric function and symmetric_limit() are identical to the Git reference source as Python ASTs.
- The 329-event CSV is identical to the Git reference catalogue.
- Plot units, longitude window and contour/shading conventions are unchanged. Color limits remain automatic: w-based prediction limits changed from +/-0.30 to +/-0.35 K/day; Q-based limits changed from +/-0.20 to +/-0.30 K/day because predictor composites changed. The observations are contours; prediction is shading.

Raw-data checks:
- The archived CloudSat time-zonal background mean matches a direct full-data float64 mean exactly at the checked pressure level. Its difference from the float32 mean used by the current script is below 4.5e-7 K/day there.
- Reconstructing current event composites from raw CloudSat and this background yields RMSE below 2.7e-7 K/day against the current files.
- The archived notebook's significant-location list contains 6,850 points over 408 unique days. Reconstructing pooled composites from that list produces correlations of 0.8579 (LW) and 0.8602 (SW) with the historical files, but does not reproduce them exactly. Its use as the exact historical composite catalogue is therefore not established.
- Equal weighting of each event after averaging finite latitudes differs from the current pooled mean by RMS 0.0809 K/day (LW) and 0.0687 K/day (SW). It also does not reproduce the historical files.
- A 33-grid-point longitude filter, used in a different historical composite script, does not exactly recover the historical arrays either. No smoothing was applied to the active composites.

Artifacts:
- ../historical/: verbatim original LW/SW/w/Q/pressure files recovered from Git. This was checked byte-for-byte.
- ../: active new 329-event composites, retained as they were at the start of the comparison.
- composite_changes.csv: quantitative array comparison.
- same_jacobian_verification.csv: prediction scores with identical fitted matrices and each composite bundle.
- prediction_color_limits.csv: automatic prediction color limits.
- sampling_reconstructions.npz and sampling_reconstruction_metrics.csv: raw-data sampling checks.
- Figure/Composites/k=1~13/historical_vs_event_selected/: observed-composite maps and longitude-mean profiles. Historical and new maps use the same color scale; the difference maps have their own scale.

To reproduce prior verification figures, use generate_composites=False in select_valid_column.py and point composite_dir at Files/Composites/k=1~13/historical. Point the all-date and sensitivity scripts at the same folder when comparing approaches. To evaluate the new 329-event definition, use the parent composite folder consistently instead. The old full composite recipe remains unknown, so its regenerated equivalent should not be assumed to match.
