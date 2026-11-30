Historical versus current 10-degree-smoothed composites

The active LW, SW, w and Q composites use a 10-degree longitude moving average (40 cells at 0.25-degree spacing), periodic wraparound, and finite-value normalization. Pressure and latitude axes are not filtered.

The unsmoothed source bundle is in ../unsmoothed/. The historical Git bundle is in ../historical/. Previous unsmoothed comparison results are retained in ../comparison_unsmoothed/.

Within -50 to +50 degrees, the historical/new pattern correlations after smoothing are 0.887120 for LW and 0.892100 for SW. Before smoothing they were 0.713829 and 0.642368. The event catalogue and averaging definition may still differ from the historical construction.

Both event-selected and all-date composite verification figures and scores have been refreshed using the same smoothed inputs and their existing saved Jacobians. Native Jacobian contents were verified unchanged. The filter is applied once when composites are generated; scripts reading the saved bundle do not filter it again.

Figures: Figure/Composites/k=1~13/historical_vs_event_selected/
