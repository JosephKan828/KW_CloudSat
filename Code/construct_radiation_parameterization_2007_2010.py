"""Construct a separate all-date 2007-2010 radiation parameterization.

Run:
    python Code/construct_radiation_parameterization_2007_2010.py

Use 2007-2009 for year-grouped tuning and 2010 for verification, then refit
the final moisture and velocity Jacobians on all complete 2007-2010 columns.
Reuse the existing regression, projection, and PNG verification routines.
The shared event composites remain a diagnostic with a different date range.
"""

import construct_radiation_parameterization as workflow
import numpy as np


# ====================================================
# 1. Settings
# ====================================================

start_date = np.datetime64("2007-01-01", "D")
end_date = np.datetime64("2010-12-31", "D")
test_years = [2010]
cv_folds = 3
approach_name = "all_dates_2007_2010"
sampling_scope = ("Daytime and nighttime CloudSat sampling before the April 2011 anomaly; "
                  "not a fully resolved diurnal mean.")


# ====================================================
# 2. Run the shared calculation with separate outputs
# ====================================================

def main():
    workflow.start_date = start_date
    workflow.end_date = end_date
    workflow.test_years = test_years
    workflow.cv_folds = cv_folds
    workflow.sampling_scope = sampling_scope
    workflow.test_status = "2010 reserved for diagnostic verification; final refit includes all four years."
    workflow.cache_file = workflow.project_dir / "Files" / "Radiation_column_cache" / f"{approach_name}.npz"
    workflow.output_root = workflow.project_dir / "Files" / "Radiation_parameterization" / approach_name
    return workflow.main()


if __name__ == "__main__":
    main()
