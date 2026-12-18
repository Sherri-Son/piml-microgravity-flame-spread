"""Facility-proxy experiment, part 1: train the four models on the 10 paper-grouped splits.

Question: is the facility effect on paper offsets explained by recorded confinement
(wall-to-wall distance D, fuel-to-wall distance H, gap velocity U_c, chamber geometry)?
Writes phys_pred_rep{r}.csv (one file per split). About 20 s per split on 2 CPU cores.
Usage: python run_models.py            # all 10 splits
       python run_models.py 0 1 2      # only some splits
"""
import sys, time
import numpy as np, pandas as pd
from common import data, y, splits, fit_rf, NUMERIC, BASE_CAT

CONF_NUM = ["D_wall_to_wall_m", "H_fuel_to_wall_m", "U_c_gap_flow_m_s"]
MODELS = {"M0": (NUMERIC, BASE_CAT),
          "M0 + facility": (NUMERIC, BASE_CAT + ["facility"]),
          "M0 + confinement": (NUMERIC + CONF_NUM, BASE_CAT + ["chamber_geometry"]),
          "M0 + confinement + facility": (NUMERIC + CONF_NUM, BASE_CAT + ["chamber_geometry", "facility"])}
X = data[NUMERIC + CONF_NUM + BASE_CAT + ["facility", "chamber_geometry"]].copy()

REPS = [int(a) for a in sys.argv[1:]] or list(range(10))
t0 = time.time()
for rep, tr, te in splits:
    if rep not in REPS:
        continue
    out = []
    for name, (num, cat) in MODELS.items():
        m, _ = fit_rf(X, tr, num, cat)
        p = np.clip(m.predict(X.iloc[te]), y[tr].min(), y[tr].max())
        out.append(pd.DataFrame({"repeat": rep, "model": name, "row": te, "pred": p}))
    pd.concat(out).to_csv(f"phys_pred_rep{rep}.csv", index=False)
    print(f"split {rep} done ({time.time() - t0:.0f} s)", flush=True)
