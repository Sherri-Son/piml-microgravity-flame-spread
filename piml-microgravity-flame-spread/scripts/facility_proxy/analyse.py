"""Facility-proxy experiment, part 2: scores, spacecraft vs drop-tower gap, drop-time check.

Reads phys_pred_rep*.csv from run_models.py and writes:
  phys_scores.csv            R2 on log10 FSR, share within 2x, offset share (mean, std over 10 splits)
  phys_gap_tests.csv         mean paper offset of spacecraft minus drop-tower papers, permutation p-value
  phys_droptime_offsets.csv  M0 offset of drop-tower papers whose drop time is documented
"""
import glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from common import data, y, groups

P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("phys_pred_rep*.csv"))], ignore_index=True)
P["paper"] = groups[P.row]; P["facility"] = data.facility.to_numpy()[P.row]
P["y"] = y[P.row]; P["e"] = P.pred - P.y
L2 = np.log10(2)

def scores(g):
    off = g.groupby("paper").e.mean()
    within = g.groupby("paper").e.apply(lambda s: np.mean((s - s.mean()) ** 2))
    return pd.Series({"R2_log": r2_score(g.y, g.pred), "within2x": np.mean(np.abs(g.e) <= L2),
                      "offset_share": np.mean(off ** 2) / (np.mean(off ** 2) + within.mean())})

R = P.groupby(["model", "repeat"]).apply(scores).reset_index()
S = R.groupby("model")[["R2_log", "within2x", "offset_share"]].agg(["mean", "std"])
print(S.round(3).to_string()); S.to_csv("phys_scores.csv")

# spacecraft minus drop-tower mean paper offset, with a label permutation test
rng = np.random.default_rng(1); rows = []
for m, g in P.groupby("model"):
    o = (g[g.facility.isin(["Spacecraft", "Drop Tower"])]
         .groupby(["paper", "facility"]).e.mean().rename("off").reset_index())
    gap = lambda f: o.off[f == "Spacecraft"].mean() - o.off[f == "Drop Tower"].mean()
    obs = gap(o.facility.values)
    null = np.array([gap(rng.permutation(o.facility.values)) for _ in range(5000)])
    rows.append({"model": m, "gap_log10": obs, "factor": 10 ** obs,
                 "p_two_sided": np.mean(np.abs(null) >= abs(obs))})
G = pd.DataFrame(rows).set_index("model"); print(G.round(3).to_string()); G.to_csv("phys_gap_tests.csv")

# exploratory: drop time of drop-tower rigs with one documented drop time
# (the generic "NASA Glenn Research Center" label can mean the 2.2 s tower or the 5.18 s facility, so it is left out)
raw = data["Rig Name"].fillna("")
drop_time = np.select([raw.str.contains("Zero Gravity"), raw.eq("MGLAB"), raw.eq("JAMIC"), raw.eq("Bremen Drop Tower")],
                      [5.18, 4.5, 10.0, 4.74], np.nan)
m0 = P[P.model == "M0"].copy()
m0["drop_time_s"] = drop_time[m0.row]; m0["paper_short"] = data.paper_short.to_numpy()[m0.row]
D = m0.dropna(subset=["drop_time_s"]).groupby(["paper_short", "drop_time_s"]).e.mean().rename("offset").reset_index()
print(D.sort_values("drop_time_s").round(3).to_string()); print(spearmanr(D.drop_time_s, D.offset))
D.to_csv("phys_droptime_offsets.csv", index=False)
