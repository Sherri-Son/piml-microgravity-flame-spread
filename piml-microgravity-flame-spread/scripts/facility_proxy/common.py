"""Shared setup for the facility-proxy experiment. Replicates the M1_M2_Analysis4 protocol
(same study rows, FSR <= 100 mm/s, paper weights, 5 folds x 2 rounds paper-grouped splits,
same random-forest grid with weighted inner GroupKFold tuning)."""
import re, time, json
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

N_FOLDS, N_ROUNDS, FSR_MAX_MM_S = 5, 2, 100
from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data" / "Microgravity_Database_added_columns_preprocessed.csv"
db = pd.read_csv(DATA, low_memory=False)
db["csv_line"] = db.index + 3
ARTICLE = "Article (MLA)"
study = (db["Geometry of Sample"].str.lower().eq("flat") & db["Gravity"].between(0, 0.01)
         & db["FSR (m/s)"].gt(0) & ~db["Pressure (Pa)"].gt(1e6))
data = db[study & db["FSR (m/s)"].mul(1000).le(FSR_MAX_MM_S)].reset_index(drop=True)
data["flow_type"] = np.select([data["Flow Velocity (m/s)"] > 0, data["Flow Velocity (m/s)"] < 0],
                              ["concurrent", "opposed"], default="no flow")

def short_name(a):
    first = re.split(r",| et al| and ", a)[0].strip()[:20]
    y = re.search(r"(?:19|20)\d\d", a)
    return f"{first} {y.group(0) if y else ''}".strip()
names = pd.Series({a: short_name(a) for a in data[ARTICLE].unique()})
for label, same in names.groupby(names):
    if len(same) > 1:
        for k, a in enumerate(sorted(same.index)):
            names[a] = f"{label} ({'abcd'[k]})"
data["paper_short"] = data[ARTICLE].map(names)

# ---------------- rig categories ----------------
def harmonise(r):
    if pd.isna(r): return "not reported"
    s = str(r)
    if "Glenn" in s or "NASA Zero Gravity" in s: return "NASA GRC drop facility"
    if s.lower().startswith("saffire"): return "Saffire (Cygnus)"
    if s.startswith("BASS"): return "BASS / BASS-II (ISS)"
    return {"MGLAB": "MGLAB drop shaft", "JAMIC": "JAMIC drop shaft", "Bremen Drop Tower": "Bremen drop tower",
            "NCCRD IIT Madras combustion duct": "IIT Madras duct", "SJ-10 satellite": "SJ-10 satellite",
            "RITSI": "RITSI (Space Shuttle)", "SoFIE/RTDFS (Combustion Integrated Rack)": "SoFIE / CIR (ISS)",
            "FLARE": "FLARE (aircraft)", "DARTFire": "DARTFire (rocket)"}.get(s, s)
data["rig"] = data["Rig Name"].map(harmonise)
# rows with no reported rig: each paper is its own unknown rig (they cannot share an offset)
unk = data["rig"].eq("not reported")
data.loc[unk, "rig"] = "not reported: " + data.loc[unk, "paper_short"]
data["facility"] = data["Facility"].str.strip()
data["chamber_geometry"] = data["Internal Geometry"].fillna("not reported")

NUMERIC = ["half_thickness", "characteristic_length_m", "fuel_density_kg_m3", "fuel_k_W_mK",
           "fuel_cp_J_kgK", "fuel_pyrolysis_T_K", "fuel_alpha_m2_s", "fuel_volumetric_heat_capacity_J_m3K",
           "core_density_kg_m3", "core_k_W_mK", "core_cp_J_kgK", "core_volumetric_heat_capacity_J_m3K",
           "Oxygen Concentration", "gas_M", "gas_cp_mass", "gas_k", "gas_density_kg_m3",
           "gas_alpha_m2_s", "gas_nu_m2_s", "Reynolds", "Peclet", "Prandtl", "thermal_diffusion_time",
           "Pressure (Pa)", "Flow Velocity (m/s)", "Ignition Power (W)", "Ignition Time (s)"]
NUMERIC = [c for c in NUMERIC if data[c].notna().sum() > 0 and data[c].nunique() > 1]
BASE_CAT = ["diluent", "Ignition Method"]
y = np.log10(data["FSR (m/s)"].to_numpy())
groups = data[ARTICLE].to_numpy()
n_paper = data.groupby(ARTICLE)[ARTICLE].transform("size").to_numpy()
w_all = (1 / n_paper) / np.mean(1 / n_paper)

# ---------------- splits (identical algorithm to Analysis4) ----------------
def paper_folds(seed):
    r = np.random.default_rng(seed)
    sizes = data.groupby(ARTICLE).size()
    order = sizes.sample(frac=1, random_state=seed).sort_values(ascending=False, kind="stable").index
    load, fold_of = np.zeros(N_FOLDS), {}
    for p in order:
        k = r.choice(np.flatnonzero(load == load.min()))
        fold_of[p] = k; load[k] += sizes[p]
    return data[ARTICLE].map(fold_of).to_numpy()
splits = []
for rnd in range(N_ROUNDS):
    fold = paper_folds(42 + rnd)
    for f in range(N_FOLDS):
        splits.append((rnd * N_FOLDS + f, np.flatnonzero(fold != f), np.flatnonzero(fold == f)))

def rf(numeric, cat, **p):
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), numeric),
                             ("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                               ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("prep", pre), ("model", RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1, **p))])
GRID = [{"min_samples_leaf": l, "max_features": f} for l in [1, 3] for f in [1.0, 0.5]]

def fit_rf(X, tr, numeric, cat):
    best, bs = None, np.inf
    inner = [(tr[a], tr[b]) for a, b in GroupKFold(3).split(tr, groups=groups[tr])]
    for p in GRID:
        s = 0
        for a, b in inner:
            m = rf(numeric, cat, **p).fit(X.iloc[a], y[a], model__sample_weight=w_all[a])
            s += np.average((m.predict(X.iloc[b]) - y[b]) ** 2, weights=w_all[b])
        if s < bs: best, bs = p, s
    return rf(numeric, cat, **best).fit(X.iloc[tr], y[tr], model__sample_weight=w_all[tr]), inner

