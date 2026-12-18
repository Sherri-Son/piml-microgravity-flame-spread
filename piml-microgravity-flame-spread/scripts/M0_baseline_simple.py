# -*- coding: utf-8 -*-
"""
M0 - simple baseline: predict flame-spread rate WITHOUT confinement information
PIML for FSR under confinement - Sherri Son - Nov 2026

  Inputs (5, no confinement): airflow velocity (its sign = concurrent/opposed), oxygen concentration,
          pressure, fuel thickness, fuel density.
  Target: flame-spread rate (FSR).
  Models: linear regression (the beta equation in my slides) and random forest.
  Test:   5-fold cross-validation, done two ways:
            row-level     - random rows held out
            paper-grouped - whole papers held out (= predicting a new experiment)
  M1 will be exactly this + the confinement distance D, on the SAME folds (saved in M0_folds.csv).

INPUT   Microgravity_Database_added_columns_preprocessed.csv (from the Phase 1b script), same folder.
RUN     Shift+Enter cell by cell, or F5. Takes a few seconds.
"""

# %% Step 1 - Load the data and keep the study rows
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    FOLDER = Path(__file__).resolve().parent
except NameError:
    FOLDER = Path.cwd()
db = pd.read_csv(FOLDER / "Microgravity_Database_added_columns_preprocessed.csv", low_memory=False)
db["csv_line"] = db.index + 3

# study rows: flat sample, microgravity (0-0.01 g), measured FSR > 0
# minus 3 supercritical-oxygen rows (63 atm, Andracchio & Cochran 1974) - far outside everything else
keep = (db["Geometry of Sample"].str.lower().eq("flat") & db["Gravity"].between(0, 0.01)
        & db["FSR (m/s)"].gt(0) & db["Pressure (Pa)"].lt(1e6))
data = db[keep].reset_index(drop=True)
print("rows:", len(data), "| papers:", data["Article (MLA)"].nunique())

# ---- EXPECTED OUTPUT ----
# rows: 800 | papers: 37


# %% Step 2 - Inputs and target
INPUTS = ["Flow Velocity (m/s)", "Oxygen Concentration", "Pressure (Pa)",
          "half_thickness", "fuel_density_kg_m3"]
X = data[INPUTS]
print(X.describe().T[["count", "min", "max"]])

# FSR goes from 0.01 to 211 mm/s, so the models learn log10(FSR); scores are computed in mm/s.
y_log = np.log10(data["FSR (m/s)"].to_numpy())
y_mm = data["FSR (m/s)"].to_numpy() * 1000
papers = data["Article (MLA)"]

# ---- EXPECTED OUTPUT ----
# count = 800 for all 5 inputs (no missing values).
# Flow Velocity -0.4 to 0.5 m/s, Oxygen 0.05 to 1.0, Pressure 3,000 to 304,000 Pa,
# half_thickness 0.005 to 5 mm, fuel density 30 to 1,190 kg/m3.


# %% Step 3 - Make the 5 folds (and save them for M1)
data["fold_row_level"] = -1
for k, (_, test) in enumerate(KFold(5, shuffle=True, random_state=42).split(X)):
    data.loc[test, "fold_row_level"] = k
data["fold_paper_grouped"] = -1
for k, (_, test) in enumerate(GroupKFold(5).split(X, groups=papers)):
    data.loc[test, "fold_paper_grouped"] = k

data[["csv_line", "Article (MLA)", "fold_row_level", "fold_paper_grouped"]].to_csv(FOLDER / "M0_folds.csv", index=False)
print(data.groupby("fold_paper_grouped").agg(rows=("csv_line", "size"), papers=("Article (MLA)", "nunique")))

# ---- EXPECTED OUTPUT ----
# 5 paper-grouped folds of 160 rows each; every paper sits in exactly one fold.


# %% Step 4 - Train and test
MODELS = {"Linear regression": LinearRegression(),
          "Random forest": RandomForestRegressor(n_estimators=300, random_state=0)}

results, preds = [], {}
for test_type in ["fold_row_level", "fold_paper_grouped"]:
    for name, model in MODELS.items():
        pred_log = np.zeros(len(data))
        for k in range(5):
            train, test = data[test_type] != k, data[test_type] == k
            model.fit(X[train], y_log[train])
            # keep predictions inside the training range (a linear model can otherwise shoot off)
            pred_log[test] = np.clip(model.predict(X[test]), y_log[train].min(), y_log[train].max())
        pred_mm = 10 ** pred_log * 1000
        preds[(test_type, name)] = pred_mm
        results.append({"test": test_type.replace("fold_", ""), "model": name,
                        "RMSE (mm/s)": mean_squared_error(y_mm, pred_mm) ** 0.5,
                        "MAE (mm/s)": mean_absolute_error(y_mm, pred_mm),
                        "R2": r2_score(y_mm, pred_mm)})

results = pd.DataFrame(results).round(2)
print(results.to_string(index=False))
results.to_csv(FOLDER / "M0_results.csv", index=False)

# ---- EXPECTED OUTPUT ----
# (see bottom of the file)


# %% Step 5 - Predicted vs measured (random forest)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, test_type in zip(axes, ["fold_row_level", "fold_paper_grouped"]):
    p = preds[(test_type, "Random forest")]
    r = results[(results["test"] == test_type.replace("fold_", "")) & (results["model"] == "Random forest")].iloc[0]
    ax.loglog(y_mm, p, "o", ms=3, alpha=0.4)
    ax.plot([0.005, 300], [0.005, 300], "k--", lw=1)
    ax.set_title(f"M0 random forest, {r['test']}\nRMSE {r['RMSE (mm/s)']} mm/s, R2 {r['R2']}")
    ax.set_xlabel("measured FSR (mm/s)"); ax.set_ylabel("predicted FSR (mm/s)")
    ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(FOLDER / "M0_parity_plot.png", dpi=200)
plt.show()


# %% Step 6 - The linear model's coefficients (the beta equation)
# Fitted on all 800 rows. Inputs are standardised first, so the betas can be compared: a bigger
# |beta| = a bigger effect on log10(FSR) per one standard deviation of that input.
Xs = (X - X.mean()) / X.std()
lin = LinearRegression().fit(Xs, y_log)
print("log10(FSR) =", round(lin.intercept_, 3))
for name, b in zip(INPUTS, lin.coef_):
    print(f"   {b:+.3f} x {name}")

# ---- EXPECTED OUTPUT ----
# (see bottom of the file)
