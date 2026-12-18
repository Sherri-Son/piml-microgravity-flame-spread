[README.md](https://github.com/user-attachments/files/36524550/README.md)
# Physics-Informed Machine Learning for Microgravity Flame Spread under Confinement

This repository contains the code, results and report for my Fall 2026 guided study at the IgNYte Lab, NYU Tandon School of Engineering, supervised by Prof. Augustin Guibaud. The project asks whether confinement information and combustion physics improve machine-learning prediction of flame-spread rate (FSR) in microgravity, when the model is tested on experiments from papers it has never seen.

The short answer is that they do not, and the reason is the paper offset. About three quarters of the error on an unseen paper is a single shift shared by all of that paper's measurements. Adding confinement (M1), a corrected physics estimate (M2a), a physics-slope loss (M2b) or a random intercept per paper (M3a) did not beat the random forest baseline (M0). Exponent correction and symbolic regression improved the physics equations themselves, but those gains did not carry over to the models. The only intervention with a large and consistent gain was few-shot calibration (M3b): revealing one to three measured values from the new paper removes most of the offset.

## Data

The analysis uses the flat-sample subset of the Rivera microgravity flame-spread database: 788 measurements from 37 papers, with gravity between 0 and 0.01 g, pressure up to 1 MPa and FSR up to 100 mm/s. The database belongs to the IgNYte Lab and is not included here. To run the code, place `Microgravity_Database_added_columns_preprocessed.csv` in `data/`. The file is produced by `preprocessing/Phase1b_add_columns_check_preprocess.py` from the raw database, and `data/README.md` describes what it should contain.

## Repository layout

```
data/                     place the preprocessed database CSV here (not tracked)
preprocessing/            added columns, text-to-number conversion, fill rules, paper corrections
notebooks/
  01_EDA.ipynb                              exploratory analysis of the database
  02_M0_Analysis.ipynb                      random forest baseline and paper-grouped splits
  03_M0_errors_by_variable.ipynb            where M0 goes wrong, variable by variable
  04_M1_M2_models_clean.ipynb               confinement and physics models
  05_M1_M2_M3_Analysis4.ipynb               all models on one protocol, offset decomposition, few-shot calibration
  06_Physics_Exponent_Correction.ipynb      leave-one-paper-out exponent correction of the physics equations
  07_Regime_physics_SR_correction.ipynb     symbolic-regression correction by flow regime
  08_Symbolic_regression_PySR.ipynb         symbolic regression with PySR
  09_Rig_experiment_paper_offset.ipynb      rig categories and paper offsets inside each rig and facility
scripts/
  M0_baseline_simple.py                     minimal M0 baseline
  facility_proxy/                           does recorded confinement explain the facility effect?
results/
  rig_experiment/                           outputs of notebook 09 (CSV tables and figures)
  facility_proxy/                           outputs of scripts/facility_proxy
report/
  Son_PIML_FlameSpread.pdf                  the final technical report
  overleaf/                                 LaTeX source (compile with XeLaTeX)
```

The notebooks were written for Google Colab and read the database from the working directory. In Colab, upload the CSV to the session before running. Locally, copy it next to the notebook. Notebook 09 runs on its own in about four minutes and saves its tables and figures next to itself.

## Main results

All scores are on papers held out of training (5 folds × 2 rounds, paper-grouped, so each paper is tested twice). The main metric is R² on log10 FSR, because measured FSR spans four orders of magnitude. On the mm/s scale, the rows above 30 mm/s are 12% of the data but carry 72% of the squared error. On the log scale every FSR band contributes a comparable share.

| Model | R² (log10) | Within a factor of 2 |
|---|---|---|
| M0 random forest | 0.61 | 0.67 |
| M1 + confinement | 0.60 | 0.65 |
| M2a + physics input | 0.57 | 0.68 |
| M2b neural network with physics loss | −0.14 | 0.60 |
| M3a hierarchical (random intercept per paper) | −0.07 | 0.53 |
| M0 + few-shot calibration, 1 / 3 / 5 revealed rows | | 0.70 / 0.76 / 0.77 |

The rig experiment, suggested by Prof. Guibaud, grouped papers by test rig and facility and repeated the offset analysis. Facility type explains part of the offset (η² = 0.37, permutation p = 0.002). The model trained without facility predicts spacecraft experiments about 1.7 times too fast on average. With facility as an input, that factor drops to 1.05 and the share of spacecraft predictions within a factor of two rises from 50% to 81%, while drop-tower papers are unchanged. Overall, the offset share falls only from 67% to 62%, so facility explains part of the offset but not most of it. The individual rig adds nothing beyond facility type.

## Is the facility a cause or a proxy?

That facility is associated with the offset does not mean the facility causes it. The facility name cannot change how a flame spreads; the physical conditions that come with a facility can. These include how long low gravity lasts, residual gravity, chamber size and the fuel's distance from the walls, how uniform the airflow is, and how the spread rate was measured. In this analysis, facility is best read as a proxy for differences that the database does not record directly.

`scripts/facility_proxy` tests the one candidate the database records well, which is confinement (wall-to-wall distance, fuel-to-wall distance, gap velocity and chamber geometry). Oxygen, flow, pressure, fuel properties and ignition method are already M0 inputs. Even with those inputs, spacecraft papers sit 0.33 log10 above drop-tower papers, about a factor of 2.1 (permutation p = 0.006).

| Model | R² (log10) | Within 2× | Offset share | Spacecraft − drop tower offset | p |
|---|---|---|---|---|---|
| M0 | 0.637 | 0.677 | 0.67 | ×2.12 | 0.006 |
| M0 + confinement | 0.608 | 0.663 | 0.69 | ×2.39 | 0.003 |
| M0 + facility | 0.682 | 0.723 | 0.62 | ×1.11 | 0.64 |
| M0 + confinement + facility | 0.679 | 0.701 | 0.66 | ×1.17 | 0.48 |

Recorded confinement does not explain the facility effect. With confinement as an input, the spacecraft–drop-tower gap stays the same or grows slightly, and the model is slightly worse on unseen papers. Only the facility label closes the gap. The other candidates cannot be tested with the database as it is. Residual gravity is recorded only as a nominal value (0 for drop towers and spacecraft, 0.01 for aircraft). Test duration, measurement method and airflow uniformity are not recorded at all. An exploratory check on the twelve drop-tower papers whose drop time is documented (4.5 to 10 s) found no relation between drop time and paper offset (Spearman ρ = −0.24, p = 0.46), but twelve papers and four distinct drop times give very little power.

The current finding is therefore that facility is associated with a systematic prediction bias that recorded confinement does not explain. The next question is which physical differences between facilities produce it. Answering it means adding test duration, measured residual gravity, the spread-rate measurement method and flow uniformity to the database from the original papers. Each can then be tested the same way, by checking whether it closes the spacecraft–drop-tower gap without the facility label. If one of them does, the model would rest on a physical explanation rather than on a facility name, and it would have a better chance of generalising to a new experimental environment.

## Reproducing the facility-proxy experiment

```
pip install -r requirements.txt
cd scripts/facility_proxy
python run_models.py      # about 20 s per split, 10 splits
python analyse.py         # writes phys_scores.csv, phys_gap_tests.csv, phys_droptime_offsets.csv
```

The splits, paper weights (1/n per paper, rescaled to mean 1), random forest grid and inner grouped tuning are the same as in notebooks 05 and 09, so the M0 numbers match exactly.

## Report

`report/Son_PIML_FlameSpread.pdf` is the technical report in the guided-study format. To edit it, upload `report/overleaf` to Overleaf as a project and set the compiler to XeLaTeX. XeLaTeX is required because the report uses the Montserrat font files included in `report/overleaf/fonts`.

## Author

Sherri (Chaeri) Son, M.S. in Urban Data Science, Center for Urban Science and Progress, NYU Tandon School of Engineering.
