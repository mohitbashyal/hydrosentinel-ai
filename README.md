# HydroSentinel AI

Sensor-ablation and safety-gated water-quality triage under resource constraints.

## Overview

HydroSentinel AI v1 is a small screening benchmark: it tests whether simple,
low-cost computer models (Random Forest and HistGradientBoosting) can flag
possibly unsafe water from nine measured parameters, and how much accuracy is
lost when only three cheaper sensors are used. It is a v1 benchmark on a
public dataset only — not certified drinking-water testing, and not based on
any local field samples.

## v1 summary

Lightweight tree-based classifiers (Random Forest, HistGradientBoosting) evaluated
with 5-fold stratified cross-validation on `water_potability.csv` (n = 3,276):

- Best baseline: Random Forest, all 9 sensors, threshold 0.50 — **0.686 ROC-AUC**,
  **0.884 unsafe recall** (TN = 1,767, FP = 231, FN = 828, TP = 450).
- Top features (fold-0 RF): `ph` (0.1329), `Sulfate` (0.1326), `Hardness` (0.1198).
- Low-cost 3-sensor kit drops ROC-AUC to 0.525 (RF) / 0.517 (HGB).
- Lowering threshold to 0.35 raises potable recall but cuts unsafe recall to 0.493.

## Ablation results

Synced to [`results/ablation_table.csv`](results/ablation_table.csv):

| Model | Features | Threshold | ROC-AUC | F1 (potable) | Unsafe recall | Potable recall |
|---|---|---:|---:|---:|---:|---:|
| RF | all_9_sensors | 0.5 | 0.686 | 0.459 | 0.884 | 0.352 |
| RF | all_9_sensors | 0.35 | 0.686 | 0.58 | 0.493 | 0.732 |
| HGB | all_9_sensors | 0.5 | 0.666 | 0.475 | 0.828 | 0.395 |
| HGB | all_9_sensors | 0.35 | 0.666 | 0.555 | 0.622 | 0.611 |
| RF | low_cost_3_sensors | 0.5 | 0.525 | 0.319 | 0.76 | 0.261 |
| RF | low_cost_3_sensors | 0.35 | 0.525 | 0.48 | 0.449 | 0.587 |
| HGB | low_cost_3_sensors | 0.5 | 0.517 | 0.308 | 0.772 | 0.247 |
| HGB | low_cost_3_sensors | 0.35 | 0.517 | 0.464 | 0.47 | 0.552 |

## Figures

![Confusion matrix at threshold 0.50](results/figures/confusion_matrix_050.png)

![Random Forest feature importances (fold 0)](results/figures/rf_feature_importance.png)

## Quick check

```bash
python scripts/check_rf_fold0.py
```

Loads `results/rf_fold0.joblib` and runs one synthetic smoke-test row through it,
printing P(potable), the screening label at threshold 0.50, and a disclaimer.
This is a v1 benchmark screening check only — not certified drinking-water
testing, production calibration, or a safety certification.

## Layout

```
README.md
notebooks/hydrosentinel_colab.ipynb
paper/main.tex
paper/HydroSentinel_AI.pdf
results/ablation_table.csv
results/model_summary.json
results/rf_fold0.joblib
results/figures/confusion_matrix_050.png
results/figures/rf_feature_importance.png
scripts/check_rf_fold0.py
```

## Reproduce

Open `notebooks/hydrosentinel_colab.ipynb` in Google Colab (or Jupyter), add
`water_potability.csv` (Kaggle Water Potability dataset) to the working
directory, and run all cells. Outputs are written to `results/`.

## Paper

`paper/main.tex` — upload to Overleaf together with the figures in
`results/figures/` (keep the `figures/` folder name, or adjust the
`\includegraphics` paths in `main.tex`).

## Safety note

`fp_false_safe` (unsafe water called safe) is the highest public-health risk.
This is a triage baseline, not a drinking-water safety certification tool.
Missingness in `Sulfate` (781 rows) and `ph` (491 rows) limits single-dataset
generalization.

## Local Context & Future Work (Nepal NDWQS)

No field water samples were collected yet for this v1 project, so no local
Nepal measurements or compliance claims are reported here. Future work will
compare key parameters (such as pH and turbidity) against Nepal's National
Drinking Water Quality Standards (NDWQS) only after verifying the official
thresholds from an authoritative source; no NDWQS threshold values are
claimed in v1.

## Author

Mohit Bashyal — December 2026
