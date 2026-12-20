# HydroSentinel AI

Sensor-ablation and safety-gated water-quality triage under resource constraints.

Lightweight tree-based classifiers (Random Forest, HistGradientBoosting) evaluated
with 5-fold stratified cross-validation on `water_potability.csv` (n = 3,276).

## Key results

- Best baseline: Random Forest, all 9 sensors, threshold 0.50 — **0.686 ROC-AUC**,
  **0.884 unsafe recall** (TN = 1,767, FP = 231, FN = 828, TP = 450).
- Top features (fold-0 RF): `ph` (0.1329), `Sulfate` (0.1326), `Hardness` (0.1198).
- Low-cost 3-sensor kit drops ROC-AUC to 0.525 (RF) / 0.517 (HGB).
- Lowering threshold to 0.35 raises potable recall but cuts unsafe recall to 0.493.

## Layout

```
README.md
notebooks/hydrosentinel_colab.ipynb
paper/main.tex
results/ablation_table.csv
results/model_summary.json
results/rf_fold0.joblib
results/figures/confusion_matrix_050.png
results/figures/rf_feature_importance.png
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

## Author

Mohit Bashyal — December 2026
