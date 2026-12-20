#!/usr/bin/env python3
"""Smoke-check the saved fold-0 Random Forest artifact.

Loads results/rf_fold0.joblib, runs one synthetic row through it, verifies
the prediction / probability output shapes are sane, and prints the predicted
probability of the potable class, the screening label at the 0.50 threshold,
and a disclaimer.

This is a v1 benchmark screening check only, not certified drinking-water
testing. The synthetic row is not a real water sample, and this script makes
no claim about production calibration, field performance, or drinking-water
safety.
"""
import argparse
import math
import pathlib
import sys

# Dataset column order used in the notebook (all columns except Potability).
FALLBACK_FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]

# One synthetic smoke-test row (plausible mid-range values, not a real sample).
SAMPLE_ROW = {
    "ph": 7.0,
    "Hardness": 200.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": 300.0,
    "Conductivity": 400.0,
    "Organic_carbon": 15.0,
    "Trihalomethanes": 60.0,
    "Turbidity": 4.0,
}


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(repo_root / "results" / "rf_fold0.joblib"),
        help="Path to the joblib artifact (default: results/rf_fold0.joblib)",
    )
    args = parser.parse_args()

    try:
        import joblib
    except ImportError:
        print("FAIL: joblib is not installed (pip install joblib scikit-learn pandas)")
        return 2

    model_path = pathlib.Path(args.model)
    if not model_path.is_file():
        print(f"FAIL: model file not found: {model_path}")
        return 2

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        print(f"FAIL: failed to load model {model_path} ({type(exc).__name__}: {exc})")
        print("hint: this artifact was saved with scikit-learn 1.6.1; a different scikit-learn version may fail to unpickle it")
        return 2
    if not (hasattr(model, "predict") and hasattr(model, "predict_proba")):
        print(f"FAIL: loaded object has no predict/predict_proba: {type(model)!r}")
        return 1

    _names = getattr(model, "feature_names_in_", None)
    features = [str(n) for n in _names] if _names is not None and len(_names) else FALLBACK_FEATURES
    row = [float(SAMPLE_ROW.get(name, 0.0)) for name in features]

    try:
        import pandas as pd

        X = pd.DataFrame([row], columns=features)
    except ImportError:
        import numpy as np

        X = np.array([row], dtype=float)

    pred = model.predict(X)
    proba = model.predict_proba(X)

    ok = (
        len(pred) == 1
        and proba.shape == (1, len(getattr(model, "classes_", proba[0])) )
        and all(math.isfinite(float(p)) and 0.0 <= float(p) <= 1.0 for p in proba[0])
        and abs(float(proba[0].sum()) - 1.0) < 1e-6
    )
    classes = [int(c) for c in getattr(model, "classes_", [0, 1])]
    p_potable = float(proba[0][classes.index(1)]) if 1 in classes else float("nan")
    screening_label = (
        "potable (screening)" if p_potable >= 0.50 else "unsafe / not potable (screening)"
    )
    print(f"model_type={type(model).__name__}")
    print(f"features={features}")
    print(f"prediction={pred.tolist()}")
    print(f"predict_proba={[[round(float(p), 6) for p in row] for row in proba]}")
    print(f"P(potable)={p_potable:.4f}")
    print(f"screening_label_at_0.50={screening_label}")
    print("note=synthetic smoke-test row only; not a real water sample")
    print(
        "Disclaimer: this is a v1 benchmark screening check, not certified "
        "drinking-water testing. Do not use it to decide whether water is "
        "safe to drink."
    )
    print("PASS" if ok else "FAIL: unexpected prediction/probability output")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
