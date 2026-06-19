"""
suspension_predictor.py
-----------------------
Train (or load cached) the rock-mode LightGBM classifier and expose:
  - predict(params) -> {"class": str, "confidence": float, "probabilities": dict}
  - CLI: run this file directly to get an interactive prediction prompt

Model is cached at CACHE_PATH after first training run (~1 min).
Subsequent runs load from cache instantly.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_PATH  = r"C:\Users\JackHu\Downloads\labels_engineered.csv"
CACHE_PATH = r"C:\Users\JackHu\Downloads\rock_model.joblib"

LABEL_NAMES = {
    0: "fully_suspended",
    1: "partially_suspended",
    2: "concentrated",
    3: "little_settling",
    4: "a_lot_of_settling",
}

ROCK_FEATURES = [
    "volume_mL", "speed", "angle1_deg", "angle2_deg",
    "mm_offset", "mm_stroke",
    "bead_type_Microcarriers", "bead_type_Polystyrene",
    "speed_per_volume", "speed_x_angle", "speed_x_angle_per_volume",
]


def _build_features(volume_mL, speed, angle1_deg, mm_offset, mm_stroke, bead_type):
    """Convert raw physical params into the full ROCK_FEATURES vector."""
    is_mc = 1 if bead_type.lower().startswith("m") else 0
    is_ps = 1 if bead_type.lower().startswith("p") else 0
    spv   = speed / volume_mL
    sxa   = speed * angle1_deg
    sxapv = sxa / volume_mL
    row = {
        "volume_mL":                volume_mL,
        "speed":                    speed,
        "angle1_deg":               angle1_deg,
        "angle2_deg":               -angle1_deg,
        "mm_offset":                mm_offset,
        "mm_stroke":                mm_stroke,
        "bead_type_Microcarriers":  is_mc,
        "bead_type_Polystyrene":    is_ps,
        "speed_per_volume":         spv,
        "speed_x_angle":            sxa,
        "speed_x_angle_per_volume": sxapv,
    }
    return pd.DataFrame([row])[ROCK_FEATURES]


def _train_and_save():
    print("No cached model found. Training now (this takes ~1 min)...")
    SUSPENSION_ORD = {v: k for k, v in LABEL_NAMES.items()}

    df = pd.read_csv(DATA_PATH)
    df = df[df["is_test_label"] == 0].copy()

    def majority_vote(series):
        counts = series.value_counts()
        max_count = counts.iloc[0]
        tied = counts[counts == max_count].index.tolist()
        return tied[0] if len(tied) == 1 else max(tied, key=lambda s: SUSPENSION_ORD.get(s, 0))

    consensus = df.groupby("filepath")["suspension_state"].agg(majority_vote).rename("suspension_state_consensus")
    df = df.merge(consensus, on="filepath").drop_duplicates(subset="filepath").copy()
    df["suspension_state"] = df["suspension_state_consensus"]
    df["suspension_state_ord"] = df["suspension_state"].map(SUSPENSION_ORD)
    df["speed_per_volume"]         = df["speed"] / df["volume_mL"]
    df["speed_x_angle"]            = df["speed"] * df["angle1_deg"]
    df["speed_x_angle_per_volume"] = df["speed_x_angle"] / df["volume_mL"]

    rock_df = df[df["mode"] == "rock"].copy()
    le = LabelEncoder()
    X = rock_df[ROCK_FEATURES].reset_index(drop=True)
    y = le.fit_transform(rock_df["suspension_state_ord"].reset_index(drop=True))

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            num_leaves=trial.suggest_int("num_leaves", 20, 80),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 40),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
        )
        scores = []
        for ti, vi in cv.split(X_train, y_train):
            m = LGBMClassifier(**params)
            m.fit(X_train.iloc[ti], y_train[ti])
            scores.append(m.score(X_train.iloc[vi], y_train[vi]))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=50, show_progress_bar=True)

    best_p = {**study.best_params, "class_weight": "balanced", "random_state": 42, "n_jobs": -1, "verbose": -1}
    model = LGBMClassifier(**best_p)
    model.fit(X, y)  # final fit on all data

    class_names = [LABEL_NAMES[c] for c in le.classes_]
    joblib.dump({"model": model, "le": le, "class_names": class_names}, CACHE_PATH)
    print(f"Model saved to {CACHE_PATH}")
    return model, le, class_names


def _load_model():
    if os.path.exists(CACHE_PATH):
        bundle = joblib.load(CACHE_PATH)
        return bundle["model"], bundle["le"], bundle["class_names"]
    return _train_and_save()


_model, _le, _class_names = None, None, None

def _ensure_loaded():
    global _model, _le, _class_names
    if _model is None:
        _model, _le, _class_names = _load_model()


def predict(volume_mL, speed, angle1_deg, mm_offset, mm_stroke, bead_type="Microcarriers"):
    """
    Predict rock-mode suspension state from physical parameters.

    Parameters
    ----------
    volume_mL   : float  — bioreactor fill volume in mL
    speed       : float  — rocking speed in RPM
    angle1_deg  : float  — rocking angle in degrees
    mm_offset   : float  — mm offset
    mm_stroke   : float  — mm stroke
    bead_type   : str    — "Microcarriers" or "Polystyrene"

    Returns
    -------
    dict with keys:
        "class"         : predicted suspension state (str)
        "confidence"    : probability of top prediction (float 0-1)
        "probabilities" : {class_name: probability} for all classes
    """
    _ensure_loaded()
    X = _build_features(volume_mL, speed, angle1_deg, mm_offset, mm_stroke, bead_type)
    proba = _model.predict_proba(X)[0]
    top_idx = int(np.argmax(proba))
    prob_dict = {name: round(float(p), 4) for name, p in zip(_class_names, proba)}
    return {
        "class":         _class_names[top_idx],
        "confidence":    round(float(proba[top_idx]), 4),
        "probabilities": prob_dict,
    }


def _cli():
    print("\n=== Suspension State Predictor (rock mode) ===")
    print("Enter physical parameters to get a predicted suspension state.\n")
    _ensure_loaded()

    def ask(prompt, cast=float):
        while True:
            try:
                return cast(input(f"  {prompt}: ").strip())
            except ValueError:
                print("    Invalid input, try again.")

    volume_mL  = ask("Volume (mL)")
    speed      = ask("Speed (RPM)")
    angle1_deg = ask("Angle (degrees)")
    mm_offset  = ask("mm offset")
    mm_stroke  = ask("mm stroke")

    print("  Bead type: [1] Microcarriers  [2] Polystyrene")
    bead_choice = input("  Choice (1/2, default 1): ").strip()
    bead_type = "Polystyrene" if bead_choice == "2" else "Microcarriers"

    result = predict(volume_mL, speed, angle1_deg, mm_offset, mm_stroke, bead_type)

    print(f"\n  Prediction:  {result['class']}")
    print(f"  Confidence:  {result['confidence']*100:.1f}%")
    print(f"\n  All probabilities:")
    for cls, p in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        bar = "#" * int(p * 30)
        print(f"    {cls:<22} {p*100:5.1f}%  {bar}")
    print()


if __name__ == "__main__":
    _cli()
