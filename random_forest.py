import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier
from tabpfn import TabPFNClassifier
from tqdm import tqdm

optuna.logging.set_verbosity(optuna.logging.WARNING)



DATA_PATH = r"C:\Users\JackHu\Downloads\labels_engineered.csv"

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
# mm_stroke is constant (20.0) in compression — dropped
COMP_FEATURES = [
    "volume_mL", "speed", "angle1_deg", "angle2_deg",
    "mm_offset",
    "bead_type_Microcarriers", "bead_type_Polystyrene",
    "speed_per_volume", "speed_x_angle", "speed_x_angle_per_volume",
]

# ── load & majority-vote consensus ────────────────────────────────────────────

df = pd.read_csv(DATA_PATH)
df = df[df["is_test_label"] == 0].copy()
print(f"Rows after dropping test labels: {len(df)}")

SUSPENSION_ORD = {v: k for k, v in LABEL_NAMES.items()}

def majority_vote(series):
    counts = series.value_counts()
    max_count = counts.iloc[0]
    tied = counts[counts == max_count].index.tolist()
    if len(tied) == 1:
        return tied[0]
    return max(tied, key=lambda s: SUSPENSION_ORD.get(s, 0))

consensus = df.groupby("filepath")["suspension_state"].agg(majority_vote).rename("suspension_state_consensus")
df = df.merge(consensus, on="filepath").drop_duplicates(subset="filepath").copy()
df["suspension_state"] = df["suspension_state_consensus"]
df["suspension_state_ord"] = df["suspension_state"].map(SUSPENSION_ORD)
df = df.drop(columns=["suspension_state_consensus"])
df["speed_per_volume"] = df["speed"] / df["volume_mL"]
df["speed_x_angle"] = df["speed"] * df["angle1_deg"]
df["speed_x_angle_per_volume"] = df["speed_x_angle"] / df["volume_mL"]

print(f"Unique images after consensus: {len(df)}")
print(f"Class distribution:\n{df['suspension_state'].value_counts()}\n")


# ── rock mode ─────────────────────────────────────────────────────────────────

def run_rock(subset, n_trials=50):
    print(f"\n{'='*55}")
    print(f"  MODE: ROCK  ({len(subset)} rows)")
    print(f"{'='*55}")

    le = LabelEncoder()
    X = subset[ROCK_FEATURES].reset_index(drop=True)
    y = le.fit_transform(subset["suspension_state_ord"].reset_index(drop=True))
    class_names = [LABEL_NAMES[c] for c in le.classes_]
    subset = subset.reset_index(drop=True)
    print(f"Classes: {class_names}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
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
        for ti, vi in tqdm(cv.split(X_train, y_train), total=5, desc="  folds", leave=False):
            m = LGBMClassifier(**params)
            m.fit(X_train.iloc[ti], y_train[ti])
            scores.append(m.score(X_train.iloc[vi], y_train[vi]))
        return np.mean(scores)

    print(f"\nTuning LightGBM ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"Best CV accuracy: {study.best_value:.4f}")

    p = {**study.best_params, "class_weight": "balanced", "random_state": 42, "n_jobs": -1, "verbose": -1}

    # Repeated eval: fix hyperparams, vary the train/test split to get a reliable range
    N_REPEATS = 10
    repeat_scores = []
    for seed in tqdm(range(N_REPEATS), desc="Repeated eval"):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        m = LGBMClassifier(**p)
        m.fit(Xtr, ytr)
        repeat_scores.append(m.score(Xte, yte))
    scores_arr = np.array(repeat_scores)
    print(f"\nLightGBM  repeated eval ({N_REPEATS} splits): {scores_arr.mean():.4f} ± {scores_arr.std():.4f}  [{scores_arr.min():.4f} – {scores_arr.max():.4f}]")

    tabpfn_scores = []
    for seed in tqdm(range(N_REPEATS), desc="TabPFN eval"):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        m = TabPFNClassifier(device="cpu")
        m.fit(Xtr, ytr)
        tabpfn_scores.append(m.score(Xte, yte))
    tab_arr = np.array(tabpfn_scores)
    print(f"TabPFN    repeated eval ({N_REPEATS} splits): {tab_arr.mean():.4f} ± {tab_arr.std():.4f}  [{tab_arr.min():.4f} – {tab_arr.max():.4f}]")

    # Final model on the original split for the classification report
    model = LGBMClassifier(**p)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"\n=== Rock — LightGBM (test set) ===")
    print(classification_report(y_test, y_pred, target_names=class_names))
    cm = confusion_matrix(y_test, y_pred)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(cm, index=class_names, columns=class_names))

    importances = pd.Series(model.feature_importances_, index=ROCK_FEATURES)
    _, ax = plt.subplots(figsize=(7, 4))
    importances.sort_values().plot.barh(ax=ax)
    ax.set_title("Rock — LightGBM Feature Importances")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    out = r"C:\Users\JackHu\Downloads\rock_feature_importance.png"
    plt.savefig(out, dpi=150)
    plt.show()
    print(f"\nFeature importance saved to {out}")

    active_learning_report(model, le, X, subset, class_names)

    return model, le


# ── active learning ───────────────────────────────────────────────────────────

def active_learning_report(model, le, X, subset, class_names, n_uncertain=15, n_new=20):
    RAW_FEATURES = ["volume_mL", "speed", "angle1_deg", "mm_offset", "mm_stroke",
                    "bead_type_Microcarriers", "bead_type_Polystyrene"]

    def margin_scores(proba):
        s = np.sort(proba, axis=1)[:, ::-1]
        return s[:, 0] - s[:, 1], s[:, 0]

    # ── Part 1: most uncertain existing conditions ─────────────────────────────
    proba = model.predict_proba(X)
    margin, confidence = margin_scores(proba)
    top_idx    = np.argmax(proba, axis=1)
    second_idx = np.argsort(proba, axis=1)[:, -2]

    rep = subset[RAW_FEATURES].copy().reset_index(drop=True)
    rep["predicted"]  = [class_names[i] for i in top_idx]
    rep["confidence"] = np.round(confidence, 3)
    rep["vs"]         = [class_names[i] for i in second_idx]
    rep["margin"]     = np.round(margin, 3)

    pd.set_option("display.width", 200)
    print(f"\n=== Top {n_uncertain} most uncertain EXISTING conditions ===")
    print(rep.sort_values("margin").head(n_uncertain)[
        ["volume_mL","speed","angle1_deg","mm_offset","mm_stroke",
         "predicted","confidence","vs","margin"]].to_string(index=False))

    # ── Part 2: new conditions to run ─────────────────────────────────────────
    volumes  = sorted(subset["volume_mL"].unique())
    speeds   = np.unique(np.round(np.linspace(subset["speed"].min(), subset["speed"].max(), 12)).astype(int))
    angles   = sorted(subset["angle1_deg"].unique())
    offsets  = sorted(subset["mm_offset"].unique())
    strokes  = sorted(subset["mm_stroke"].unique())

    rows = []
    for v in volumes:
        for s in speeds:
            for a in angles:
                for o in offsets:
                    for st in strokes:
                        for mc, ps in [(1, 0), (0, 1)]:
                            rows.append({
                                "volume_mL": v, "speed": s,
                                "angle1_deg": a, "angle2_deg": -a,
                                "mm_offset": o, "mm_stroke": st,
                                "bead_type_Microcarriers": mc, "bead_type_Polystyrene": ps,
                                "speed_per_volume": s / v,
                                "speed_x_angle": s * a,
                                "speed_x_angle_per_volume": (s * a) / v,
                            })

    grid = pd.DataFrame(rows)[ROCK_FEATURES]

    # drop conditions already in training data
    trained_keys = set(zip(
        subset["volume_mL"], subset["speed"].round().astype(int),
        subset["angle1_deg"], subset["mm_offset"], subset["mm_stroke"],
        subset["bead_type_Microcarriers"]
    ))
    mask = [
        (r.volume_mL, int(round(r.speed)), r.angle1_deg, r.mm_offset, r.mm_stroke, r.bead_type_Microcarriers)
        not in trained_keys
        for r in grid.itertuples()
    ]
    grid = grid[mask].reset_index(drop=True)

    g_proba = model.predict_proba(grid)
    g_margin, g_conf = margin_scores(g_proba)
    g_top    = np.argmax(g_proba, axis=1)
    g_second = np.argsort(g_proba, axis=1)[:, -2]

    g_rep = grid[RAW_FEATURES].copy()
    g_rep["predicted"]  = [class_names[i] for i in g_top]
    g_rep["confidence"] = np.round(g_conf, 3)
    g_rep["vs"]         = [class_names[i] for i in g_second]
    g_rep["margin"]     = np.round(g_margin, 3)

    print(f"\n=== Top {n_new} NEW conditions to run next (most uncertain) ===")
    print(g_rep.sort_values("margin").head(n_new)[
        ["volume_mL","speed","angle1_deg","mm_offset","mm_stroke",
         "predicted","confidence","vs","margin"]].to_string(index=False))


# ── compression mode ──────────────────────────────────────────────────────────

def run_compression(subset):
    print(f"\n{'='*55}")
    print(f"  MODE: COMPRESSION  ({len(subset)} rows)")
    print(f"  NOTE: only {len(subset)} unique images — CV mean ± std reported,")
    print(f"        no train/test split (too few rows for reliable holdout)")
    print(f"{'='*55}")

    le = LabelEncoder()
    X = subset[COMP_FEATURES].reset_index(drop=True)
    y = le.fit_transform(subset["suspension_state_ord"].reset_index(drop=True))
    class_names = [LABEL_NAMES[c] for c in le.classes_]
    print(f"Classes: {class_names}")
    print(f"Distribution: { dict(zip(class_names, np.bincount(y).tolist())) }\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model = LGBMClassifier(n_estimators=100, class_weight="balanced",
                           random_state=42, n_jobs=-1, verbose=-1)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"LightGBM CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print("(Numbers are illustrative — 26 rows makes any single estimate noisy)")


# ── main ──────────────────────────────────────────────────────────────────────

rock_df = df[df["mode"] == "rock"].copy()
rock_model, rock_le = run_rock(rock_df, n_trials=50)

# comp_df = df[df["mode"] == "compression"].copy()
# run_compression(comp_df)  # only 26 rows — re-enable when more data available
