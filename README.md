# Fluid Dynamics Modeling

Machine learning pipeline to predict microcarrier/bead suspension state in a rocking bioreactor from physical operating parameters.

## What it does

Given a labeled dataset of bioreactor run conditions (volume, speed, rocking angle, offset, stroke, bead type), the script:

1. Aggregates per-condition labels via majority vote across annotators
2. Engineers interaction features (`speed_per_volume`, `speed_x_angle`, etc.)
3. Tunes a **LightGBM** classifier with **Optuna** (50 trials, 5-fold stratified CV)
4. Evaluates over 10 repeated random train/test splits to report a stable accuracy range
5. Benchmarks against **TabPFN** on the same splits
6. Prints a classification report + confusion matrix and saves a feature importance chart
7. Runs an **active learning report** — flags the most uncertain existing conditions and recommends new operating points to label next

Compression mode (CPM) is implemented but commented out pending more data (currently 26 images).

## Suspension states

| Label | Meaning |
|-------|---------|
| `fully_suspended` | All beads in suspension |
| `partially_suspended` | Most beads suspended |
| `little_settling` | Minor settling visible |
| `a_lot_of_settling` | Significant settling |
| `concentrated` | Beads concentrated/clumped |

## Input data

Place `labels_engineered.csv` in the same directory as the script. Required columns:

```
filepath, suspension_state, is_test_label, mode,
volume_mL, speed, angle1_deg, angle2_deg, mm_offset, mm_stroke,
bead_type_Microcarriers, bead_type_Polystyrene
```

## Usage

```bash
python random_forest.py
```

Outputs `rock_feature_importance.png` in the working directory.

## Dependencies

```
pandas numpy matplotlib scikit-learn lightgbm tabpfn optuna tqdm
```

Install via:

```bash
pip install pandas numpy matplotlib scikit-learn lightgbm tabpfn optuna tqdm
```
