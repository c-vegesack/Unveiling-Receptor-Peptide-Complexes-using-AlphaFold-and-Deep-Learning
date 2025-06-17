import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve
from collections import Counter
import joblib
import re
import os
import time
import multiprocessing
from sklearn.utils import resample
# -------------------------
# CONFIGURATION
# -------------------------
INPUT_PATH = "/projects/ilfgrid/data/carlo/SPOC-testing/spoc-prediction/rf_data/input/af3_elegans_all_metrics.csv"
MODEL_OUTPUT_PATH = "/projects/ilfgrid/data/carlo/thesis/rf-score/model_param/elegans_strict_model.joblib"
PLOT_OUTPUT_PATH = "/projects/ilfgrid/data/carlo/thesis/rf-score/plots/rf/elegans/gpcr_fold_distribution_elegans_strict.png"
ROC_PLOT_PATH = "/projects/ilfgrid/data/carlo/thesis/rf-score/plots/rf/elegans/roc_curve_cv_elegans_strict.png"
N_FOLDS = 5
RANDOM_STATE = 42

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv(INPUT_PATH)
df["gpcr"] = df["identifier"].str.extract(r'gpcr_([^_-]+)')

# Grouping
groups = df["gpcr"]

X = df.drop(columns=["identifier", "models_checked", "sequence", "label", "gpcr"])
y = df["label"]
start_time = time.time()
# -------------------------
# CROSS-VALIDATION FOR EVALUATION
# -------------------------
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
oof_preds = np.zeros(len(df))
fold_counts, label_ratios = [], []

param_grid = {
    'n_estimators': [250],
    'max_depth': [7],
    'min_samples_split': [5],
    'bootstrap': [True],
    'criterion': ['log_loss']
}

# Perform grid search with pruning loop
features = X.columns.tolist()
X_current = X[features]
num_cores = int(os.environ.get("SLURM_CPUS_PER_TASK", multiprocessing.cpu_count()))
while True:
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    grid = GridSearchCV(rf, param_grid, cv=cv, scoring='roc_auc', n_jobs=1)
    grid.fit(X_current, y, groups=groups)
    best_rf = grid.best_estimator_
    print("\nBest hyperparameters:")
    for param, value in grid.best_params_.items():
        print(f" - {param}: {value}")

    importances = best_rf.feature_importances_
    important_features = [feat for feat, imp in zip(X_current.columns, importances) if imp >= 0.01]

    print(f"Retaining {len(important_features)} features out of {X_current.shape[1]}")
    if set(important_features) == set(X_current.columns):
        break
    X_current = X[important_features]

for train_idx, val_idx in cv.split(X_current, y, groups):
    # Split into train/val sets
    X_train = X_current.iloc[train_idx]
    y_train = y.iloc[train_idx]

    # Separate positives and negatives
    X_pos = X_train[y_train == 1]
    X_neg = X_train[y_train == 0]

    # Upsample positives to achieve ~1:10 ratio
    n_positives_target = min(len(X_neg) // 10, len(X_pos) * 10)
    X_pos_upsampled = resample(
        X_pos,
        replace=True,
        n_samples=n_positives_target,
        random_state=RANDOM_STATE
    )

    # Combine and shuffle
    X_train_balanced = pd.concat([X_neg, X_pos_upsampled]).sample(frac=1, random_state=RANDOM_STATE)
    y_train_balanced = y.loc[X_train_balanced.index]

    # Train and evaluate
    rf = RandomForestClassifier(**best_rf.get_params())
    rf.fit(X_train_balanced, y_train_balanced)

    X_val = X_current.iloc[val_idx]
    oof_preds[val_idx] = rf.predict_proba(X_val)[:, 1]


auc = roc_auc_score(y, oof_preds)
print(f"\n🔍 OOF AUC (gene-disjoint, stratified): {auc:.3f}")

# ROC Curve
fpr, tpr, _ = roc_curve(y, oof_preds)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Cross-Validated ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(ROC_PLOT_PATH)
print(f"📈 ROC curve saved to '{ROC_PLOT_PATH}'")

# Label balance per fold
print("\n📊 Label distribution per fold:")
for fold_idx, (_, val_idx) in enumerate(cv.split(X_current, y, groups)):
    y_val = y.iloc[val_idx]
    pos, neg = y_val.sum(), (y_val == 0).sum()
    print(f" - Fold {fold_idx}: {int(pos)} positive, {int(neg)} negative")

# Plot gene distribution per fold
fold_counts = []
for _, val_idx in cv.split(X, y, groups):
    val_groups = df.iloc[val_idx]["gpcr"]
    group_count = Counter(val_groups)
    fold_counts.append(group_count)

fold_df = pd.DataFrame(fold_counts).fillna(0).T
fold_df.columns = [f"Fold {i}" for i in range(N_FOLDS)]
fold_df.plot(kind="bar", stacked=True, figsize=(14, 6))
plt.ylabel("Number of complexes")
plt.title("Validation set gene group composition per fold")
plt.tight_layout()
plt.grid(axis='y')
plt.xticks([], [])
plt.legend(title="Fold")
plt.savefig(PLOT_OUTPUT_PATH)
print(f"📊 Fold distribution plot saved to '{PLOT_OUTPUT_PATH}'")

# -------------------------
# FINAL TRAINING ON FULL DATA
# -------------------------
# Recalculate positives and negatives
X_pos = X_current[y == 1]
X_neg = X_current[y == 0]

# Upsample positives to achieve ~1:10 ratio
n_positives_target = min(len(X_neg) // 10, len(X_pos) * 10)
X_pos_upsampled = resample(
    X_pos,
    replace=True,
    n_samples=n_positives_target,
    random_state=RANDOM_STATE
)

# Combine and shuffle
X_train_final = pd.concat([X_neg, X_pos_upsampled]).sample(frac=1, random_state=RANDOM_STATE)
y_train_final = y.loc[X_train_final.index]
rf_final = RandomForestClassifier(**best_rf.get_params(), random_state=RANDOM_STATE)

rf_final.fit(X_train_final, y_train_final)
joblib.dump(rf_final, MODEL_OUTPUT_PATH)
print(f"\n✅ Final model trained and saved to '{MODEL_OUTPUT_PATH}'")
end_time = time.time()
elapsed_time = end_time - start_time
print(f"Total runtime: {elapsed_time:.2f} seconds")
# -------------------------
# SAVE FEATURE IMPORTANCES
# -------------------------
final_importances = best_rf.feature_importances_
final_features = X_current.columns

# Create a DataFrame
feature_importance_df = pd.DataFrame({
    'Feature': final_features,
    'Importance': final_importances
}).sort_values(by='Importance', ascending=False)

# Print the table to console
print("\n🔎 Final Feature Importances:")
print(feature_importance_df.to_string(index=False))

# Save to CSV
feature_importance_df.to_csv(
    "/projects/ilfgrid/data/carlo/thesis/rf-score/table/rf/feature_importance_elegans_strict.csv",
    index=False
)
print("\n✅ Feature importances saved to 'selected_features_importance.csv'")
