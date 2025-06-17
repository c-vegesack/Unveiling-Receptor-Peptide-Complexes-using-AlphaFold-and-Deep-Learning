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
import multiprocessing
import time
from sklearn.utils import resample

# -------------------------
# CONFIGURATION
# -------------------------
INPUT_PATH = "/projects/ilfgrid/data/carlo/SPOC-testing/spoc-prediction/rf_data/input/af3_elegans_all_metrics_clean.csv"
MODEL_OUTPUT_PATH = "/projects/ilfgrid/data/carlo/thesis/rf-score/model_param/elegans_strict_forward_model.joblib"
PLOT_OUTPUT_PATH = "/projects/ilfgrid/data/carlo/thesis/rf-score/plots/rf_strict/elegans/gpcr_fold_distribution_elegans_strict_forward.png"
ROC_PLOT_PATH = "/projects/ilfgrid/data/carlo/thesis/rf-score/plots/rf_strict/elegans/roc_curve_cv_elegans_strict_forward.png"
FEATURE_IMPORTANCE_PATH = "/projects/ilfgrid/data/carlo/thesis/rf-score/table/rf_strict/feature_importance_elegans_strict_forward.csv"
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

cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
oof_preds = np.zeros(len(df))

param_grid = {
    'n_estimators': [250],
    'max_depth': [7],
    'min_samples_split': [5],
    'bootstrap': [True],
    'criterion': ['log_loss']
}

# -------------------------
# FORWARD SELECTION WRAPPER
# -------------------------
features = X.columns.tolist()
remaining_features = features.copy()
selected_features = []
best_auc = 0

# Determine available cores


while remaining_features:
    auc_per_feature = []
    for feat in remaining_features:
        candidate_features = selected_features + [feat]
        rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
        grid = GridSearchCV(rf, param_grid, cv=cv, scoring='roc_auc', n_jobs=1)
        grid.fit(X[candidate_features], y, groups=groups)
        best_rf_candidate = grid.best_estimator_

        oof_preds_candidate = np.zeros(len(df))
        for train_idx, val_idx in cv.split(X[candidate_features], y, groups):
            X_train = X.iloc[train_idx][candidate_features]
            y_train = y.iloc[train_idx]
            X_val = X.iloc[val_idx][candidate_features]
            best_rf_candidate.fit(X_train, y_train)
            oof_preds_candidate[val_idx] = best_rf_candidate.predict_proba(X_val)[:, 1]

        auc_candidate = roc_auc_score(y, oof_preds_candidate)
        auc_per_feature.append((feat, auc_candidate))
        print(f"Feature '{feat}' -> AUC: {auc_candidate:.3f}")

    # Select feature with highest AUC improvement
    best_feat, best_feat_auc = max(auc_per_feature, key=lambda x: x[1])
    if best_feat_auc > best_auc + 0.001:  # avoid tiny gains
        selected_features.append(best_feat)
        remaining_features.remove(best_feat)
        best_auc = best_feat_auc
        print(f"✅ Adding feature '{best_feat}' with AUC = {best_feat_auc:.3f}")
    else:
        print("No significant improvement. Stopping forward selection.")
        break

print("\n🔎 Final selected features:")
for f in selected_features:
    print(f" - {f}")

X_current = X[selected_features]

# -------------------------
# FINAL GRID SEARCH AND OOF EVALUATION
# -------------------------
rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
grid = GridSearchCV(rf, param_grid, cv=cv, scoring='roc_auc', n_jobs=1)
grid.fit(X_current, y, groups=groups)
best_rf = grid.best_estimator_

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

# -------------------------
# ROC Curve
# -------------------------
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

# -------------------------
# Label balance per fold
# -------------------------
print("\n📊 Label distribution per fold:")
for fold_idx, (_, val_idx) in enumerate(cv.split(X_current, y, groups)):
    y_val = y.iloc[val_idx]
    pos, neg = y_val.sum(), (y_val == 0).sum()
    print(f" - Fold {fold_idx}: {int(pos)} positive, {int(neg)} negative")

# -------------------------
# Plot gene distribution per fold
# -------------------------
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
# Recalculate full-data positives and negatives for final training
X_pos = X_current[y == 1]
X_neg = X_current[y == 0]
n_positives_target = min(len(X_neg) // 10, len(X_pos) * 10)
X_pos_upsampled = resample(
    X_pos,
    replace=True,
    n_samples=n_positives_target,
    random_state=RANDOM_STATE
)

# Combine and shuffle
X_train_final = pd.concat([X_neg, X_pos_upsampled]).sample(frac=1, random_state=RANDOM_STATE)

# Get corresponding labels
y_train_final = y.loc[X_train_final.index]
rf_final = RandomForestClassifier(**best_rf.get_params())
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
feature_importance_df = pd.DataFrame({
    'Feature': final_features,
    'Importance': final_importances
}).sort_values(by='Importance', ascending=False)

print("\n🔎 Final Feature Importances:")
print(feature_importance_df.to_string(index=False))

feature_importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
print(f"\n✅ Feature importances saved to '{FEATURE_IMPORTANCE_PATH}'")
