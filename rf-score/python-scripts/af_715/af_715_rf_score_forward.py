import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
import warnings
import os
import joblib
import multiprocessing
import time
os.environ["OMP_NUM_THREADS"] = os.environ.get("SLURM_CPUS_PER_TASK", "1")
warnings.filterwarnings("ignore")
start_time = time.time()
# Load data
df = pd.read_csv("/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark/models/AF3_seed_715/calculated_scores.csv")
X = df.drop(columns=["identifier", "label", "gene_id"])
y = df["label"]
# Extract 'name1' from 'identifier' (splitting at '_human___')
df["gpcr"] = df["identifier"].apply(lambda x: x.split("_human___")[0])

# Grouping
groups = df["gpcr"]
start_time = time.time()
# Initial set of features
features = X.columns.tolist()

# Prepare group-aware stratified folds
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# Define hyperparameter grid
param_grid = {
    'n_estimators': [150, 200, 250],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5],
    'bootstrap': [True, False],
    'criterion': ['gini', 'log_loss']
}

# ===============================
# Forward Selection Wrapper Start
# ===============================
num_cores = multiprocessing.cpu_count()
remaining_features = features.copy()
selected_features = []
best_auc = 0

while remaining_features:
    auc_per_feature = []
    for feat in remaining_features:
        candidate_features = selected_features + [feat]
        rf = RandomForestClassifier(random_state=42, n_jobs=1)
        grid = GridSearchCV(rf, param_grid, cv=cv, scoring='roc_auc', n_jobs=num_cores)
        grid.fit(X[candidate_features], y, groups=groups)
        best_rf_candidate = grid.best_estimator_

        # OOF predictions with best estimator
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

    # Select the feature that yields the highest AUC
    best_feat, best_feat_auc = max(auc_per_feature, key=lambda x: x[1])

    if best_feat_auc > best_auc + 0.001:  # small threshold to avoid noise
        selected_features.append(best_feat)
        remaining_features.remove(best_feat)
        best_auc = best_feat_auc
        print(f"Adding feature '{best_feat}' with AUC = {best_feat_auc:.3f}")
    else:
        print("No significant improvement. Stopping forward selection.")
        break

print("Final selected features:")
for f in selected_features:
    print(f" - {f}")

X_current = X[selected_features]

# ================================
# Forward Selection Wrapper End
# ================================

# Use the best estimator from the last selected feature
rf = RandomForestClassifier(random_state=42, n_jobs=1)
grid = GridSearchCV(rf, param_grid, cv=cv, scoring='roc_auc', n_jobs=num_cores)
grid.fit(X_current, y, groups=groups)
best_rf = grid.best_estimator_

# Out-of-fold prediction loop + per-fold feature importances
oof_preds = np.zeros(len(df))
oof_true = y.values

feature_importances = []
fold_metrics = []

fold_sizes = []
fold_positives = []
fold_negatives = []

for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_current, y, groups)):
    X_train = X_current.iloc[train_idx]
    y_train = y.iloc[train_idx]
    X_val = X_current.iloc[val_idx]
    y_val = y.iloc[val_idx]
    rf = RandomForestClassifier(**best_rf.get_params())
    rf.fit(X_train, y_train)

    oof_preds[val_idx] = rf.predict_proba(X_val)[:, 1]
    feature_importances.append(rf.feature_importances_)

    fold_auc = roc_auc_score(y_val, oof_preds[val_idx])
    y_pred_bin = (oof_preds[val_idx] >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred_bin).ravel()

    fold_metrics.append({
        "fold": fold_idx,
        "auc": fold_auc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_pos": y_val.sum(),
        "n_neg": len(y_val) - y_val.sum(),
        "n_total": len(y_val)
    })

    fold_sizes.append(len(y_val))
    fold_positives.append(y_val.sum())
    fold_negatives.append(len(y_val) - y_val.sum())

pd.DataFrame(fold_metrics).to_csv(
    "/projects/ilfgrid/data/carlo/thesis/rf-score/table/rf/fold_metrics_af3_715_forward.csv",
    index=False
)
print("Saved fold metrics to 'fold_metrics_af3_715.csv'")
end_time = time.time()
elapsed_time = end_time - start_time
print(f"Total runtime: {elapsed_time:.2f} seconds")
# Plot fold sizes
plt.figure(figsize=(8, 5))
plt.bar(range(len(fold_sizes)), fold_sizes, color='lightblue', edgecolor='black')
plt.xlabel("Fold")
plt.ylabel("Number of Samples")
plt.title("Number of Samples per Fold")
plt.xticks(range(len(fold_sizes)), labels=[f"Fold {i}" for i in range(len(fold_sizes))])
plt.tight_layout()
plt.savefig("/projects/ilfgrid/data/carlo/thesis/rf-score/plots/rf/af3_715/fold_sizes_af3_715_forward.png")
print("Saved fold size plot to 'fold_sizes_af3_715.png'")

# Plot positives vs. negatives per fold
x = np.arange(len(fold_sizes))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar(x - width/2, fold_positives, width, label='Positives', color='green', edgecolor='black')
plt.bar(x + width/2, fold_negatives, width, label='Negatives', color='red', edgecolor='black')
plt.xlabel("Fold")
plt.ylabel("Number of Samples")
plt.title("Positive and Negative Samples per Fold")
plt.xticks(x, labels=[f"Fold {i}" for i in range(len(fold_sizes))])
plt.legend()
plt.tight_layout()
plt.savefig("/projects/ilfgrid/data/carlo/thesis/rf-score/plots/rf/af3_715/fold_pos_neg_af3_715_forward.png")
print("Saved positives vs. negatives plot to 'fold_pos_neg_af3_715_forward.png'")

# Aggregate feature importance
feature_importances = np.array(feature_importances)
mean_importance = feature_importances.mean(axis=0)
std_importance = feature_importances.std(axis=0)

feature_importance_df = pd.DataFrame({
    "feature": X_current.columns,
    "mean_importance": mean_importance,
    "std_importance": std_importance
}).sort_values(by="mean_importance", ascending=False)

feature_importance_df.to_csv(
    "/projects/ilfgrid/data/carlo/thesis/rf-score/table/rf/feature_importance_af3_715_forward.csv",
    index=False
)
print("Saved feature importances with stability to 'feature_importance_af3_715.csv'")

# Evaluate overall OOF AUC
oof_auc = roc_auc_score(oof_true, oof_preds)
print(f"OOF AUC (no leakage): {oof_auc:.3f}")

# Plot ROC curve
fpr, tpr, _ = roc_curve(oof_true, oof_preds)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (OOF AUC = {oof_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Out-of-Fold ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("/projects/ilfgrid/data/carlo/thesis/rf-score/plots/rf/af3_715/roc_curve_oof_af3_715_forward.png")
print("ROC curve saved to 'roc_curve_oof_af3_715.png'")

# Save OOF predictions
df["InteractionProbability"] = oof_preds
df = df[['identifier', 'InteractionProbability']]
df.to_csv(
    "/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark/models/AF3_seed_715_rf_score_forward/predictions.csv",
    index=False
)
print("Saved predictions to 'predictions.csv'")

