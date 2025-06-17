import pandas as pd
import numpy as np
import joblib
import os

# -------------------------
# CONFIGURATION
# -------------------------
MODEL_PATH = "/projects/ilfgrid/data/carlo/SPOC-testing/spoc-prediction/rf_data/output/af3-msa-training-elegans/trained_rf_model.joblib"
BENCHMARK_SOURCE = "/projects/ilfgrid/data/carlo/SPOC-testing/spoc-prediction/rf_data/input/af3_all_metrics.csv"
OUTPUT_PATH = "/projects/ilfgrid/data/carlo/SPOC-testing/spoc-prediction/rf_data/output/af3-msa-training-elegans/af3-msa-42_with_training_spoc_scores.csv"

# -------------------------
# LOAD MODEL AND BENCHMARK DATA
# -------------------------
print("Loading trained model from:", MODEL_PATH)
rf_model = joblib.load(MODEL_PATH)
expected_features = rf_model.feature_names_in_

# Load benchmark
df = pd.read_csv(BENCHMARK_SOURCE)

# Make sure all required features exist
missing = set(expected_features) - set(df.columns)
if missing:
    raise ValueError(f"Missing required features: {missing}")

# Match and order features as during training
X = df[expected_features]

# Predict
df["spoc_score"] = rf_model.predict_proba(X)[:, 1]
# -------------------------
# SAVE RESULTS
# -------------------------
df.to_csv(OUTPUT_PATH, index=False)
print(f"✅ SPOC scores saved to '{OUTPUT_PATH}'")
