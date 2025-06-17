import numpy as np
import pandas as pd
from pathlib import Path

chai1_root = Path("/projects/ilfgrid/data/carlo/chai-1/classifier/output_msa")

results = {
    "identifier": [],
    "ptm_max": [], "ptm_min": [], "ptm_avg": [],
    "iptm_max": [], "iptm_min": [], "iptm_avg": [],
    "aggregate_score_max": [], "aggregate_score_min": [], "aggregate_score_avg": [],
}

for complex_dir in chai1_root.iterdir():
    if not complex_dir.is_dir():
        continue

    identifier = complex_dir.name.rsplit("_", 1)[0]
    ptms, iptms, aggregates = [], [], []

    for i in range(5):  # model_idx_0 to model_idx_4
        npz_path = complex_dir / f"scores.model_idx_{i}.npz"
        if npz_path.exists():
            try:
                data = np.load(npz_path)
                ptms.append(float(data["ptm"]))
                iptms.append(float(data["iptm"]))
                aggregates.append(float(data["aggregate_score"]))
            except Exception as e:
                print(f"Error reading {npz_path}: {e}")

    results["identifier"].append(identifier)

    # PTM
    results["ptm_max"].append(max(ptms) if ptms else float("nan"))
    results["ptm_min"].append(min(ptms) if ptms else float("nan"))
    results["ptm_avg"].append(np.mean(ptms) if ptms else float("nan"))

    # IPTM
    results["iptm_max"].append(max(iptms) if iptms else float("nan"))
    results["iptm_min"].append(min(iptms) if iptms else float("nan"))
    results["iptm_avg"].append(np.mean(iptms) if iptms else float("nan"))

    # Aggregate Score
    results["aggregate_score_max"].append(max(aggregates) if aggregates else float("nan"))
    results["aggregate_score_min"].append(min(aggregates) if aggregates else float("nan"))
    results["aggregate_score_avg"].append(np.mean(aggregates) if aggregates else float("nan"))

# Create and save DataFrame
df = pd.DataFrame(results)
df.to_csv("/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark/models/Chai-1-868-msa/internal_scores.csv", index=False)
print("Saved to chai1_max_scores.csv")
