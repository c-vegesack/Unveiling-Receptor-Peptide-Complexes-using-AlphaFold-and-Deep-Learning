import pandas as pd
import json
from pathlib import Path

af3_root = Path("/projects/ilfgrid/data/carlo/af3/seed-715/classifier/output")

results = {
    "identifier": [],
    "ptm_max": [], "ptm_min": [], "ptm_avg": [],
    "iptm_max": [], "iptm_min": [], "iptm_avg": [],
    "ranking_score_max": [], "ranking_score_min": [], "ranking_score_avg": [],
}

# Iterate over all complex folders
for complex_dir in af3_root.iterdir():
    if not complex_dir.is_dir():
        continue

    identifier = complex_dir.name
    ptms, iptms, ranks = [], [], []

    for sample_dir in complex_dir.glob("seed-715_sample-*"):
        try:
            json_path = sample_dir / "summary_confidences.json"
            if json_path.exists():
                with open(json_path) as f:
                    data = json.load(f)
                    ptms.append(data["ptm"])
                    iptms.append(data["iptm"])
                    ranks.append(data["ranking_score"])
        except Exception as e:
            print(f"Error in {sample_dir}: {e}")

    results["identifier"].append(identifier)

    # PTM
    results["ptm_max"].append(max(ptms) if ptms else float("nan"))
    results["ptm_min"].append(min(ptms) if ptms else float("nan"))
    results["ptm_avg"].append(sum(ptms) / len(ptms) if ptms else float("nan"))
    
    # IPTM
    results["iptm_max"].append(max(iptms) if iptms else float("nan"))
    results["iptm_min"].append(min(iptms) if iptms else float("nan"))
    results["iptm_avg"].append(sum(iptms) / len(iptms) if iptms else float("nan"))
    
    # Ranking Score
    results["ranking_score_max"].append(max(ranks) if ranks else float("nan"))
    results["ranking_score_min"].append(min(ranks) if ranks else float("nan"))
    results["ranking_score_avg"].append(sum(ranks) / len(ranks) if ranks else float("nan"))

# Create and save CSV
df = pd.DataFrame(results)
df.to_csv("/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark/models/AF3_seed_715/internal_scores.csv", index=False)
print("Saved to af3 max scores csv!")
