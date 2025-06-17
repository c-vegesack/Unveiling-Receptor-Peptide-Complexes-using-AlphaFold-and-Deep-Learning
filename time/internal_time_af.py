import os
import re
import csv

# Define your root output directory
root_dir = "/projects/ilfgrid/data/carlo/af3/seed-715/classifier/output/"
output_csv = "715_timings.csv"

# Regex patterns
pattern_feat = re.compile(r"Featurising data for seeds\s+\(715,\)\s+took\s+([\d.]+)\s+seconds")
pattern_inf = re.compile(r"extracting output structures for seeds\s+\(715,\)\s+took\s+([\d.]+)\s+seconds")

results = []

print(f"Scanning directory: {root_dir}")
folders = os.listdir(root_dir)
print(f"Found {len(folders)} folders.")

for folder in folders:
    folder_path = os.path.join(root_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    print(f"\nChecking folder: {folder}")
    log_files = [f for f in os.listdir(folder_path) if f.startswith("AF3_pred") and f.endswith("_log.txt")]
    
    if not log_files:
        print("  No log file found.")
        continue

    log_file_path = os.path.join(folder_path, log_files[0])
    print(f"  Using log file: {log_files[0]}")

    with open(log_file_path, "r") as f:
        log_text = f.read()

    match_feat = pattern_feat.search(log_text)
    match_inf = pattern_inf.search(log_text)

    if not match_feat:
        print("  Could not find featurising time.")
    if not match_inf:
        print("  Could not find inference time.")

    if match_feat and match_inf:
        feat_time = float(match_feat.group(1))
        inf_time = float(match_inf.group(1))
        total_time = feat_time + inf_time
        print(f"  Featurising: {feat_time}s, Inference: {inf_time}s, Total: {total_time}s")
        results.append((folder, total_time))
    else:
        print("  Skipping due to missing time information.")

# Write to CSV
if results:
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["identifier", "total_time_seconds"])
        writer.writerows(results)
    print(f"\nDone! Saved {len(results)} records to {output_csv}")
else:
    print("\nNo valid timing entries found.")
