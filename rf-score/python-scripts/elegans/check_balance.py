import pandas as pd
from collections import Counter

# Path to your CSV file
csv_path = "/projects/ilfgrid/data/carlo/SPOC-testing/spoc-prediction/rf_data/input/af3_elegans_all_metrics.csv"  # <- replace with your actual file path

# Read the CSV
df = pd.read_csv(csv_path)

# Check if "label" column exists
if "label" not in df.columns:
    raise ValueError("❌ The CSV file does not contain a 'label' column.")

# Count occurrences of each label
label_counts = Counter(df["label"])

# Print results
print("📊 Label counts:")
for label, count in sorted(label_counts.items()):
    print(f" - Label {label}: {count}")
