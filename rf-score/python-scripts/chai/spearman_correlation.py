import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark/models/Chai-1-868/calculated_scores.csv")
X = df.drop(columns=["identifier", "label", "gene_id"])
spearman_corr_matrix = X.corr(method='spearman')

# Optional: Mask the upper triangle
mask = np.triu(np.ones_like(spearman_corr_matrix, dtype=bool))

# Plot
plt.figure(figsize=(20, 18))

sns.heatmap(
    spearman_corr_matrix,
    mask=mask,
    annot=False,               # Remove annotations
    cmap='coolwarm',
    center=0,
    square=True,
    cbar_kws={'label': 'Spearman Correlation', 'shrink': 0.8}
)

plt.title("Spearman Correlation Matrix for Metrics derived from Chai-1", fontsize=26, weight='bold', pad=20)

# Remove x and y axis labels (they usually show 'Predictors' if set)
plt.xlabel("")  # Remove xlabel
plt.ylabel("")  # Remove ylabel

# Increase tick label sizes and rotate for clarity
plt.xticks(rotation=45, ha='right', fontsize=16)
plt.yticks(rotation=0, fontsize=16)

plt.tight_layout()
plt.savefig("/projects/ilfgrid/data/carlo/thesis/rf-score/plots/chai1_spearman_correlation_matrix.png", dpi=300)
plt.close()

