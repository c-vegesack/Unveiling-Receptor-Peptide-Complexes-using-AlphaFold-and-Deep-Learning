import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker

# Load data
df = pd.read_csv("/projects/ilfgrid/data/carlo/GPCR_peptide_benchmarking/classifier_benchmark/models/AF3_seed_715/calculated_scores.csv")
X = df.drop(columns=["identifier", "label", "gene_id"])
spearman_corr_matrix = X.corr(method='spearman')

# Optional: Mask the upper triangle
mask = np.triu(np.ones_like(spearman_corr_matrix, dtype=bool))

# Plot the heatmap without colorbar
fig, ax = plt.subplots(figsize=(24, 22))  # Slightly larger for bigger labels

sns.heatmap(
    spearman_corr_matrix,
    mask=mask,
    annot=False,
    cmap='coolwarm',  # Keep coolwarm
    center=0,
    square=True,
    cbar=False,  # Hide the colorbar
    ax=ax
)

# Increase tick label sizes and rotation
ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=45,
    ha='right',
    fontsize=22,
    weight='bold'
)
ax.set_yticklabels(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=22,
    weight='bold'
)

ax.set_title("Spearman Correlation Matrix for Metrics derived from AF3", fontsize=30, weight='bold', pad=20)

plt.tight_layout()
plt.savefig("/projects/ilfgrid/data/carlo/thesis/rf-score/plots/af3_spearman_correlation_matrix_no_cbar.png", dpi=300)
plt.close()

import matplotlib.ticker as ticker

# Create a separate horizontal colorbar
fig, ax = plt.subplots(figsize=(12, 2))

# Set colorbar range to -1 and +1
vmin = -1
vmax = 1

norm = plt.Normalize(vmin=vmin, vmax=vmax)
sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
sm.set_array([])

# Create colorbar
cbar = fig.colorbar(sm, orientation='horizontal', cax=ax, shrink=0.8)

# Set tick labels to be symmetric: -1, -0.75, -0.5, ..., 1
ticks = np.linspace(-1, 1, 9)  # adjust the number of ticks as needed
cbar.set_ticks(ticks)
cbar.set_ticklabels([f'{t:.2f}' for t in ticks])

# Set label
cbar.set_label('Spearman Correlation', fontsize=22, weight='bold')
cbar.ax.tick_params(labelsize=18)

plt.tight_layout()
plt.savefig("/projects/ilfgrid/data/carlo/thesis/rf-score/plots/af3_spearman_correlation_colorbar.png", dpi=300)
plt.close()

