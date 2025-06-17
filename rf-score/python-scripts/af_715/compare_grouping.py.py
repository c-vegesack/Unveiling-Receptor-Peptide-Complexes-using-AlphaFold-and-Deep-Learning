import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# data_combined = {
#     "Correlation Threshold": [0.70, 0.80, 0.90],
#     "Strict AUC": [0.8373, 0.8505, 0.8441],
#     "Free AUC": [0.8416, 0.8594, 0.8626]
# }

data_combined = {
    "Correlation Threshold": [0.70, 0.80, 0.90],
    "Strict AUC": [0.7546, 0.7616, 0.7736],
    "Free AUC": [0.7940, 0.7888, 0.7874]
}


df_auc_combined = pd.DataFrame(data_combined)

# Plot setup
bar_width = 0.35
x = np.arange(len(df_auc_combined["Correlation Threshold"]))
bar_color = "#F9AA43"  # same color for both bars

fig, ax = plt.subplots(figsize=(8, 5))

# Plot strict bars with diagonal lines
bars1 = ax.barh(x - bar_width/2,
                df_auc_combined["Strict AUC"],
                height=bar_width,
                label="Strict Grouping",
                color=bar_color,
                edgecolor='black',
                hatch='///')  # diagonal lines

# Plot free bars without pattern
bars2 = ax.barh(x + bar_width/2,
                df_auc_combined["Free AUC"],
                height=bar_width,
                label="Free Grouping",
                color=bar_color,
                edgecolor='black')

# Labels and legend
ax.set_xlabel("AUC Score")
ax.set_ylabel("Correlation Threshold")
ax.set_title("AUC Scores by Correlation Threshold and Grouping\n RF - Chai-1")
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_yticks(x)
ax.set_yticklabels(df_auc_combined["Correlation Threshold"].astype(str))
ax.legend()

# Add text labels to each bar
for bars in [bars1, bars2]:
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.001, bar.get_y() + bar.get_height()/2,
                f"{width:.4f}", va='center', ha='left', fontsize=9)

plt.tight_layout()
ax.set_xlim(0, 1)

plt.show()
plt.savefig("auc_scores_combined_chai.png", dpi=300, bbox_inches='tight')