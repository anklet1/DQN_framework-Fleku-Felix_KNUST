import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load original and repaired data
original = pd.read_csv("data/mimic.csv")
repaired = pd.read_csv("data/repaired_output.csv")

# Ensure they align
if original.shape != repaired.shape:
    raise ValueError("Original and repaired datasets do not have the same shape.")

# Calculate the absolute difference (change) between the two
difference = abs(original - repaired)

# Set up plots
plt.figure(figsize=(16, 5))

# Original data heatmap
plt.subplot(1, 3, 1)
sns.heatmap(original, cmap="Blues", cbar=False)
plt.title("Original Clean Data")

# Repaired data heatmap
plt.subplot(1, 3, 2)
sns.heatmap(repaired, cmap="Greens", cbar=False)
plt.title("Repaired Data")

# Difference heatmap
plt.subplot(1, 3, 3)
sns.heatmap(difference, cmap="Reds", cbar=False)
plt.title("Difference (Repaired - Original)")

plt.tight_layout()
plt.savefig("data/heatmap_comparison.png")
plt.show()
