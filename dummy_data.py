import pandas as pd
import numpy as np

# Create 100,000 rows × 10 columns of random float data
df = pd.DataFrame(
    np.random.rand(100_000, 10) * 100, 
    columns=[f"feature_{i}" for i in range(10)]
)

# Save to a CSV file in your data folder
df.to_csv("data/dummy_data.csv", index=False)

print("10MB dataset generated and saved to data/dummy_data.csv")
