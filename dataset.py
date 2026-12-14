
import pandas as pd
import numpy as np

np.random.seed(42)

data = {
    "Age": np.random.randint(18, 50, 200),
    "Sleep_Hours": np.random.randint(4, 10, 200),
    "Exercise_Minutes": np.random.randint(0, 90, 200),
    "Screen_Time": np.random.randint(2, 12, 200),
    "Daily_Steps": np.random.randint(1000, 15000, 200),
    "Water_Intake": np.round(np.random.uniform(1, 4, 200), 1),
    "Work_Hours": np.random.randint(2, 12, 200)
}

df = pd.DataFrame(data)

df.to_csv("lifestyle.csv", index=False)

print("Dataset created successfully!")
print(df.head())
print("\nDataset Shape:", df.shape)