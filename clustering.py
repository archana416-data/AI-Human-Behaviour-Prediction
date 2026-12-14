import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load real cleaned dataset
data = pd.read_csv("real_cleaned_lifestyle.csv")

# Select lifestyle features
features = [
    "Sleep Hours",
    "Deep Sleep Hours",
    "Steps",
    "Calories Burned",
    "Screen Time",
    "Daily Working Hours"
]

X = data[features]

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

data["Lifestyle_Cluster"] = kmeans.fit_predict(X_scaled)

# Display cluster distribution
print("K-Means Clustering Results")

print("\nCluster Distribution:")
print(data["Lifestyle_Cluster"].value_counts().sort_index())

# Lifestyle group analysis
print("\nLifestyle Group Analysis:")
print(
    data.groupby("Lifestyle_Cluster")[features]
    .mean().round(2)
)

# Detailed analysis
print("\nDetailed Lifestyle Group Analysis:")
print(
    data.groupby("Lifestyle_Cluster")[features]
    .mean().round(2).to_string()
)

# Save clustered dataset
data.to_csv("real_clustered_lifestyle.csv", index=False)

# Save models
joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nK-Means Clustering Completed Successfully!")