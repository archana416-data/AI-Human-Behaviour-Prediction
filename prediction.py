
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load clustered real dataset
data = pd.read_csv("real_clustered_lifestyle.csv")

# Select features
features = [
    "Sleep Hours",
    "Deep Sleep Hours",
    "Steps",
    "Calories Burned",
    "Screen Time",
    "Daily Working Hours"
]

X = data[features]

# Target variable
y = data["Lifestyle_Cluster"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("Random Forest Results")
print("---------------------")
print("Dataset Records:", len(data))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
joblib.dump(model, "random_forest_model.pkl")

print("\nRandom Forest Model Saved Successfully!")
