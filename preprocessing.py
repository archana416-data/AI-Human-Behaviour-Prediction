
import pandas as pd
import glob

# Find real dataset
files = glob.glob("health_lifestyle_dataset*.xlsx")

if not files:
    print("Dataset not found!")
    exit()

# Load Excel dataset
data = pd.read_excel(files[0])

print("Original Dataset Shape:", data.shape)

# Select lifestyle features
features = [
    "Sleep Hours",
    "Deep Sleep Hours",
    "Steps",
    "Calories Burned",
    "Screen Time",
    "Daily Working Hours"
]

# Create clean dataset
cleaned_data = data[features].copy()

# Handle missing values
cleaned_data = cleaned_data.fillna(
    cleaned_data.median()
)

# Remove duplicate records
cleaned_data = cleaned_data.drop_duplicates()

# Save cleaned dataset
cleaned_data.to_csv(
    "real_cleaned_lifestyle.csv",
    index=False
)

print("\nCleaned Dataset:")
print(cleaned_data.head())

print("\nMissing Values:")
print(cleaned_data.isnull().sum())

print("\nFinal Dataset Shape:", cleaned_data.shape)

print("\nReal Dataset Preprocessing Completed!")
