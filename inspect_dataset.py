
import pandas as pd
import glob

# Find Excel dataset
files = glob.glob("health_lifestyle_dataset*.xlsx")

if not files:
    print("Dataset file not found!")
else:
    file = files[0]

    # Read Excel file
    excel = pd.ExcelFile(file)

    print("Available Sheets:")
    print(excel.sheet_names)

    for sheet in excel.sheet_names:
        data = pd.read_excel(file, sheet_name=sheet)

        print("\nSheet:", sheet)
        print("Dataset Shape:", data.shape)

        print("\nColumn Names:")
        print(data.columns.tolist())

        print("\nFirst 5 Records:")
        print(data.head())

        print("\nMissing Values:")
        print(data.isnull().sum())
