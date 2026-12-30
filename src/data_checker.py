import os
import pandas as pd

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset path
dataset_path = os.path.join(
    BASE_DIR,
    "data",
    "ev_highway_dataset.csv"
)

# Load dataset
df = pd.read_csv(dataset_path)

print("========== DATASET INFORMATION ==========")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nData types:")
print(df.dtypes)

print("\n========== DATASET CHECK COMPLETE ==========")