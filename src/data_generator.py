import os
import numpy as np
import pandas as pd

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Reproducible results
np.random.seed(42)

# Number of driving samples
num_samples = 5000

# Generate input features
speed = np.random.uniform(40, 120, num_samples)
acceleration = np.random.uniform(-1.5, 2.5, num_samples)
gradient = np.random.uniform(-5, 8, num_samples)
traffic_density = np.random.uniform(0, 100, num_samples)
temperature = np.random.uniform(15, 40, num_samples)
distance = np.random.uniform(1, 10, num_samples)
vehicle_mass = np.random.uniform(1200, 2200, num_samples)

# Highway road types
road_type = np.random.choice(
    ["Highway", "Expressway", "Urban_Highway"],
    num_samples
)

# Base energy consumption
energy = (
    0.08
    + 0.000005 * (speed ** 2)
    + 0.025 * np.maximum(acceleration, 0)
    + 0.012 * gradient
    + 0.0008 * traffic_density
    + 0.00002 * (vehicle_mass - 1500)
    + 0.0005 * np.abs(temperature - 25)
)

# Road type effect
energy += np.where(road_type == "Expressway", 0.01, 0)
energy += np.where(road_type == "Urban_Highway", 0.025, 0)

# Measurement noise
energy += np.random.normal(0, 0.01, num_samples)

# Prevent unrealistic negative values
energy = np.maximum(energy, 0.05)

# Create dataframe
df = pd.DataFrame({
    "speed_kmph": speed,
    "acceleration_ms2": acceleration,
    "gradient_percent": gradient,
    "traffic_density_percent": traffic_density,
    "temperature_c": temperature,
    "distance_km": distance,
    "vehicle_mass_kg": vehicle_mass,
    "road_type": road_type,
    "energy_consumption_kwh_per_km": energy
})

# Create data folder
data_folder = os.path.join(BASE_DIR, "data")
os.makedirs(data_folder, exist_ok=True)

# Save dataset
dataset_path = os.path.join(data_folder, "ev_highway_dataset.csv")
df.to_csv(dataset_path, index=False)

print("Dataset generated successfully!")
print(f"Number of samples: {len(df)}")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset saved to:")
print(dataset_path)