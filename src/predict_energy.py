import os
import joblib
import pandas as pd

# ==========================================
# PROJECT ROOT DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model_path = os.path.join(
    BASE_DIR,
    "models",
    "ev_energy_gbdt_model.pkl"
)

model = joblib.load(model_path)

print("==========================================")
print(" EV HIGHWAY ENERGY PREDICTION SYSTEM")
print("==========================================")

# ==========================================
# GET VEHICLE / ROAD INPUTS
# ==========================================

print("\nEnter current highway conditions:\n")

speed = float(input("Speed (km/h): "))
acceleration = float(input("Acceleration (m/s²): "))
gradient = float(input("Road Gradient (%): "))
traffic = float(input("Traffic Density (%): "))
temperature = float(input("Temperature (°C): "))
distance = float(input("Distance (km): "))
vehicle_mass = float(input("Vehicle Mass (kg): "))

print("\nRoad Type:")
print("1. Highway")
print("2. Expressway")
print("3. Urban_Highway")

road_choice = input("Select Road Type (1/2/3): ")

road_types = {
    "1": "Highway",
    "2": "Expressway",
    "3": "Urban_Highway"
}

road_type = road_types.get(
    road_choice,
    "Highway"
)

# ==========================================
# CREATE INPUT DATAFRAME
# ==========================================

vehicle_data = pd.DataFrame({
    "speed_kmph": [speed],
    "acceleration_ms2": [acceleration],
    "gradient_percent": [gradient],
    "traffic_density_percent": [traffic],
    "temperature_c": [temperature],
    "distance_km": [distance],
    "vehicle_mass_kg": [vehicle_mass],
    "road_type": [road_type]
})

# ==========================================
# PREDICT ENERGY
# ==========================================

prediction = model.predict(vehicle_data)

energy_consumption = prediction[0]

# ==========================================
# DISPLAY RESULT
# ==========================================

print("\n==========================================")
print("          PREDICTION RESULT")
print("==========================================")

print(f"Road Type              : {road_type}")
print(f"Speed                  : {speed:.2f} km/h")
print(f"Acceleration           : {acceleration:.2f} m/s²")
print(f"Gradient               : {gradient:.2f} %")
print(f"Traffic Density        : {traffic:.2f} %")

print(
    f"\nPredicted Energy       : "
    f"{energy_consumption:.4f} kWh/km"
)

# Energy required for the entered distance
total_energy = energy_consumption * distance

print(
    f"Estimated Energy for {distance:.2f} km : "
    f"{total_energy:.4f} kWh"
)

print("==========================================")