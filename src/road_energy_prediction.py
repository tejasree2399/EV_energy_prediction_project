import os
import random
import joblib
import pandas as pd

from road_context import generate_road_context


# ==========================================
# PROJECT ROOT DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


# ==========================================
# LOAD TRAINED GBDT MODEL
# ==========================================

model_path = os.path.join(
    BASE_DIR,
    "models",
    "ev_energy_gbdt_model.pkl"
)

model = joblib.load(model_path)

print("==========================================")
print(" EV HIGHWAY ROAD ENERGY PREDICTION")
print("==========================================")


# ==========================================
# GENERATE ROAD CONTEXT
# ==========================================

road_data = generate_road_context(20)


# ==========================================
# VEHICLE PARAMETERS
# ==========================================

vehicle_mass = 1600
temperature = 30


# ==========================================
# GENERATE VEHICLE CONDITIONS
# ==========================================

speed_values = []
acceleration_values = []

for limit in road_data["speed_limit_kmph"]:

    speed = random.uniform(
        max(40, limit - 20),
        limit
    )

    acceleration = random.uniform(
        -0.5,
        1.5
    )

    speed_values.append(speed)
    acceleration_values.append(acceleration)


# ==========================================
# CREATE MODEL INPUT
# ==========================================

prediction_data = pd.DataFrame({
    "speed_kmph": speed_values,
    "acceleration_ms2": acceleration_values,
    "gradient_percent": road_data["gradient_percent"],
    "traffic_density_percent": road_data["traffic_density_percent"],
    "temperature_c": temperature,
    "distance_km": road_data["segment_distance_km"],
    "vehicle_mass_kg": vehicle_mass,
    "road_type": road_data["road_type"]
})


# ==========================================
# PREDICT ENERGY
# ==========================================

predictions = model.predict(
    prediction_data
)


# ==========================================
# ADD PREDICTIONS TO ROAD DATA
# ==========================================

road_data["vehicle_speed_kmph"] = speed_values

road_data["acceleration_ms2"] = acceleration_values

road_data["predicted_energy_kwh_per_km"] = predictions

road_data["predicted_segment_energy_kwh"] = (
    predictions *
    road_data["segment_distance_km"]
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== ROAD SEGMENT PREDICTIONS ==========\n")

columns_to_display = [
    "segment_id",
    "road_type",
    "gradient_percent",
    "traffic_density_percent",
    "vehicle_speed_kmph",
    "segment_distance_km",
    "predicted_energy_kwh_per_km",
    "predicted_segment_energy_kwh"
]

print(
    road_data[columns_to_display]
    .to_string(index=False)
)


# ==========================================
# TOTAL ENERGY
# ==========================================

total_energy = road_data[
    "predicted_segment_energy_kwh"
].sum()

total_distance = road_data[
    "segment_distance_km"
].sum()

average_energy = total_energy / total_distance


# ==========================================
# SUMMARY
# ==========================================

print("\n==========================================")
print("             TRIP SUMMARY")
print("==========================================")

print(
    f"Total Distance       : "
    f"{total_distance:.2f} km"
)

print(
    f"Total Predicted Energy: "
    f"{total_energy:.4f} kWh"
)

print(
    f"Average Energy       : "
    f"{average_energy:.4f} kWh/km"
)


# ==========================================
# SAVE RESULTS
# ==========================================

results_folder = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(
    results_folder,
    exist_ok=True
)

output_path = os.path.join(
    results_folder,
    "road_energy_predictions.csv"
)

road_data.to_csv(
    output_path,
    index=False
)

print("\nResults saved to:")
print(output_path)

print("\n==========================================")
print("ROAD ENERGY PREDICTION COMPLETED!")
print("==========================================")