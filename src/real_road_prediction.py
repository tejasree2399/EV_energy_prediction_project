import os
import joblib
import pandas as pd

from road_context import get_road_context
from traffic_api import get_traffic_data


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "ev_energy_gbdt_model.pkl"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained GBDT model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ============================================================
# REAL ROAD GPS COORDINATES
# ============================================================

start_lat = 16.5000
start_lon = 80.6500

end_lat = 16.5010
end_lon = 80.6510


# ============================================================
# GET REAL ROAD CONTEXT
# ============================================================

print("\nFetching real road context...")

road = get_road_context(
    start_lat,
    start_lon,
    end_lat,
    end_lon
)


print("\n========================================")
print("        REAL ROAD CONTEXT")
print("========================================")

print(f"Road Name       : {road['road_name']}")
print(f"City            : {road['city']}")
print(f"Distance        : {road['distance_m']:.2f} m")
print(f"Start Elevation : {road['start_elevation_m']:.2f} m")
print(f"End Elevation   : {road['end_elevation_m']:.2f} m")
print(f"Gradient        : {road['gradient_percent']:.2f} %")


# ============================================================
# GET REAL-TIME TRAFFIC DATA
# ============================================================

print("\nFetching real-time traffic data...")

traffic = get_traffic_data(
    start_lat,
    start_lon
)

flow = traffic.get(
    "flowSegmentData",
    {}
)

current_speed = float(
    flow.get("currentSpeed", 0)
)

free_flow_speed = float(
    flow.get("freeFlowSpeed", 0)
)

confidence = flow.get(
    "confidence",
    0
)


# ============================================================
# CALCULATE TRAFFIC PROXY
# ============================================================

if free_flow_speed > 0:

    traffic_proxy = (
        1 - (current_speed / free_flow_speed)
    ) * 100

    traffic_proxy = max(
        0,
        min(100, traffic_proxy)
    )

else:

    traffic_proxy = 0.0


print("\n========================================")
print("        REAL-TIME TRAFFIC")
print("========================================")

print(
    f"Current Speed   : "
    f"{current_speed:.1f} km/h"
)

print(
    f"Free Flow Speed : "
    f"{free_flow_speed:.1f} km/h"
)

print(
    f"Traffic Proxy   : "
    f"{traffic_proxy:.2f} %"
)

print(
    f"Confidence      : "
    f"{confidence}"
)


# ============================================================
# VEHICLE INPUTS
# ============================================================

speed = current_speed
acceleration = 0.5
temperature = 30.0
vehicle_mass = 1600.0

distance_km = (
    road["distance_m"] / 1000
)


# ============================================================
# CREATE ML INPUT
# ============================================================

input_data = pd.DataFrame([{

    "speed_kmph": speed,

    "acceleration_ms2":
        acceleration,

    "gradient_percent":
        road["gradient_percent"],

    "traffic_density_percent":
        traffic_proxy,

    "temperature_c":
        temperature,

    "distance_km":
        distance_km,

    "vehicle_mass_kg":
        vehicle_mass,

    "road_type":
        "Highway"
}])


print("\n========================================")
print("          ML INPUT")
print("========================================")

print(
    input_data.to_string(
        index=False
    )
)


# ============================================================
# ENERGY PREDICTION
# ============================================================

print("\nRunning GBDT energy prediction...")

predicted_energy = model.predict(
    input_data
)[0]

total_energy = (
    predicted_energy * distance_km
)


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n========================================")
print("       EV ENERGY PREDICTION")
print("========================================")

print(
    f"Predicted Energy : "
    f"{predicted_energy:.4f} kWh/km"
)

print(
    f"Road Distance    : "
    f"{distance_km:.3f} km"
)

print(
    f"Estimated Energy : "
    f"{total_energy:.4f} kWh"
)

print("========================================")

print(
    "\nREAL ROAD + REAL TRAFFIC "
    "→ ML PREDICTION COMPLETED!"
)