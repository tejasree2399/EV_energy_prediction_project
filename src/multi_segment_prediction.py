import os
import math
import joblib
import pandas as pd

from map_api import get_elevation, calculate_distance
from traffic_api import get_traffic_data


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "ev_energy_gbdt_model.pkl"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)


# ============================================================
# GPS ROUTE POINTS
# ============================================================

route_points = [
    (16.5000, 80.6500),
    (16.5010, 80.6510),
    (16.5020, 80.6520),
    (16.5030, 80.6530),
    (16.5040, 80.6540),
    (16.5050, 80.6550)
]


# ============================================================
# VEHICLE / TEST INPUTS
# ============================================================

speed = 80.0
acceleration = 0.5
temperature = 30.0
vehicle_mass = 1600.0
road_type = "Highway"


# ============================================================
# TRAFFIC CONGESTION CALCULATION
# ============================================================

def calculate_congestion(current_speed, free_flow_speed):

    if free_flow_speed <= 0:
        return 0.0

    congestion = (
        1 - (current_speed / free_flow_speed)
    ) * 100

    congestion = max(0.0, min(100.0, congestion))

    return congestion


# ============================================================
# PROCESS ROAD SEGMENTS
# ============================================================

results = []

print("\n==============================================")
print("   MULTI-SEGMENT EV ENERGY PREDICTION")
print("==============================================")

print("\nFetching road elevation and traffic data...")


for i in range(len(route_points) - 1):

    start_lat, start_lon = route_points[i]
    end_lat, end_lon = route_points[i + 1]

    # --------------------------------------------------------
    # ELEVATION
    # --------------------------------------------------------

    start_elevation = get_elevation(
        start_lat,
        start_lon
    )

    end_elevation = get_elevation(
        end_lat,
        end_lon
    )

    # --------------------------------------------------------
    # DISTANCE
    # --------------------------------------------------------

    distance_m = calculate_distance(
        start_lat,
        start_lon,
        end_lat,
        end_lon
    )

    distance_km = distance_m / 1000.0

    # --------------------------------------------------------
    # GRADIENT
    # --------------------------------------------------------

    if distance_m > 0:

        elevation_difference = (
            end_elevation - start_elevation
        )

        gradient_percent = (
            elevation_difference / distance_m
        ) * 100

    else:

        gradient_percent = 0.0

    # --------------------------------------------------------
    # REAL-TIME TRAFFIC
    # --------------------------------------------------------

    try:

        traffic = get_traffic_data(
            start_lat,
            start_lon
        )

        flow = traffic.get(
            "flowSegmentData",
            {}
        )

        current_speed = float(
            flow.get("currentSpeed", speed)
        )

        free_flow_speed = float(
            flow.get("freeFlowSpeed", speed)
        )

        confidence = float(
            flow.get("confidence", 0)
        )

        road_closure = flow.get(
            "roadClosure",
            False
        )

        # Traffic congestion percentage
        traffic_density = calculate_congestion(
            current_speed,
            free_flow_speed
        )

    except Exception as error:

        print(
            f"\nTraffic API error on Segment {i + 1}: {error}"
        )

        current_speed = speed
        free_flow_speed = speed
        confidence = 0.0
        road_closure = False
        traffic_density = 0.0

    # --------------------------------------------------------
    # MODEL INPUT
    # --------------------------------------------------------

    input_data = pd.DataFrame([{

        "speed_kmph": speed,

        "acceleration_ms2": acceleration,

        "gradient_percent": gradient_percent,

        "traffic_density_percent": traffic_density,

        "temperature_c": temperature,

        "distance_km": distance_km,

        "vehicle_mass_kg": vehicle_mass,

        "road_type": road_type

    }])

    # --------------------------------------------------------
    # ENERGY PREDICTION
    # --------------------------------------------------------

    predicted_energy = float(
        model.predict(input_data)[0]
    )

    segment_energy = (
        predicted_energy * distance_km
    )

    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    results.append({

        "segment_id": i + 1,

        "start_latitude": start_lat,
        "start_longitude": start_lon,

        "end_latitude": end_lat,
        "end_longitude": end_lon,

        "start_elevation_m": start_elevation,
        "end_elevation_m": end_elevation,

        "distance_km": distance_km,

        "gradient_percent": gradient_percent,

        "current_speed_kmph": current_speed,

        "free_flow_speed_kmph": free_flow_speed,

        "traffic_density_percent": traffic_density,

        "traffic_confidence": confidence,

        "road_closure": road_closure,

        "predicted_energy_kwh_per_km": predicted_energy,

        "segment_energy_kwh": segment_energy

    })

    # --------------------------------------------------------
    # DISPLAY SEGMENT
    # --------------------------------------------------------

    print(
        f"\nSegment {i + 1}"
    )

    print(
        f"Distance       : {distance_km:.3f} km"
    )

    print(
        f"Gradient       : {gradient_percent:.2f} %"
    )

    print(
        f"Current Speed  : {current_speed:.1f} km/h"
    )

    print(
        f"Free Flow      : {free_flow_speed:.1f} km/h"
    )

    print(
        f"Traffic Proxy  : {traffic_density:.2f} %"
    )

    print(
        f"Energy         : {predicted_energy:.4f} kWh/km"
    )


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(results)


# ============================================================
# SAVE RESULTS
# ============================================================

output_path = os.path.join(
    RESULTS_DIR,
    "multi_segment_predictions.csv"
)

df.to_csv(
    output_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

total_distance = df["distance_km"].sum()

total_energy = df["segment_energy_kwh"].sum()

average_energy = (
    total_energy / total_distance
    if total_distance > 0
    else 0
)


print("\n==============================================")
print("          FINAL PREDICTION SUMMARY")
print("==============================================")

print(
    f"Total Segments   : {len(df)}"
)

print(
    f"Total Distance   : {total_distance:.3f} km"
)

print(
    f"Total Energy     : {total_energy:.4f} kWh"
)

print(
    f"Average Energy   : {average_energy:.4f} kWh/km"
)

print(
    f"\nResults saved to:"
)

print(output_path)

print(
    "\nMULTI-SEGMENT PREDICTION COMPLETED!"
)