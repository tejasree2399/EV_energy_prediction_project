import os
import joblib
import pandas as pd

from map_api import (
    calculate_distance,
    calculate_gradient
)

from traffic_api import get_traffic_data


# ==========================================
# PROJECT ROOT
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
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
print("   EV HIGHWAY ENERGY PREDICTION SYSTEM")
print("==========================================")


# ==========================================
# GPS ROUTE POINTS
# ==========================================

gps_points = [
    (16.5000, 80.6500),
    (16.5010, 80.6510),
    (16.5020, 80.6520),
    (16.5030, 80.6530),
    (16.5040, 80.6540),
    (16.5050, 80.6550)
]


# ==========================================
# VEHICLE PARAMETERS
# ==========================================

vehicle_mass = 1600.0
temperature = 30.0
acceleration = 0.5
road_type = "Highway"


# ==========================================
# PROCESS ROAD SEGMENTS
# ==========================================

results = []

print("\nProcessing road segments...")


for i in range(len(gps_points) - 1):

    start_lat, start_lon = gps_points[i]
    end_lat, end_lon = gps_points[i + 1]

    print(
        f"\nProcessing Segment {i + 1}..."
    )


    # --------------------------------------
    # DISTANCE
    # --------------------------------------

    distance_m = calculate_distance(
        start_lat,
        start_lon,
        end_lat,
        end_lon
    )

    distance_km = distance_m / 1000.0


    # --------------------------------------
    # GRADIENT
    # --------------------------------------

    gradient, start_elevation, end_elevation = (
        calculate_gradient(
            start_lat,
            start_lon,
            end_lat,
            end_lon
        )
    )


    # --------------------------------------
    # REAL-TIME TRAFFIC
    # --------------------------------------

    try:

        traffic_data = get_traffic_data(
            start_lat,
            start_lon
        )

        flow = traffic_data.get(
            "flowSegmentData",
            {}
        )

        current_speed = float(
            flow.get(
                "currentSpeed",
                0
            )
        )

        free_flow_speed = float(
            flow.get(
                "freeFlowSpeed",
                0
            )
        )

        confidence = float(
            flow.get(
                "confidence",
                0
            )
        )


        # ----------------------------------
        # TRAFFIC CONGESTION PROXY
        # ----------------------------------

        if free_flow_speed > 0:

            traffic_proxy = (
                1 -
                (
                    current_speed /
                    free_flow_speed
                )
            ) * 100

            traffic_proxy = max(
                0,
                min(
                    100,
                    traffic_proxy
                )
            )

        else:

            traffic_proxy = 0.0


    except Exception as e:

        print(
            "Traffic API error:",
            e
        )

        current_speed = 0.0
        free_flow_speed = 0.0
        confidence = 0.0
        traffic_proxy = 0.0


    # --------------------------------------
    # VEHICLE SPEED
    # --------------------------------------

    if current_speed > 0:

        speed = current_speed

    else:

        speed = 80.0


    # --------------------------------------
    # MODEL INPUT
    # --------------------------------------

    input_data = pd.DataFrame({

        "speed_kmph": [
            speed
        ],

        "acceleration_ms2": [
            acceleration
        ],

        "gradient_percent": [
            gradient
        ],

        "traffic_density_percent": [
            traffic_proxy
        ],

        "temperature_c": [
            temperature
        ],

        "distance_km": [
            distance_km
        ],

        "vehicle_mass_kg": [
            vehicle_mass
        ],

        "road_type": [
            road_type
        ]

    })


    # --------------------------------------
    # ENERGY PREDICTION
    # --------------------------------------

    predicted_energy = model.predict(
        input_data
    )[0]


    segment_energy = (
        predicted_energy *
        distance_km
    )


    # --------------------------------------
    # STORE RESULT
    # --------------------------------------

    results.append({

        "segment_id":
            i + 1,

        "start_latitude":
            start_lat,

        "start_longitude":
            start_lon,

        "end_latitude":
            end_lat,

        "end_longitude":
            end_lon,

        "start_elevation_m":
            start_elevation,

        "end_elevation_m":
            end_elevation,

        "distance_km":
            distance_km,

        "gradient_percent":
            gradient,

        "current_speed_kmph":
            current_speed,

        "free_flow_speed_kmph":
            free_flow_speed,

        "traffic_proxy_percent":
            traffic_proxy,

        "traffic_confidence":
            confidence,

        "predicted_energy_kwh_per_km":
            predicted_energy,

        "segment_energy_kwh":
            segment_energy
    })


    # --------------------------------------
    # DISPLAY
    # --------------------------------------

    print(
        f"Distance       : "
        f"{distance_km:.3f} km"
    )

    print(
        f"Gradient       : "
        f"{gradient:.2f} %"
    )

    print(
        f"Current Speed  : "
        f"{current_speed:.1f} km/h"
    )

    print(
        f"Free Flow      : "
        f"{free_flow_speed:.1f} km/h"
    )

    print(
        f"Traffic Proxy  : "
        f"{traffic_proxy:.2f} %"
    )

    print(
        f"ML Speed       : "
        f"{speed:.1f} km/h"
    )

    print(
        f"Energy         : "
        f"{predicted_energy:.4f} kWh/km"
    )


# ==========================================
# CREATE RESULTS DATAFRAME
# ==========================================

results_df = pd.DataFrame(
    results
)


# ==========================================
# TRIP SUMMARY
# ==========================================

total_distance = (
    results_df["distance_km"].sum()
)

total_energy = (
    results_df["segment_energy_kwh"].sum()
)

average_energy = (
    total_energy /
    total_distance
)


print("\n==========================================")
print("        FINAL PREDICTION SUMMARY")
print("==========================================")


print(
    f"Total Segments   : "
    f"{len(results_df)}"
)

print(
    f"Total Distance   : "
    f"{total_distance:.3f} km"
)

print(
    f"Total Energy     : "
    f"{total_energy:.4f} kWh"
)

print(
    f"Average Energy   : "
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
    "complete_ev_prediction.csv"
)


results_df.to_csv(
    output_path,
    index=False
)


# ==========================================
# COMPLETION
# ==========================================

print("\n==========================================")
print("  END-TO-END PREDICTION COMPLETED!")
print("==========================================")

print(
    "\nFinal results saved to:"
)

print(output_path)