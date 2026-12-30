import random
import time
import pandas as pd


# ==========================================
# VEHICLE TELEMETRY SIMULATOR
# ==========================================

def generate_telemetry(num_samples=20):

    data = []

    latitude = 16.5000
    longitude = 80.6500

    for sample in range(1, num_samples + 1):

        # Simulated vehicle movement
        latitude += random.uniform(-0.002, 0.002)
        longitude += random.uniform(-0.002, 0.002)

        # Vehicle parameters
        speed = random.uniform(40, 120)
        acceleration = random.uniform(-1.5, 2.5)

        # Simulated battery telemetry
        battery_voltage = random.uniform(350, 420)
        battery_current = random.uniform(20, 150)

        battery_power_kw = (
            battery_voltage * battery_current
        ) / 1000

        data.append({
            "sample_id": sample,
            "timestamp": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "latitude": latitude,
            "longitude": longitude,
            "speed_kmph": speed,
            "acceleration_ms2": acceleration,
            "battery_voltage_v": battery_voltage,
            "battery_current_a": battery_current,
            "battery_power_kw": battery_power_kw
        })

    return pd.DataFrame(data)


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("==========================================")
    print("       EV VEHICLE TELEMETRY SIMULATOR")
    print("==========================================")

    telemetry = generate_telemetry(20)

    print("\nGenerated Vehicle Telemetry:\n")

    print(
        telemetry.to_string(index=False)
    )

    print("\n==========================================")
    print("TELEMETRY GENERATION COMPLETED!")
    print("==========================================")