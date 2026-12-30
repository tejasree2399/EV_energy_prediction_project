import os
import pandas as pd
import matplotlib.pyplot as plt


# Project path
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# CSV path
CSV_PATH = os.path.join(
    BASE_DIR,
    "results",
    "multi_segment_predictions.csv"
)

# Output path
OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "results",
    "gradient_vs_energy.png"
)


# Read prediction data
df = pd.read_csv(CSV_PATH)


# Create graph
plt.figure(figsize=(8, 5))

plt.plot(
    df["gradient_percent"],
    df["predicted_energy_kwh_per_km"],
    marker="o"
)

plt.xlabel("Road Gradient (%)")
plt.ylabel("Predicted Energy (kWh/km)")
plt.title("Road Gradient vs Predicted EV Energy")

plt.grid(True)

plt.tight_layout()

# Save graph
plt.savefig(OUTPUT_PATH)

plt.show()

print("\nGraph saved successfully:")
print(OUTPUT_PATH)
# ============================================================
# SEGMENT-WISE ENERGY CONSUMPTION
# ============================================================

SEGMENT_OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "results",
    "segment_energy.png"
)

plt.figure(figsize=(8, 5))

plt.bar(
    df["segment_id"],
    df["segment_energy_kwh"]
)

plt.xlabel("Road Segment")
plt.ylabel("Energy Consumption (kWh)")
plt.title("Segment-wise EV Energy Consumption")

plt.grid(axis="y")

plt.tight_layout()

plt.savefig(SEGMENT_OUTPUT_PATH)

plt.show()

print("\nSecond graph saved successfully:")
print(SEGMENT_OUTPUT_PATH)
# ============================================================
# CUMULATIVE ENERGY CONSUMPTION
# ============================================================

df["cumulative_energy_kwh"] = (
    df["segment_energy_kwh"].cumsum()
)

CUMULATIVE_OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "results",
    "cumulative_energy.png"
)

plt.figure(figsize=(8, 5))

plt.plot(
    df["segment_id"],
    df["cumulative_energy_kwh"],
    marker="o"
)

plt.xlabel("Road Segment")
plt.ylabel("Cumulative Energy (kWh)")
plt.title("Cumulative EV Energy Consumption")

plt.grid(True)

plt.tight_layout()

plt.savefig(CUMULATIVE_OUTPUT_PATH)

plt.show()

print("\nThird graph saved successfully:")
print(CUMULATIVE_OUTPUT_PATH)