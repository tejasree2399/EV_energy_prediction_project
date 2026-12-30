import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# PROJECT ROOT DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# ==========================================
# FILE PATHS
# ==========================================

dataset_path = os.path.join(
    BASE_DIR,
    "data",
    "ev_highway_dataset.csv"
)

model_path = os.path.join(
    BASE_DIR,
    "models",
    "ev_energy_gbdt_model.pkl"
)

results_folder = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(results_folder, exist_ok=True)


# ==========================================
# LOAD DATASET AND MODEL
# ==========================================

df = pd.read_csv(dataset_path)

model = joblib.load(model_path)

print("Dataset and trained model loaded successfully!")


# ==========================================
# INPUTS AND TARGET
# ==========================================

X = df.drop(
    "energy_consumption_kwh_per_km",
    axis=1
)

y = df[
    "energy_consumption_kwh_per_km"
]


# ==========================================
# SAME TRAIN/TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# PREDICTION
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# MODEL METRICS
# ==========================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(
    y_test,
    y_pred
)


print("\n========== MODEL ANALYSIS ==========")

print(f"MAE  : {mae:.5f} kWh/km")
print(f"RMSE : {rmse:.5f} kWh/km")
print(f"R²   : {r2:.5f}")


# ==========================================
# GRAPH 1: ACTUAL VS PREDICTED
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5
)

plt.xlabel("Actual Energy Consumption (kWh/km)")
plt.ylabel("Predicted Energy Consumption (kWh/km)")
plt.title("Actual vs Predicted EV Energy Consumption")

plt.grid(True)

actual_min = min(y_test.min(), y_pred.min())
actual_max = max(y_test.max(), y_pred.max())

plt.plot(
    [actual_min, actual_max],
    [actual_min, actual_max],
    linestyle="--"
)

plt.tight_layout()

actual_predicted_path = os.path.join(
    results_folder,
    "actual_vs_predicted.png"
)

plt.savefig(
    actual_predicted_path,
    dpi=300
)

plt.close()

print(
    "\nSaved:",
    actual_predicted_path
)


# ==========================================
# GRAPH 2: FEATURE IMPORTANCE
# ==========================================

preprocessor = model.named_steps["preprocessor"]
gbdt_model = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()

importance = gbdt_model.feature_importances_

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(
    feature_importance.to_string(index=False)
)

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["feature"],
    feature_importance["importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Feature Importance - GBDT Model")

plt.gca().invert_yaxis()

plt.tight_layout()

feature_importance_path = os.path.join(
    results_folder,
    "feature_importance.png"
)

plt.savefig(
    feature_importance_path,
    dpi=300
)

plt.close()

print(
    "\nSaved:",
    feature_importance_path
)


# ==========================================
# GRAPH 3: ENERGY DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 6))

plt.hist(
    df["energy_consumption_kwh_per_km"],
    bins=30
)

plt.xlabel("Energy Consumption (kWh/km)")
plt.ylabel("Number of Samples")
plt.title("EV Energy Consumption Distribution")

plt.grid(True)

plt.tight_layout()

energy_distribution_path = os.path.join(
    results_folder,
    "energy_distribution.png"
)

plt.savefig(
    energy_distribution_path,
    dpi=300
)

plt.close()

print(
    "Saved:",
    energy_distribution_path
)


# ==========================================
# COMPLETE
# ==========================================

print("\n==========================================")
print("MODEL ANALYSIS COMPLETED SUCCESSFULLY!")
print("==========================================")