import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# PROJECT ROOT DIRECTORY
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# 1. LOAD DATASET
# ==========================================

dataset_path = os.path.join(
    BASE_DIR,
    "data",
    "ev_highway_dataset.csv"
)

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print(f"Total samples: {len(df)}")


# ==========================================
# 2. INPUTS AND TARGET
# ==========================================

X = df.drop(
    "energy_consumption_kwh_per_km",
    axis=1
)

y = df["energy_consumption_kwh_per_km"]


# ==========================================
# 3. COLUMN TYPES
# ==========================================

categorical_features = [
    "road_type"
]

numerical_features = [
    "speed_kmph",
    "acceleration_ms2",
    "gradient_percent",
    "traffic_density_percent",
    "temperature_c",
    "distance_km",
    "vehicle_mass_kg"
]


# ==========================================
# 4. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "road_type",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ==========================================
# 5. GBDT MODEL
# ==========================================

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)


# ==========================================
# 6. COMPLETE PIPELINE
# ==========================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ==========================================
# 7. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\nTraining GBDT model...")

pipeline.fit(
    X_train,
    y_train
)

print("Model training completed!")


# ==========================================
# 9. PREDICTIONS
# ==========================================

y_pred = pipeline.predict(X_test)


# ==========================================
# 10. MODEL EVALUATION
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

print("\n========== MODEL PERFORMANCE ==========")

print(f"MAE  : {mae:.5f} kWh/km")
print(f"RMSE : {rmse:.5f} kWh/km")
print(f"R²   : {r2:.5f}")


# ==========================================
# 11. SAVE MODEL
# ==========================================

models_folder = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(
    models_folder,
    exist_ok=True
)

model_path = os.path.join(
    models_folder,
    "ev_energy_gbdt_model.pkl"
)

joblib.dump(
    pipeline,
    model_path
)

print("\nModel saved successfully!")
print(f"Location: {model_path}")


# ==========================================
# 12. SAMPLE PREDICTION
# ==========================================

sample_vehicle = pd.DataFrame({
    "speed_kmph": [80],
    "acceleration_ms2": [0.5],
    "gradient_percent": [3],
    "traffic_density_percent": [40],
    "temperature_c": [30],
    "distance_km": [5],
    "vehicle_mass_kg": [1600],
    "road_type": ["Highway"]
})

prediction = pipeline.predict(
    sample_vehicle
)

print("\n========== SAMPLE PREDICTION ==========")

print(
    f"Predicted Energy Consumption: "
    f"{prediction[0]:.4f} kWh/km"
)