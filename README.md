# 🚗 EV Highway Energy Consumption Prediction Using Road and Traffic Context

## 📌 Project Overview

Electric Vehicles (EVs) are becoming an important part of modern transportation. One of the major challenges faced by EV users is accurately estimating how much battery energy will be required to travel through different road conditions.

Energy consumption of an EV is not constant. It changes depending on several factors such as vehicle speed, acceleration, road gradient, traffic conditions, vehicle mass, temperature, and road type.

This project presents a Machine Learning based system for predicting EV energy consumption on highway road segments by combining road context, vehicle parameters, GPS coordinates, elevation information, and real-time traffic flow data.

A Gradient Boosting Decision Tree (GBDT) regression model is trained to estimate EV energy consumption in kWh/km. The system then uses road and traffic information for individual road segments to estimate the energy required for each segment and the overall trip.

\---

## 🎯 Problem Statement

Accurate EV energy prediction is important for reducing range anxiety and improving route planning.

Traditional energy estimation methods may use fixed energy consumption values, but actual EV energy consumption varies according to road and traffic conditions.

For example:

* Uphill roads generally require more energy.
* Downhill roads can reduce energy consumption.
* Traffic conditions affect vehicle speed and driving behavior.
* Higher acceleration can increase energy usage.
* Vehicle mass affects the energy required to move the vehicle.
* Different road types can have different driving characteristics.

Therefore, this project aims to develop a system that considers these contextual factors and predicts EV energy consumption for upcoming highway road segments.

\---

## 🎯 Project Objectives

The main objectives of this project are:

1. To develop a Machine Learning model for EV energy consumption prediction.
2. To generate and analyze EV highway driving data.
3. To use GPS coordinates to obtain road-related information.
4. To calculate road distance and gradient using elevation data.
5. To integrate real-time traffic flow information.
6. To calculate a traffic congestion proxy using current speed and free-flow speed.
7. To combine vehicle, road, and traffic information into a single ML input.
8. To predict energy consumption in kWh/km.
9. To calculate energy consumption for individual road segments.
10. To visualize and analyze the predicted energy consumption.

\---

## 🧠 Proposed System

The proposed system follows an end-to-end data-to-prediction pipeline.

```text
GPS Coordinates
       ↓
Road Context Extraction
       ↓
Elevation \\\\\\\& Distance Calculation
       ↓
Road Gradient Calculation
       ↓
Real-Time Traffic Data
       ↓
Traffic Congestion Proxy
       ↓
Vehicle Parameters
       ↓
Machine Learning Model
       ↓
GBDT Energy Prediction
       ↓
Segment Energy Calculation
       ↓
Trip Energy Estimation
       ↓
Visualization \\\\\\\& Analysis
The road is divided into multiple segments. For each segment, road conditions and traffic information are collected and passed to the trained ML model.

🛠️ Technologies Used
Programming Language
Python 3
Data Processing
Pandas
NumPy
Machine Learning
Scikit-learn
Gradient Boosting Regressor
One-Hot Encoding
Train-Test Split
MAE
RMSE
R² Score
Visualization
Matplotlib
Seaborn
Model Storage
Joblib
APIs and External Data Sources
Open-Meteo Elevation API
OpenStreetMap / Nominatim
TomTom Traffic Flow API
Development Environment
Visual Studio Code
Git
GitHub
🤖 Machine Learning Model

The project uses a Gradient Boosting Decision Tree (GBDT) Regression Model for predicting EV energy consumption.

Gradient Boosting combines multiple decision trees sequentially. Each new tree attempts to reduce the prediction error of the previous trees.

The model is suitable for this project because EV energy consumption depends on multiple interacting numerical and categorical features.

📊 Model Input Features

The model uses the following features:

Feature	Description
speed\\\\\\\_kmph	Vehicle speed in km/h
acceleration\\\\\\\_ms2	Vehicle acceleration in m/s²
gradient\\\\\\\_percent	Road slope/gradient
traffic\\\\\\\_density\\\\\\\_percent	Traffic congestion proxy
temperature\\\\\\\_c	Ambient temperature
distance\\\\\\\_km	Road segment distance
vehicle\\\\\\\_mass\\\\\\\_kg	Vehicle mass
road\\\\\\\_type	Type of road

Target variable:

energy\\\\\\\_consumption\\\\\\\_kwh\\\\\\\_per\\\\\\\_km
📈 Dataset Generation

A simulated highway EV dataset was created for developing and testing the Machine Learning pipeline.

The dataset contains 5000 samples with road, vehicle, environmental, and traffic-related parameters.

The dataset includes:

Vehicle speed
Acceleration
Road gradient
Traffic density
Temperature
Distance
Vehicle mass
Road type
Energy consumption

The generated dataset is used to train and evaluate the GBDT model.

The dataset is simulated for academic/project development purposes and is not a substitute for real-world EV telemetry data.

🏋️ Model Training

The dataset is divided into training and testing datasets.

Total Samples : 5000
Training      : 4000
Testing       : 1000

Categorical road-type values are converted using One-Hot Encoding.

The processed data is then provided to the Gradient Boosting Regressor.

The trained model is saved as:

models/ev\\\\\\\_energy\\\\\\\_gbdt\\\\\\\_model.pkl

This saved model can be reused for making predictions without retraining every time.

📊 Model Performance

The model was evaluated using three standard regression metrics.

Mean Absolute Error (MAE)
MAE = 0.00931 kWh/km

MAE represents the average absolute difference between the actual and predicted energy consumption.

Root Mean Square Error (RMSE)
RMSE = 0.01179 kWh/km

RMSE gives more weight to larger prediction errors.

R² Score
R² = 0.96470

The R² value indicates how well the model explains the variation in the simulated target data.

Important: These performance values were obtained using the simulated dataset generated for this project. They should not be interpreted as real-world EV prediction accuracy.

🌐 Road Context Integration

The project uses GPS coordinates to obtain road-related information.

For each road segment, the system calculates:

Start latitude
Start longitude
End latitude
End longitude
Start elevation
End elevation
Segment distance
Road gradient
Road name
City

The elevation information is obtained using the Open-Meteo Elevation API.

Road information can be obtained using OpenStreetMap/Nominatim services.

⛰️ Road Gradient Calculation

Road gradient is calculated using the elevation difference and horizontal distance.

Gradient (%) =
(Elevation Difference / Horizontal Distance) × 100

If the elevation increases between the start and end points, the segment has a positive gradient.

If the elevation decreases, the segment has a negative gradient.

Road gradient is an important contextual feature for EV energy prediction.

🚦 Real-Time Traffic Integration

The project integrates the TomTom Traffic Flow API to obtain traffic information near a GPS coordinate.

The traffic API provides information such as:

Current speed
Free-flow speed
Traffic confidence
Road closure information

The project uses current speed and free-flow speed to calculate a traffic congestion proxy.

📐 Traffic Congestion Proxy

The project calculates traffic congestion using:

Traffic Proxy (%) =
(1 - Current Speed / Free Flow Speed) × 100

The value is limited to the range:

0% to 100%

Example:

Current Speed   = 37 km/h
Free Flow Speed = 44 km/h

Traffic Proxy ≈ 15.91%

A higher value indicates that the current speed is further below the free-flow speed.

The traffic proxy is a model input derived from traffic flow speeds. It is not a direct measurement of the number of vehicles on the road.

🚘 Vehicle Parameters

The system uses vehicle-related parameters such as:

Vehicle speed
Acceleration
Vehicle mass
Temperature

Vehicle telemetry can also include:

GPS coordinates
Timestamp
Battery voltage
Battery current
Battery power

The telemetry module is designed to simulate vehicle data for the project pipeline.

🛣️ Multi-Segment Prediction

The road is divided into multiple segments.

For every segment, the system performs:

GPS Coordinates
      ↓
Distance Calculation
      ↓
Elevation Retrieval
      ↓
Gradient Calculation
      ↓
Traffic Flow Retrieval
      ↓
Traffic Proxy Calculation
      ↓
ML Prediction
      ↓
Segment Energy Calculation

The energy required for a segment is calculated as:

Segment Energy (kWh) =
Predicted Energy (kWh/km) × Segment Distance (km)

The total trip energy is calculated by summing the energy requirements of all road segments.

📊 Sample Real-Time Prediction

An example multi-segment prediction generated by the system contains:

Segment	Current Speed	Free Flow	Traffic Proxy	Gradient	Predicted Energy
1	38 km/h	44 km/h	13.64%	1.95%	0.1502 kWh/km
2	38 km/h	44 km/h	13.64%	0.00%	0.1294 kWh/km
3	31 km/h	39 km/h	20.51%	0.65%	0.1518 kWh/km
4	58 km/h	58 km/h	0.00%	0.00%	0.1269 kWh/km
5	43 km/h	50 km/h	14.00%	-0.65%	0.1200 kWh/km

These values demonstrate how predicted energy changes with road gradient and traffic conditions.

📈 Data Analysis and Visualizations

The project generates multiple visualizations.

1. Actual vs Predicted Energy Consumption

Compares actual energy consumption values with values predicted by the GBDT model.

2. Feature Importance

Shows the relative importance of the features used by the trained GBDT model.

3. Energy Consumption Distribution

Shows the distribution of energy consumption values across the dataset.

4. Road Gradient vs Predicted Energy

Compares road gradient with predicted EV energy consumption.

5. Segment-wise Energy Consumption

Displays predicted energy consumption for each road segment.

6. Cumulative Energy Consumption

Shows how total predicted energy increases as the vehicle travels through successive road segments.

📁 Project Structure
EV\\\\\\\_Energy\\\\\\\_Prediction/
│
├── data/
│   └── ev\\\\\\\_highway\\\\\\\_dataset.csv
│
├── models/
│   └── ev\\\\\\\_energy\\\\\\\_gbdt\\\\\\\_model.pkl
│
├── results/
│   ├── actual\\\\\\\_vs\\\\\\\_predicted.png
│   ├── complete\\\\\\\_ev\\\\\\\_prediction.csv
│   ├── cumulative\\\\\\\_energy.png
│   ├── energy\\\\\\\_distribution.png
│   ├── feature\\\\\\\_importance.png
│   ├── gradient\\\\\\\_vs\\\\\\\_energy.png
│   ├── multi\\\\\\\_segment\\\\\\\_predictions.csv
│   ├── road\\\\\\\_energy\\\\\\\_predictions.csv
│   └── segment\\\\\\\_energy.png
│
├── src/
│   ├── data\\\\\\\_checker.py
│   ├── data\\\\\\\_generator.py
│   ├── ev\\\\\\\_prediction\\\\\\\_system.py
│   ├── map\\\\\\\_api.py
│   ├── model\\\\\\\_analysis.py
│   ├── model\\\\\\\_training.py
│   ├── multi\\\\\\\_segment\\\\\\\_prediction.py
│   ├── predict\\\\\\\_energy.py
│   ├── real\\\\\\\_road\\\\\\\_prediction.py
│   ├── road\\\\\\\_context.py
│   ├── road\\\\\\\_energy\\\\\\\_prediction.py
│   ├── traffic\\\\\\\_api.py
│   ├── vehicle\\\\\\\_telemetry.py
│   └── visualize\\\\\\\_route.py
│
├── .gitignore
└── README.md
🚀 How to Run the Project
1. Clone the Repository
git clone https://github.com/EswarSekuboyina1214/EV\\\\\\\_Energy\\\\\\\_Prediction.git
cd EV\\\\\\\_Energy\\\\\\\_Prediction
2. Install Required Libraries
pip install pandas numpy matplotlib seaborn scikit-learn requests joblib
3. Generate Dataset
python src/data\\\\\\\_generator.py
4. Check Dataset
python src/data\\\\\\\_checker.py
5. Train the GBDT Model
python src/model\\\\\\\_training.py
6. Analyze the Model
python src/model\\\\\\\_analysis.py
7. Run Energy Prediction
python src/predict\\\\\\\_energy.py
8. Run Real Road Prediction
python src/real\\\\\\\_road\\\\\\\_prediction.py
9. Run Multi-Segment Prediction
python src/multi\\\\\\\_segment\\\\\\\_prediction.py
10. Generate Visualizations
python src/visualize\\\\\\\_route.py
🔐 API Configuration

The traffic module requires a valid TomTom Traffic API key.

The API key should NOT be stored directly inside the source code or uploaded to GitHub.

Configure it as an environment variable.

For Windows PowerShell:

$env:TOMTOM\\\\\\\_API\\\\\\\_KEY="YOUR\\\\\\\_API\\\\\\\_KEY"

Then run:

python src/multi\\\\\\\_segment\\\\\\\_prediction.py

Never commit or publish the actual API key.

📌 Current Project Capabilities

The current implementation supports:

Synthetic EV highway dataset generation
GBDT model training
Model evaluation
GPS-based road context
Elevation retrieval
Distance calculation
Road gradient calculation
Real-time traffic flow retrieval
Traffic congestion proxy calculation
Multi-segment energy prediction
Segment-level energy estimation
Cumulative energy analysis
Model feature importance analysis
Visualization of prediction results
CSV result generation
🔮 Future Scope
Real EV Telemetry

Connect the system to actual EV telemetry sensors to obtain:

Speed
Acceleration
Battery voltage
Battery current
Battery state of charge
GPS position
Real-World Training Dataset

Replace simulated training data with real-world EV driving datasets collected from actual vehicles.

Advanced Traffic Prediction

Historical traffic data can be used to predict future traffic conditions instead of only using current traffic information.

Route-Level Energy Optimization

The system can be extended to compare multiple routes and estimate expected energy requirements.

EV Range Prediction

Battery State of Charge (SOC) can be combined with predicted energy consumption to estimate remaining driving range.

Real-Time Dashboard

A web-based dashboard can display:

Current vehicle location
Traffic conditions
Road gradient
Predicted energy consumption
Remaining battery range
Estimated energy for upcoming road segments
⚠️ Limitations

The current project is primarily a research and academic prototype.

The Machine Learning model is trained using simulated data, so its performance metrics do not represent validated real-world EV performance.

The traffic congestion value used by the model is a speed-based proxy derived from current and free-flow speeds.

Real-world performance would require:

Actual EV telemetry
Accurate road geometry
Larger real-world datasets
Battery and powertrain characteristics
Weather information
Real driving cycles
Extensive validation under different driving conditions
🎓 Academic Relevance

This project combines multiple areas of Electronics and Communication Engineering and Computer Science, including:

Machine Learning
Internet of Things
GPS and location-based systems
Sensor data processing
Data analytics
Embedded/vehicle telemetry
Cloud/API integration
Energy-aware transportation systems

It demonstrates how road and traffic information can be combined with Machine Learning to estimate EV energy requirements.


Project Domain

Machine Learning | IoT | EV Technology | Energy Prediction | Intelligent Transportation Systems

📜 License

This project is developed for academic and educational purposes.

⭐ Project Summary

EV Highway Energy Consumption Prediction Using Road and Traffic Context is a Machine Learning based system that estimates EV energy consumption by combining vehicle behavior, road gradient, GPS-based road information, and real-time traffic flow.

The project demonstrates an end-to-end pipeline from data generation and model training to road and traffic integration, segment-wise energy prediction, and visualization."# EV\\\\\\\_energy\\\\\\\_prediction\\\\\\\_project" 



