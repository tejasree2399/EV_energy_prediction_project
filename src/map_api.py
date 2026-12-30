import requests
import math


# ============================================================
# API CONFIGURATION
# ============================================================

OPEN_METEO_ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"

USER_AGENT = "EV-Energy-Prediction/1.0 (student project)"


# ============================================================
# GET ELEVATION
# ============================================================

def get_elevation(latitude, longitude):

    params = {
        "latitude": latitude,
        "longitude": longitude
    }

    response = requests.get(
        OPEN_METEO_ELEVATION_URL,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    return float(data["elevation"][0])


# ============================================================
# REVERSE GEOCODING
# GPS COORDINATES -> ROAD / LOCATION
# ============================================================

def reverse_geocode(latitude, longitude):

    headers = {
        "User-Agent": USER_AGENT
    }

    params = {
        "lat": latitude,
        "lon": longitude,
        "format": "jsonv2",
        "addressdetails": 1,
        "zoom": 18
    }

    response = requests.get(
        NOMINATIM_REVERSE_URL,
        params=params,
        headers=headers,
        timeout=10
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# HAVERSINE DISTANCE
# ============================================================

def calculate_distance(lat1, lon1, lat2, lon2):
    """
    Calculate distance between two GPS coordinates.

    Returns:
        Distance in meters
    """

    earth_radius = 6371000

    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)

    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_lat / 2) ** 2
        +
        math.cos(lat1_rad)
        * math.cos(lat2_rad)
        * math.sin(delta_lon / 2) ** 2
    )

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )

    distance = earth_radius * c

    return distance


# ============================================================
# CALCULATE ROAD GRADIENT
# ============================================================

def calculate_gradient(lat1, lon1, lat2, lon2):
    """
    Calculate road gradient using elevation difference.
    """

    # Get elevations
    elevation1 = get_elevation(
        lat1,
        lon1
    )

    elevation2 = get_elevation(
        lat2,
        lon2
    )

    # Calculate horizontal distance
    horizontal_distance = calculate_distance(
        lat1,
        lon1,
        lat2,
        lon2
    )

    # Avoid division by zero
    if horizontal_distance == 0:

        return (
            0.0,
            elevation1,
            elevation2
        )

    # Elevation difference
    elevation_difference = (
        elevation2 - elevation1
    )

    # Gradient percentage
    gradient_percent = (
        elevation_difference
        / horizontal_distance
    ) * 100

    return (
        gradient_percent,
        elevation1,
        elevation2
    )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       ROAD GRADIENT TEST")
    print("====================================")

    # Test GPS Point 1
    lat1 = 16.5000
    lon1 = 80.6500

    # Test GPS Point 2
    lat2 = 16.5010
    lon2 = 80.6510

    print("\nPoint 1:")
    print(f"Latitude  : {lat1}")
    print(f"Longitude : {lon1}")

    print("\nPoint 2:")
    print(f"Latitude  : {lat2}")
    print(f"Longitude : {lon2}")

    print("\nFetching elevation data...")

    # Calculate gradient
    gradient, elevation1, elevation2 = calculate_gradient(
        lat1,
        lon1,
        lat2,
        lon2
    )

    # Calculate distance
    distance = calculate_distance(
        lat1,
        lon1,
        lat2,
        lon2
    )

    print("\n------------------------------------")

    print(
        f"Elevation at Point 1 : "
        f"{elevation1:.2f} m"
    )

    print(
        f"Elevation at Point 2 : "
        f"{elevation2:.2f} m"
    )

    print(
        f"Distance              : "
        f"{distance:.2f} m"
    )

    print(
        f"Elevation Difference  : "
        f"{elevation2 - elevation1:.2f} m"
    )

    print(
        f"Gradient              : "
        f"{gradient:.2f} %"
    )

    print("------------------------------------")

    # Reverse geocoding test
    print("\nFetching road information...")

    location_data = reverse_geocode(
        lat1,
        lon1
    )

    print("\nRoad Information:")

    print(
        location_data.get(
            "display_name",
            "Not available"
        )
    )

    address = location_data.get(
        "address",
        {}
    )

    print("\nRoad Name:")

    print(
        address.get(
            "road",
            "Not available"
        )
    )

    print("\n====================================")
    print("   ROAD GRADIENT TEST COMPLETE")
    print("====================================")

    print("\nData Sources:")
    print("- Elevation: Open-Meteo / Copernicus DEM")
    print("- Road: OpenStreetMap / Nominatim")