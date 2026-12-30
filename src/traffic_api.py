import os
import requests


# ============================================================
# TOMTOM TRAFFIC API
# ============================================================

TOMTOM_TRAFFIC_URL = (
    "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
)


def get_traffic_data(latitude, longitude):
    """
    Get real-time traffic flow information
    for the road segment near a GPS coordinate.
    """

    api_key = os.getenv("TOMTOM_API_KEY")

    if not api_key:
        raise ValueError(
            "TOMTOM_API_KEY is not set. "
            "Please configure your TomTom API key first."
        )

    params = {
        "key": api_key,
        "point": f"{latitude},{longitude}"
    }

    response = requests.get(
        TOMTOM_TRAFFIC_URL,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("       TRAFFIC API TEST")
    print("========================================")

    # Test GPS coordinate
    latitude = 16.5000
    longitude = 80.6500

    print("\nGPS Coordinate:")
    print(f"Latitude  : {latitude}")
    print(f"Longitude : {longitude}")

    print("\nFetching real-time traffic data...")

    traffic = get_traffic_data(
        latitude,
        longitude
    )

    flow = traffic.get(
        "flowSegmentData",
        {}
    )

    current_speed = flow.get(
        "currentSpeed",
        "Not available"
    )

    free_flow_speed = flow.get(
        "freeFlowSpeed",
        "Not available"
    )

    confidence = flow.get(
        "confidence",
        "Not available"
    )

    print("\n----------------------------------------")
    print("TRAFFIC INFORMATION")
    print("----------------------------------------")

    print(
        f"Current Speed     : {current_speed} km/h"
    )

    print(
        f"Free Flow Speed   : {free_flow_speed} km/h"
    )

    print(
        f"Confidence        : {confidence}"
    )

    print("----------------------------------------")

    print("\nTRAFFIC API TEST COMPLETED!")