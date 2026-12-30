from map_api import (
    get_elevation,
    calculate_distance,
    calculate_gradient,
    reverse_geocode
)


def get_road_context(
    start_lat,
    start_lon,
    end_lat,
    end_lon
):
    """
    Generate road context for one road segment.
    """

    # Calculate gradient and elevations
    gradient, elevation_start, elevation_end = calculate_gradient(
        start_lat,
        start_lon,
        end_lat,
        end_lon
    )

    # Calculate distance
    distance = calculate_distance(
        start_lat,
        start_lon,
        end_lat,
        end_lon
    )

    # Get road information from OpenStreetMap
    location_data = reverse_geocode(
        start_lat,
        start_lon
    )

    address = location_data.get("address", {})

    road_name = address.get(
        "road",
        "Unknown Road"
    )

    city = address.get(
        "city",
        address.get(
            "town",
            address.get(
                "village",
                "Unknown"
            )
        )
    )

    return {
        "start_latitude": start_lat,
        "start_longitude": start_lon,
        "end_latitude": end_lat,
        "end_longitude": end_lon,
        "road_name": road_name,
        "city": city,
        "start_elevation_m": elevation_start,
        "end_elevation_m": elevation_end,
        "distance_m": distance,
        "gradient_percent": gradient
    }


if __name__ == "__main__":

    print("\n========================================")
    print("        ROAD CONTEXT TEST")
    print("========================================")

    # Test road segment
    start_lat = 16.5000
    start_lon = 80.6500

    end_lat = 16.5010
    end_lon = 80.6510

    print("\nFetching real road context...")

    context = get_road_context(
        start_lat,
        start_lon,
        end_lat,
        end_lon
    )

    print("\n----------------------------------------")
    print("ROAD CONTEXT")
    print("----------------------------------------")

    print(f"Road Name          : {context['road_name']}")
    print(f"City               : {context['city']}")
    print(f"Start Latitude     : {context['start_latitude']}")
    print(f"Start Longitude    : {context['start_longitude']}")
    print(f"End Latitude       : {context['end_latitude']}")
    print(f"End Longitude      : {context['end_longitude']}")
    print(f"Start Elevation    : {context['start_elevation_m']:.2f} m")
    print(f"End Elevation      : {context['end_elevation_m']:.2f} m")
    print(f"Distance           : {context['distance_m']:.2f} m")
    print(f"Gradient           : {context['gradient_percent']:.2f} %")

    print("----------------------------------------")

    print("\n========================================")
    print("     ROAD CONTEXT TEST COMPLETE")
    print("========================================")