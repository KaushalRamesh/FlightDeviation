from train_model import predict_from_values


def predict_flight():
    try:
        airplane = input("Airplane ID : ").strip()
        source = input("Source : ").strip()
        destination = input("Destination : ").strip()
        speed = float(input("Speed : "))
        traffic_density = int(input("Traffic Density (1-10) : "))
        airspace_congestion = int(input("Airspace Congestion (1-10) : "))
        weather_condition = input("Weather Condition (clear/cloudy/rainy/stormy) : ").strip().lower()
        altitude = float(input("Altitude (ft) : "))

        result = predict_from_values(
            airplane,
            source,
            destination,
            speed,
            traffic_density,
            airspace_congestion,
            weather_condition,
            altitude,
        )
        return result["prediction"]
    except FileNotFoundError:
        print("Model artifacts are missing. Please train the model first (Option 1).")
        return None