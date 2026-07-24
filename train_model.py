import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).resolve().parent / "flights.csv"
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
ENCODER_PATH = Path(__file__).resolve().parent / "encoder.pkl"


def normalize_weather_condition(value):
    weather_map = {
        "clear": "clear",
        "cloudy": "cloudy",
        "rainy": "rainy",
        "stormy": "stormy",
        "moderate": "cloudy",
        "mild": "clear",
        "foggy": "cloudy",
        "windy": "cloudy",
        "heavy rain": "rainy",
        "heavy storm": "stormy",
    }
    return weather_map.get(str(value).strip().lower(), "cloudy")


def train():
    data = pd.read_csv(DATA_PATH)

    if data.empty:
        raise ValueError("Training data is empty.")

    encoders = {}
    for column in ["airplane_id", "source", "destination"]:
        le = LabelEncoder()
        data[column] = le.fit_transform(data[column])
        encoders[column] = le

    data["weather_condition"] = data["weather_condition"].apply(normalize_weather_condition)
    weather_encoder = LabelEncoder()
    data["weather_condition"] = weather_encoder.fit_transform(data["weather_condition"])

    output_encoder = LabelEncoder()
    data["route_deviation"] = output_encoder.fit_transform(data["route_deviation"])

    X = data[
        [
            "airplane_id",
            "source",
            "destination",
            "speed",
            "traffic_density",
            "airspace_congestion",
            "weather_condition",
            "altitude",
        ]
    ]
    y = data["route_deviation"]

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    with ENCODER_PATH.open("wb") as encoder_file:
        pickle.dump((encoders, weather_encoder, output_encoder), encoder_file)

    return {"rows": int(len(data)), "model_path": str(MODEL_PATH)}


def load_artifacts():
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)

    with ENCODER_PATH.open("rb") as encoder_file:
        encoders, weather_encoder, output_encoder = pickle.load(encoder_file)

    return model, encoders, weather_encoder, output_encoder


def predict_from_values(airplane_id, source, destination, speed, traffic_density, airspace_congestion, weather_condition, altitude):
    model, encoders, weather_encoder, output_encoder = load_artifacts()

    airplane_code = encoders["airplane_id"].transform([airplane_id])[0]
    source_code = encoders["source"].transform([source])[0]
    destination_code = encoders["destination"].transform([destination])[0]
    normalized_weather = normalize_weather_condition(weather_condition)
    weather_code = weather_encoder.transform([normalized_weather])[0]

    sample = pd.DataFrame(
        [[airplane_code, source_code, destination_code, speed, traffic_density, airspace_congestion, weather_code, altitude]],
        columns=[
            "airplane_id",
            "source",
            "destination",
            "speed",
            "traffic_density",
            "airspace_congestion",
            "weather_condition",
            "altitude",
        ],
    )

    prediction = model.predict(sample)[0]
    return {"prediction": output_encoder.inverse_transform([prediction])[0]}


def main():
    summary = train()
    print(f"Model trained successfully on {summary['rows']} rows.")


if __name__ == "__main__":
    main()