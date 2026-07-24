from pathlib import Path

import pandas as pd

from analysis import run_analysis
from predict import predict_flight
from train_model import MODEL_PATH, train

DATA_PATH = Path(__file__).resolve().parent / "flights.csv"
flight1_result = None
flight2_result = None


def load_flight_data():
    return pd.read_csv(DATA_PATH)


def aggregate_flight_data(data):
    summary = (
        data.groupby("weather_condition")
        .agg(
            flights=("airplane_id", "count"),
            deviations=("route_deviation", lambda s: (s == "Yes").sum()),
            avg_speed=("speed", "mean"),
            avg_congestion=("airspace_congestion", "mean"),
        )
        .reset_index()
    )
    summary["deviation_rate"] = summary["deviations"] / summary["flights"]
    return summary


def show_data_summary():
    data = load_flight_data()
    summary = aggregate_flight_data(data)
    print("\n========== Dataset Summary ==========")
    print(summary.to_string(index=False))
    print("\nLatest timestamps in dataset:")
    print(data[["timestamp", "airplane_id", "source", "destination"]].tail(5).to_string(index=False))


def show_menu():
    print("\n========== Airway Route Deviation Prediction ==========")
    print("1. Train Model")
    print("2. Input Flight Details")
    print("3. Prediction")
    print("4. Data Summary / Analysis")
    print("5. Exit")


while True:
    show_menu()
    choice = input("Enter your choice: ").strip()

    if choice == "1":
        print("\nTraining Model...\n")
        summary = train()
        print(f"Model trained successfully on {summary['rows']} rows.")
        print(f"Artifacts saved to {MODEL_PATH}")

    elif choice == "2":
        print("\n------ Flight 1 ------")
        flight1_result = predict_flight()

        print("\n------ Flight 2 ------")
        flight2_result = predict_flight()

        print("\nPredictions completed successfully!")

    elif choice == "3":
        if flight1_result is None or flight2_result is None:
            print("\nPlease enter flight details first (Option 2).")
            continue
        run_analysis(flight1_result, flight2_result)

    elif choice == "4":
        show_data_summary()

    elif choice == "5":
        print("\nThank you for using the system!")
        break

    else:
        print("\nInvalid Choice! Please try again.")