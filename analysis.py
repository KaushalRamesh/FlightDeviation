from predict import predict_flight


def run_analysis(result1=None, result2=None):
    if result1 is None or result2 is None:
        print("\nPlease enter flight details first (Option 2).")
        return

    print("\n========== Analysis ==========")
    print("Flight 1 :", result1)
    print("Flight 2 :", result2)

    if result1 == "Yes" and result2 == "Yes":
        print("\nBoth flights are likely to deviate.")
    elif result1 == "Yes":
        print("\nFlight 1 has higher deviation risk.")
    elif result2 == "Yes":
        print("\nFlight 2 has higher deviation risk.")
    else:
        print("\nBoth flights are expected to follow their planned route.")


if __name__ == "__main__":
    print("\n------ Flight 1 ------")
    first_result = predict_flight()

    print("\n------ Flight 2 ------")
    second_result = predict_flight()

    run_analysis(first_result, second_result)