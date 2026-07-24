import shutil
import tempfile
from pathlib import Path

import train_model


def test_train_creates_model_artifacts_and_predicts():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        source_csv = Path(train_model.__file__).resolve().parent / "flights.csv"
        shutil.copy2(source_csv, tmp_path / "flights.csv")

        train_model.DATA_PATH = tmp_path / "flights.csv"
        train_model.MODEL_PATH = tmp_path / "model.pkl"
        train_model.ENCODER_PATH = tmp_path / "encoder.pkl"

        summary = train_model.train()
        assert summary["rows"] > 0
        assert train_model.MODEL_PATH.exists()
        assert train_model.ENCODER_PATH.exists()

        model, encoders, weather_encoder, output_encoder = train_model.load_artifacts()
        assert model is not None
        assert encoders["airplane_id"].classes_.tolist()
        assert weather_encoder.classes_.tolist()

        outcome = train_model.predict_from_values(
            "UK210",
            "CCU",
            "GOI",
            846.3,
            7,
            3,
            "moderate",
            6,
        )
        assert outcome["prediction"] in {"Yes", "No"}
