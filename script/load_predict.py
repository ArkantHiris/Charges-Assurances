from pathlib import Path
import joblib
import pandas as pd


def add_smoker_bmi(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["smoker_x_bmi"] = df["smoker"].astype(float) * df["bmi"]
    return df


def add_smoker_bmi_and_age2(df: pd.DataFrame) -> pd.DataFrame:
    df = add_smoker_bmi(df)
    df["age_sq"] = df["age"] ** 2
    return df


def load_pipeline(path: str | Path = "models/medical_charges_pipeline.joblib"):
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")
    return joblib.load(model_path)


def predict_charges(new_data: pd.DataFrame, model_path: str | Path = "models/medical_charges_pipeline.joblib") -> pd.Series:
    pipeline = load_pipeline(model_path)
    preds = pipeline.predict(new_data)
    return pd.Series(preds, index=new_data.index, name="predicted_charges")


if __name__ == "__main__":
    sample_data = pd.DataFrame(
        {
            "age": [25, 52],
            "bmi": [22.4, 34.8],
            "children": [0, 2],
            "sex": ["female", "male"],
            "region": ["southwest", "southeast"],
            "smoker": [False, True],
        }
    )

    predictions = predict_charges(sample_data)
    output = sample_data.assign(predicted_charges=predictions.round(2))
    print(output.to_string(index=False))