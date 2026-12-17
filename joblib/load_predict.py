from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


def add_smoker_bmi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add an interaction feature between smoking status and BMI.
    """

    df = df.copy()  # Avoid mutating the caller's DataFrame in place
    df["smoker_x_bmi"] = df["smoker"].astype(float) * df["bmi"]
    return df


def add_smoker_bmi_and_age2(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the smoker-by-BMI interaction term and a squared age feature.
    """

    df = add_smoker_bmi(df)
    df["age_sq"] = df["age"] ** 2  # Capture non-linear age effects on medical charges
    return df


def load_pipeline(path: str | Path = "models/medical_charges_pipeline.joblib") -> Pipeline:
    """
    Load a serialized scikit-learn pipeline from disk.
    """

    model_path: Path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return joblib.load(model_path)


def predict_charges(
    new_data: pd.DataFrame,
    model_path: str | Path = "models/medical_charges_pipeline.joblib",
) -> pd.Series:
    """
    Run inference on new records and return predicted medical charges.
    """

    pipeline: Pipeline = load_pipeline(model_path)
    preds = pipeline.predict(new_data)
    
    # Preserve input index alignment so predictions map cleanly back to new_data
    return pd.Series(preds, index=new_data.index, name="predicted_charges")


if __name__ == "__main__":
    # Sample input records covering low-risk and high-risk profiles
    sample_data: pd.DataFrame = pd.DataFrame(
        {
            "age": [25, 52],
            "bmi": [22.4, 34.8],
            "children": [0, 2],
            "sex": ["female", "male"],
            "region": ["southwest", "southeast"],
            "smoker": [False, True],
        }
    )

    predictions: pd.Series = predict_charges(sample_data)
    output: pd.DataFrame = sample_data.assign(predicted_charges=predictions.round(2))
    print(output.to_string(index=False))