from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def add_smoker_bmi(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    smoker_num = (
        df["smoker"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1.0, "no": 0.0, "true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0})
    )
    df["smoker_x_bmi"] = smoker_num * df["bmi"].astype(float)
    return df


def add_smoker_bmi_and_age2(df: pd.DataFrame) -> pd.DataFrame:
    df = add_smoker_bmi(df)
    df["age_sq"] = df["age"] ** 2
    return df


def build_regression_pipeline(fe_func=None, extra_numeric_cols=None, regressor=None):
    if regressor is None:
        regressor = LinearRegression()

    extra_numeric_cols = extra_numeric_cols or []
    numeric_cols = ["age", "bmi", "children"] + extra_numeric_cols
    categorical_cols = ["sex", "region"]
    bool_cols = ["smoker"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
        ]
    )

    bool_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
            ("bool", bool_transformer, bool_cols),
        ],
        remainder="drop",
    )

    steps = []
    if fe_func is not None:
        steps.append(("feature_engineering", FunctionTransformer(fe_func, validate=False)))
    steps.append(("preprocessor", preprocessor))
    steps.append(("regressor", regressor))

    return Pipeline(steps=steps)


def main():
    
    data_path = Path("../data/data.csv")
    df = pd.read_csv(data_path, sep=";")

    X = df.drop(columns=["charges"])
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_experiment("medical_charges_experiments")

    experiments_config = [
        {
            "run_name": "LinReg_baseline",
            "model_name": "LinearRegression",
            "alpha": None,
            "fe_func": None,
            "extra_numeric_cols": [],
            "regressor": LinearRegression(),
        },
        {
            "run_name": "LinReg_FE_smoker_bmi_age2",
            "model_name": "LinearRegression",
            "alpha": None,
            "fe_func": add_smoker_bmi_and_age2,
            "extra_numeric_cols": ["smoker_x_bmi", "age_sq"],
            "regressor": LinearRegression(),
        },
        {
            "run_name": "Ridge_FE_alpha1",
            "model_name": "Ridge",
            "alpha": 1.0,
            "fe_func": add_smoker_bmi_and_age2,
            "extra_numeric_cols": ["smoker_x_bmi", "age_sq"],
            "regressor": Ridge(alpha=1.0),
        },
        {
            "run_name": "Lasso_FE_alpha1",
            "model_name": "Lasso",
            "alpha": 1.0,
            "fe_func": add_smoker_bmi_and_age2,
            "extra_numeric_cols": ["smoker_x_bmi", "age_sq"],
            "regressor": Lasso(alpha=1.0, max_iter=10000),
        },
    ]

    summary = []

    for cfg in experiments_config:
        pipe = build_regression_pipeline(
            fe_func=cfg["fe_func"],
            extra_numeric_cols=cfg["extra_numeric_cols"],
            regressor=cfg["regressor"],
        )

        with mlflow.start_run(run_name=cfg["run_name"]):
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = root_mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            mlflow.log_param("model", cfg["model_name"])
            mlflow.log_param("alpha", cfg["alpha"])
            mlflow.log_param(
                "feature_engineering",
                cfg["fe_func"].__name__ if cfg["fe_func"] else "none",
            )

            mlflow.log_metric("test_mae", mae)
            mlflow.log_metric("test_rmse", rmse)
            mlflow.log_metric("test_r2", r2)

            model_info = mlflow.sklearn.log_model(
                sk_model=pipe,
                name="charges_pipeline",
                input_example=X_test.head(2),
                skops_trusted_types=["numpy.dtype", "__main__.add_smoker_bmi_and_age2"],
            )

            summary.append({
                "Run": cfg["run_name"],
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
                "R²": round(r2, 4),
                "Model URI": model_info.model_uri,
            })

    print("\n--- Résumé des runs MLflow ---")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()