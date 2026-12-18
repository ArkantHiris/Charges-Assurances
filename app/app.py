from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
import streamlit as st

st.set_page_config(page_title="Insurance - EDA & Prédiction", layout="wide")
st.title("Frais médicaux — Exploration & Prédiction")

# Resolve paths relative to the app directory so execution works from any working directory
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_PATH = PROJECT_DIR / "data" / "data.csv"


def _normalize_smoker(series: pd.Series) -> pd.Series:
  """Normalize smoker values (0/1, yes/no, or booleans) into a boolean Series."""
  if pd.api.types.is_bool_dtype(series):
    return series
  if pd.api.types.is_numeric_dtype(series):
    return series.astype(float) > 0
  cleaned = series.astype(str).str.strip().str.lower()
  mapped = cleaned.map({
      "yes": True,
      "no": False,
      "true": True,
      "false": False,
      "1": True,
      "0": False,
  })
  return mapped.fillna(False).astype(bool)


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
  """Load and clean the insurance dataset from a semicolon-separated CSV."""
  df = pd.read_csv(path, sep=";")
  df.columns = df.columns.str.strip().str.lower()
  # Drop leftover index columns if present in the CSV
  unnamed_cols = [c for c in df.columns if c.startswith("unnamed:")]
  if unnamed_cols:
    df = df.drop(columns=unnamed_cols)
  if "smoker" in df.columns:
    df["smoker"] = _normalize_smoker(df["smoker"])
  return df


def add_features_ridge(df_in: pd.DataFrame) -> pd.DataFrame:
  """Add the smoker * bmi interaction term and squared age feature."""
  out = df_in.copy()
  smoker_num = _normalize_smoker(out["smoker"]).astype(float)
  out["smoker_x_bmi"] = smoker_num * out["bmi"].astype(float)
  out["age_sq"] = out["age"].astype(float) ** 2
  out["smoker"] = smoker_num.astype(int)
  return out


@st.cache_resource
def train_ridge_model(df: pd.DataFrame):
  """Train a Ridge pipeline with engineered features and evaluate on a test split."""
  required_cols = {"age", "bmi", "children", "smoker", "charges"}
  if not required_cols.issubset(df.columns):
    return None, None

  X = df.drop(columns=["charges"])
  y = df["charges"].astype(float)

  # Stratify split by smoker status to preserve class proportions across train and test
  stratify_col = df["smoker"] if "smoker" in df.columns else None
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=stratify_col
  )

  num_cols = [
      c for c in ["age", "bmi", "children", "smoker_x_bmi", "age_sq"] if True
  ]
  cat_cols = ["smoker"] + [c for c in ["sex", "region"] if c in X_train.columns]

  preprocess = ColumnTransformer(
      transformers=[
          (
              "num",
              Pipeline([
                  ("imputer", SimpleImputer(strategy="median")),
                  ("scaler", StandardScaler()),
              ]),
              num_cols,
          ),
          (
              "cat",
              Pipeline([
                  ("imputer", SimpleImputer(strategy="most_frequent")),
                  (
                      "onehot",
                      OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                  ),
              ]),
              cat_cols,
          ),
      ]
  )

  # Bundle feature engineering, preprocessing, and Ridge regression into one pipeline
  model = Pipeline([
      ("fe", FunctionTransformer(add_features_ridge, validate=False)),
      ("prep", preprocess),
      ("reg", Ridge(alpha=10.0)),
  ])

  model.fit(X_train, y_train)
  y_pred_test = model.predict(X_test)

  metrics = {
      "rmse": float(root_mean_squared_error(y_test, y_pred_test)),
      "mae": float(mean_absolute_error(y_test, y_pred_test)),
      "r2": float(r2_score(y_test, y_pred_test)),
  }
  return model, metrics


if not DATA_PATH.exists():
  st.error(f"Fichier introuvable : {DATA_PATH}")
  st.stop()

df = load_data(DATA_PATH)
ridge_model, ridge_metrics = train_ridge_model(df)

tab_eda, tab_pred = st.tabs(["📊 Exploration (EDA)", "🧮 Prédiction"])

# ==============================================================================
# TAB 1: EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
with tab_eda:
  st.subheader("Exploration des frais médicaux")
  colonnes = list(df.columns)
  index_y_defaut = (
      colonnes.index("charges") if "charges" in colonnes else len(colonnes) - 1
  )

  with st.form("form_axes_graphique"):
    st.markdown("#### Choisir les axes du graphique")
    col_x, col_y = st.columns(2)

    with col_x:
      x_col = st.selectbox("Abscisse (axe X)", options=colonnes, index=0)

    with col_y:
      y_col = st.selectbox(
          "Ordonnée (axe Y)", options=colonnes, index=index_y_defaut
      )

    utiliser_smoker = st.checkbox(
        "Colorer / grouper par 'smoker'",
        value="smoker" in df.columns,
    )

    submitted = st.form_submit_button("Tracer le graphique")

  # Persist selected axes across reruns
  if submitted or "x_col" not in st.session_state:
    st.session_state["x_col"] = x_col
    st.session_state["y_col"] = y_col
    st.session_state["utiliser_smoker"] = utiliser_smoker

  x_sel = st.session_state["x_col"]
  y_sel = st.session_state["y_col"]
  # Avoid grouping by smoker when smoker is already on X or Y
  smoker_actif = (
      st.session_state["utiliser_smoker"]
      and "smoker" in df.columns
      and x_sel != "smoker"
      and y_sel != "smoker"
  )

  fig, ax = plt.subplots(figsize=(8, 4.5))
  x_num = pd.api.types.is_numeric_dtype(df[x_sel])
  y_num = pd.api.types.is_numeric_dtype(df[y_sel])

  # Choose plot type based on whether X and Y are numeric or categorical
  if x_num and y_num:
    sns.scatterplot(
        data=df,
        x=x_sel,
        y=y_sel,
        hue="smoker" if smoker_actif else None,
        palette="Set2",
        alpha=0.7,
        ax=ax,
    )
  elif not x_num and y_num:
    sns.boxplot(
        data=df,
        x=x_sel,
        y=y_sel,
        hue="smoker" if smoker_actif else None,
        palette="Set2",
        ax=ax,
    )
  elif x_num and not y_num:
    sns.boxplot(
        data=df,
        x=y_sel,
        y=x_sel,
        hue="smoker" if smoker_actif else None,
        palette="Set2",
        ax=ax,
    )
  else:
    ct = pd.crosstab(df[x_sel], df[y_sel])
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=ax)

  ax.set_title(f"{y_sel} en fonction de {x_sel}")
  plt.tight_layout()
  st.pyplot(fig)

# ==============================================================================
# TAB 2: PREDICTION MINI-APP
# ==============================================================================
with tab_pred:
  st.subheader("Estimation des charges médicales (Modèle Ridge)")

  if ridge_model is None or ridge_metrics is None:
    st.warning(
        "Le modèle ne peut pas être entraîné : vérifiez la présence des"
        " colonnes `age`, `bmi`, `children`, `smoker` et `charges`."
    )
    st.stop()

  sex_options = (
      sorted(df["sex"].dropna().astype(str).unique().tolist())
      if "sex" in df.columns
      else ["female", "male"]
  )
  region_options = (
      sorted(df["region"].dropna().astype(str).unique().tolist())
      if "region" in df.columns
      else ["northeast", "northwest", "southeast", "southwest"]
  )

  with st.form("form_prediction"):
    st.markdown("#### Renseignez le profil")
    c1, c2, c3 = st.columns(3)

    with c1:
      age_val = st.number_input("Âge", min_value=18, max_value=100, value=35, step=1)
      bmi_val = st.number_input(
          "IMC (BMI)", min_value=10.0, max_value=65.0, value=28.5, step=0.1
      )

    with c2:
      children_val = st.number_input(
          "Nombre d'enfants", min_value=0, max_value=10, value=1, step=1
      )
      smoker_val = st.selectbox(
          "Fumeur (`smoker`)", options=[False, True], format_func=lambda v: "Oui" if v else "Non"
      )

    with c3:
      sex_val = st.selectbox("Sexe (`sex`)", options=sex_options)
      region_val = st.selectbox("Région (`region`)", options=region_options)

    predict_submitted = st.form_submit_button("Estimer les charges")

  # Store latest submitted profile so predictions remain visible across UI interactions
  if predict_submitted or "last_user_input" not in st.session_state:
    user_row = {
        "age": age_val,
        "bmi": bmi_val,
        "children": children_val,
        "smoker": smoker_val,
    }
    if "sex" in df.columns:
      user_row["sex"] = sex_val
    if "region" in df.columns:
      user_row["region"] = region_val
    st.session_state["last_user_input"] = user_row

  input_df = pd.DataFrame([st.session_state["last_user_input"]])
  engineered_df = add_features_ridge(input_df)

  est_charges = float(ridge_model.predict(input_df)[0])
  rmse_val = ridge_metrics["rmse"]
  # Clamp lower bound at 0 since medical charges cannot be negative
  borne_basse = max(0.0, est_charges - rmse_val)
  borne_haute = est_charges + rmse_val

  # Display point estimate and approximate +/- RMSE band
  m1, m2, m3 = st.columns(3)
  m1.metric("Estimation des charges", f"{est_charges:,.0f} €")
  m2.metric("Intervalle approximatif (± RMSE)", f"{borne_basse:,.0f} € – {borne_haute:,.0f} €")
  m3.metric("RMSE du modèle (test)", f"± {rmse_val:,.0f} €")

  st.caption(
      f"Indicateurs globaux du modèle Ridge sur le jeu de test : "
      f"R² = {ridge_metrics['r2']:.3f} | MAE = {ridge_metrics['mae']:,.0f} € | RMSE = {rmse_val:,.0f} €."
  )