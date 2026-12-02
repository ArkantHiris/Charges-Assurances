from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="EDA - Insurance", layout="wide")
st.title("Exploration des frais médicaux")

# Set up a consistent path, regardless of where the executable file is located
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_PATH = PROJECT_DIR / "data" / "data.csv" 

# Function to load data
@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
  df = pd.read_csv(path, sep=";")
  df.columns = df.columns.str.strip().str.lower()
  return df

# Error handler
if not DATA_PATH.exists():
  st.error(f"Fichier introuvable : {DATA_PATH}")
  st.stop()

# Load data
df = load_data(DATA_PATH)

# List columns
colonnes = list(df.columns)
# Sets charges as the default ordinate
index_y_defaut = colonnes.index("charges") if "charges" in colonnes else len(colonnes) - 1

# Create a form with this id
with st.form("form_axes_graphique"):
  st.subheader("Choisir les axes du graphique")
  col_x, col_y = st.columns(2)

  # Dropdown abciss
  with col_x:
    x_col = st.selectbox("Abscisse (axe X)", options=colonnes, index=0)

  # Dropdown ordinate
  with col_y:
    y_col = st.selectbox("Ordonnée (axe Y)", options=colonnes, index=index_y_defaut)

  # Checkbox smoker
  utiliser_smoker = st.checkbox(
      "Colorer / grouper par 'smoker'",
      value="smoker" in df.columns,
  )

  # Create the submit button
  submitted = st.form_submit_button("Tracer le graphique")

# Initiate the graph at the loading of the page
if submitted or "x_col" not in st.session_state:
  st.session_state["x_col"] = x_col
  st.session_state["y_col"] = y_col
  st.session_state["utiliser_smoker"] = utiliser_smoker

# Get the last configuration saved
x_sel = st.session_state["x_col"]
y_sel = st.session_state["y_col"]
smoker_actif = (
    st.session_state["utiliser_smoker"]
    and "smoker" in df.columns
    and x_sel != "smoker"
    and y_sel != "smoker"
)

fig, ax = plt.subplots(figsize=(8, 4.5))

# check the type value of x and y
x_num = pd.api.types.is_numeric_dtype(df[x_sel])
y_num = pd.api.types.is_numeric_dtype(df[y_sel])

# if both are int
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

# if only one is int
elif not x_num and y_num:
  sns.boxplot(
      data=df,
      x=x_sel,
      y=y_sel,
      hue="smoker" if smoker_actif else None,
      palette="Set2",
      ax=ax,
  )
# if the other only is an int
elif x_num and not y_num:
  sns.boxplot(
      data=df,
      x=y_sel,
      y=x_sel,
      hue="smoker" if smoker_actif else None,
      palette="Set2",
      ax=ax,
  )
# if both are not int
else:
  ct = pd.crosstab(df[x_sel], df[y_sel])
  sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=ax)

# add title
ax.set_title(f"{y_sel} en fonction de {x_sel}")

# draw the layout
plt.tight_layout()
st.pyplot(fig)