# Charges-Assurances
Prédiction des charges assurances

## Contributeurs
+ Benoît Michaux
+ Jocelyne Minard
+ Oussama Hammad

## Arborescence :
```text
Charges-Assurances/
├── README.md
├── requirements.txt
├── .gitignore
├── app/
│   └── streamlit_app.py
├── data/
│   └── data.csv
├── docs/
│   ├── glossary.md
│   ├── ModèleBaseline_Semaine2.pdf
│   └── PrédictionDesChargesAssurances_Semaine1.pdf
├── joblib/
│   └── load_predict.py
├── mlflow/
│   └── mlflow_script.py
├── models/
│   └── medical_charges_pipeline.joblib
├── notebooks/
│   ├── 001_analysis.ipynb          # Notebook week 1
│   ├── 002_data_preparation.ipynb  # Notebook week 2
│   ├── 003_pipeline.ipynb          # Notebook week 3
│   └── draft.ipynb                 # Draft notebook
├── reports/
│   └── report.html
└── src/
    └── __init__.py
```


## Installation
```pip install -r requirements.txt```

## To run the streamlit app :
```streamlit run app/app.py```


## To run the mlflow app :
```
cd mlflow
python mlflow_script.py
``` 
Resume of run 
| Run | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| LinReg_baseline | 4181.19 | 5796.28 | 0.7836 |
| LinReg_FE_smoker_bmi_age2 | 2755.47 | 4537.67 | 0.8674 |
| Ridge_FE_alpha1 | 2770.35 | 4525.36 | 0.8681 |
| Lasso_FE_alpha1 | 2756.11 | 4536.70 | 0.8674 |

Then 
``` mlflow ui```
and open [localhost](http://127.0.0.1:5000) 

## Pipeline 
![Pipeline](docs/image.png "Pipeline")

