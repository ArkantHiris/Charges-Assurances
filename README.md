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
│   ├── PrédictionDesChargesAssurances_Semaine1.pdf
│   └── presentation_finale_Semaine3.pdf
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
└── reports/
    └── report.html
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
### MLflow Performance Summary
| Run | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| LinReg_baseline | 4181.19 | 5796.28 | 0.7836 |
| LinReg_FE_smoker_bmi_age2 | 2755.47 | 4537.67 | 0.8674 |
| Ridge_FE_alpha1 | 2770.35 | 4525.36 | 0.8681 |
| Lasso_FE_alpha1 | 2756.11 | 4536.70 | 0.8674 |


### Results Analysis
* **Significant Impact of Feature Engineering:** Adding interaction terms (`smoker`, `bmi`, `age2`) substantially boosts performance compared to the baseline model (`LinReg_baseline`), increasing **R² from 0.7836 to ~0.868** and cutting the Mean Absolute Error (MAE) by over **34%**.
* **Model Selection:** All three regularized and unregularized models with feature engineering achieve very similar results. **Ridge (`Ridge_FE_alpha1`)** edges out slightly with the highest R² (0.8681) and lowest RMSE (4525.36), while standard **Linear Regression (`LinReg_FE_smoker_bmi_age2`)** achieves the lowest MAE (2755.47).


Then 
``` mlflow ui```
and open [localhost](http://127.0.0.1:5000) 

## Pipeline 
![Pipeline](docs/image.png "Pipeline")

