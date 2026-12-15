# Charges-Assurances
Prédiction des charges assurances

## Contributeurs
+ Benoît Michaux
+ Jocelyne Minard
+ Oussama Hammad

## Arborescence :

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
|   ├── ModèleBaseline_Semaine2.pdf
|   └── PrédictionDesChargesAssurances_Semaine1.pdf
├── notebooks/
|   ├── analysis.ipynb                              # Notebook wee 1
|   ├── data_preparation.ipynb                      # Notebook week 2
│   └── start.ipynb                                 # Draft notebook
├── reports/
│   └── report.html
└── src/   
    └── __init__.py



## Installation
```pip install -r requirements.txt```

## To run the streamlit app :
```streamlit run app/app.py```


## To run the mlflow app :
```python mlflow_script.py``` 

Then 
``` mlflo ui```
