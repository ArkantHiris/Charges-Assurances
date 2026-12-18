# Lexique

## Qu'est ce qu'une analyse EDA ?

Une analyse EDA (pour Exploratory Data Analysis, ou analyse exploratoire des données) est l'étape initiale d'un projet data ou statistique qui consiste à examiner, résumer et visualiser un jeu de données avant de formuler des hypothèses formelles ou d'entraîner un modèle (comme une régression linéaire). Popularisée par le statisticien John Tukey, elle sert à comprendre la structure des données, détecter les anomalies et orienter le nettoyage ou la modélisation.  

## Ce que l'on cherche pendant une EDA :

- La qualité et la structure des données : nombre de lignes et de colonnes, types de variables (numériques, catégorielles, dates), valeurs manquantes, doublons ou formats incohérents.

- La distribution des variables : tendance centrale (moyenne, médiane), dispersion (écart-type, quartiles), asymétrie et valeurs extrêmes (outliers) visibles notamment sur un histogramme ou une boîte à moustaches (boxplot).

- Les relations entre variables : corrélations, tendances linéaires ou non linéaires, regroupements ou différences selon les catégories (via des nuages de points, matrices de corrélation ou graphiques groupés).

- Les pistes d'action : quelles variables transformer (par exemple appliquer un logarithme), quelles valeurs aberrantes vérifier ou quelles variables privilégier pour un modèle prédictif.

## Qu'est ce qu'une analyse univariée et une analyse bivariée ?
- L'analyse univariée étudie une seule variable à la fois pour décrire sa répartition, son centre, sa dispersion et ses éventuelles valeurs extrêmes.

- L'analyse bivariée croise deux variables ensemble pour observer si elles varient de concert, si un groupe se distingue d'un autre ou si une relation (linéaire ou non) apparaît.

## IMC
**L'IMC** (indice de masse corporelle) est un indicateur simple qui sert à estimer la corpulence d'un adulte en divisant le poids (en kg) par la taille au carré (en m²), et sa valeur normale se situe généralement entre 18,5 et 24,9 kg/m² selon l'Organisation mondiale de la santé (OMS).  

Valeurs et repères chez l'adulte (OMS)
+ **Moins de 18,5** : Insuffisance pondérale (maigreur)  
+ **18,5 à 24,9** : Corpulence normale  
+ **25,0 à 29,9** : Surpoids  
+ **30,0 à 34,9** : Obésité modérée (classe I)  
+ **35,0 à 39,9** : Obésité sévère (classe II)  
+ **40,0 et plus** : Obésité massive ou morbide (classe III)  

## MAE
La **MAE** (Mean Absolute Error, ou Erreur Absolue Moyenne) est une métrique statistique utilisée en apprentissage automatique (machine learning) pour mesurer la précision d'un modèle de régression en calculant la moyenne des écarts absolus entre les valeurs prédites et les valeurs réelles.  
Plus la valeur est proche de 0, plus le modèle est précis.  

## RMSE
La **RMSE** (Root Mean Squared Error, ou Racine de l'Erreur Quadratique Moyenne) est une métrique statistique utilisée pour évaluer la performance d'un modèle de régression en mesurant l'écart type des résidus (les erreurs de prédiction).

## Comparaison rapide (MAE vs RMSE)

| Critère | MAE (Erreur Absolue Moyenne) | RMSE (Racine de l'Erreur Quadratique Moyenne) |
| :--- | :--- | :--- |
| **Calcul de l'erreur** | Moyenne des valeurs absolues | Racine de la moyenne des carrés |
| **Sensibilité aux outliers** | Faible (poids linéaire) | Élevée (pénalise fortement les gros écarts) |
| **Usage recommandé** | Données contenant des anomalies ou besoin d'une interprétation directe | Lorsque les grosses erreurs sont critiques et doivent être évitées |


## R² 
Le **R²** (ou coefficient de détermination) est une métrique statistique utilisée en régression pour mesurer la proportion de la variance des données réelles qui est expliquée par le modèle.  
Contrairement à la MAE ou la RMSE qui n'ont pas de limite supérieure, le R² est généralement compris entre 0 et 1 (ou exprimé en pourcentage de 0 % à 100 %) :  
+ **R² = 1 (100 %)** : Le modèle prédit parfaitement les données, sans aucune erreur.  
+ **R² = 0,80 (80 %)** : Le modèle explique 80 % de la variation des données ; les 20 % restants sont dus à d'autres facteurs ou au bruit aléatoire.  
+ **R² = 0** : Le modèle n'est pas meilleur qu'une simple prédiction basée sur la moyenne (\(\={y}\)).  
+ **R² < 0** (négatif) : Le modèle est pire qu'une simple prédiction de la moyenne (cela arrive souvent en cas de fort surapprentissage ou d'un modèle totalement inadapté).


## Pipeline scikit-learn

+ **Pipeline (Pipeline)** : Objet scikit-learn permettant d'enchaîner séquentiellement plusieurs étapes de traitement des données (nettoyage, encodage, mise à l'échelle) et un modèle prédictif. Il garantit que les mêmes transformations sont appliquées à l'entraînement (fit) et à la prédiction (predict), évitant ainsi les fuites de données (data leakage).  
+ **ColumnTransformer** : Outil permettant d'appliquer des prétraitements différents selon le type de colonnes d'un jeu de données (par exemple : standardisation sur les variables numériques et encodage One-Hot sur les variables catégorielles).  
+ **Sérialisation (joblib)** : Action de sauvegarder un objet Python (comme un pipeline entraîné) dans un fichier binaire sur le disque (.joblib ou .pkl). Cela permet de recharger le modèle prêt à l'emploi dans une application (ex. Streamlit) sans avoir à le réentraîner.

## Validation robuste

+ **Validation croisée (cross_val_score)** : Méthode d'évaluation consistant à découper le jeu d'entraînement en k sous-ensembles (folds). Le modèle est entraîné k fois sur k-1 parties et évalué sur la partie restante, offrant une estimation fiable de sa capacité de généralisation.  
+ **GridSearchCV** : Technique de recherche exhaustive combinant une grille d'hyperparamètres et la validation croisée. Elle teste toutes les combinaisons possibles pour identifier automatiquement la configuration qui maximise la métrique choisie.

## Optimisation et Régularisation

+ **Régularisation (paramètre alpha)** : Technique ajoutant une pénalité à la fonction de coût d'une régression linéaire pour éviter le surapprentissage (overfitting). Plus la valeur de alpha est élevée, plus les coefficients du modèle sont contraints.  
+ **Régression Ridge (pénalité L2)** : Modèle linéaire pénalisant la somme des carrés des coefficients. Il réduit l'amplitude des poids des variables corrélées sans jamais les annuler complètement.  
+ **Régression Lasso (pénalité L1)** : Modèle linéaire pénalisant la somme des valeurs absolues des coefficients. Il permet d'annuler certains coefficients et effectue ainsi une sélection automatique des variables les plus pertinentes.  
+ **ElasticNet** : Modèle hybride combinant les pénalités L1 (Lasso) et L2 (Ridge), utile lorsque de nombreuses variables sont corrélées entre elles.

## Permutation Importance (Importance par permutation)

On mesure la baisse de performance du modèle lorsqu'on mélange aléatoirement les valeurs d'une seule colonne dans le jeu de test.  
Si mélanger la variable fumeur fait chuter fortement le score \(R^{2}\), cette variable est cruciale. Si le score ne bouge pas, le modèle ne s'en sert pas.

## SHAP (SHapley Additive exPlanations)

Issue de la théorie des jeux, cette méthode calcule la contribution exacte de chaque variable à la prédiction, en euros par exemple, pour chaque individu.