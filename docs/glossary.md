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
• **Moins de 18,5** : Insuffisance pondérale (maigreur)
• **18,5 à 24,9** : Corpulence normale
• **25,0 à 29,9** : Surpoids
• **30,0 à 34,9** : Obésité modérée (classe I)
• **35,0 à 39,9** : Obésité sévère (classe II)
• **40,0 et plus** : Obésité massive ou morbide (classe III)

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
• **R² = 1 (100 %)** : Le modèle prédit parfaitement les données, sans aucune erreur.
• **R² = 0,80 (80 %)** : Le modèle explique 80 % de la variation des données ; les 20 % restants sont dus à d'autres facteurs ou au bruit aléatoire.
• **R² = 0** : Le modèle n'est pas meilleur qu'une simple prédiction basée sur la moyenne (\(\={y}\)).
• **R² < 0** (négatif) : Le modèle est pire qu'une simple prédiction de la moyenne (cela arrive souvent en cas de fort surapprentissage ou d'un modèle totalement inadapté).