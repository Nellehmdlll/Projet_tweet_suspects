# Détection de tweets suspects — Git & DVC

Projet réalisé dans le cadre de l'examen final du cours **Construction de modèles et leur déploiement**
(Master 2 — Fouille de données et Intelligence Artificielle).

Pipeline Machine Learning complet et reproductible : prétraitement → représentation TF-IDF →
comparaison de modèles → gestion du déséquilibre des classes → optimisation d'hyperparamètres →
évaluation → déploiement Streamlit, le tout versionné et orchestré avec **Git** et **DVC**.

## Structure du dépôt

```
.
├── data/
│   ├── raw/                  # dataset brut (versionné par DVC, pas par git)
│   └── processed/            # sorties intermédiaires du pipeline (générées par dvc repro)
├── notebooks/
│   ├── 01_eda.ipynb          # analyse exploratoire (Partie 1)
│   └── _generate_eda_notebook.py
├── src/
│   ├── utils.py              # nettoyage de texte, chargement des paramètres
│   ├── data/preprocess.py    # Partie 1 : nettoyage + split train/test
│   ├── features/build_features.py  # Partie 3 : vectorisation TF-IDF
│   └── models/
│       ├── train.py          # Partie 4-5-6 : comparaison de modèles, déséquilibre, tuning
│       └── evaluate.py       # Partie 5-6 : métriques, matrice de confusion, courbe ROC
├── app/streamlit_app.py      # Partie 7 : application de déploiement
├── models/                   # modèle et vectoriseur entraînés (versionnés par DVC)
├── metrics/                  # métriques, graphiques (versionnés par git, hors cache DVC)
├── reports/rapport_final.pdf # Partie 8 : rapport complet
├── dvc.yaml                  # définition du pipeline DVC
├── params.yaml               # tous les paramètres du pipeline (une seule source de vérité)
└── requirements.txt
```

## Reproduire le projet

```bash
# 1. Cloner le dépôt et installer les dépendances
git clone <url-du-depot>
cd projet-tweets-suspects
pip install -r requirements.txt --break-system-packages

# 2. Récupérer les données et modèles versionnés par DVC
dvc pull

# 3. Rejouer tout le pipeline (ne relance que les étapes dont les dépendances ont changé)
dvc repro

# 4. Lancer l'application de déploiement
streamlit run app/streamlit_app.py
```

> Le stockage distant DVC configuré dans ce projet est un dossier local
> (`dvc remote add -d localstorage <chemin>`), à des fins de démonstration.
> Pour un usage en production/collaboratif, remplacer par un remote Google Drive ou S3
> (`dvc remote modify localstorage url gdrive://<id-dossier>` par exemple).

## Modifier un paramètre du pipeline

Tout est centralisé dans `params.yaml` (colonnes du dataset, stratégie de gestion du
déséquilibre, modèles à comparer, hyperparamètres à tester...). Après modification :

```bash
dvc repro
```

Seules les étapes impactées par le changement sont réexécutées.

## Résultats obtenus

| Modèle | F1 (validation croisée) |
|---|---|
| **XGBoost (retenu)** | **0.9829** |
| Random Forest | 0.9803 |
| Régression Logistique | 0.9769 |
| SVM (LinearSVC) | 0.9661 |
| Naive Bayes | 0.9573 |

Modèle final (XGBoost, `learning_rate=0.2`, `max_depth=8`) sur l'ensemble de test :

- **Accuracy** : 0.9722
- **Precision** (classe 1) : 0.9747
- **Recall** (classe 1) : 0.9947
- **F1-score** (classe 1) : 0.9846
- **AUC** : 0.9003

Détails complets, visualisations et discussion : voir `reports/rapport_final.pdf`.

## Notes

- Dataset : `message` (texte du tweet) / `label` (0 ou 1). Aucune valeur manquante ;
  fort déséquilibre des classes (~90 % / ~10 %).
- La correspondance exacte entre les valeurs de `label` et les catégories métier
  « suspect » / « non suspect » n'étant pas documentée dans le fichier fourni, à confirmer
  auprès de l'enseignant pour l'interprétation métier finale.
