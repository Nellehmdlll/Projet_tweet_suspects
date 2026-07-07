"""
Partie 4 - Construction des modèles
Partie 5 - Entraînement et validation
Partie 6 (optimisation) - Recherche d'hyperparamètres

Compare Logistic Regression, Naive Bayes, Random Forest, SVM et XGBoost,
gère le déséquilibre des classes (class_weight / SMOTE / undersampling),
sélectionne le meilleur modèle via validation croisée, puis affine ses
hyperparamètres avec GridSearchCV.
"""
import sys
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from xgboost import XGBClassifier

N_JOBS = 4  # borné volontairement pour rester stable dans le conteneur

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils import load_params


def get_imbalance_handling(strategy, X_train, y_train):
    """Retourne (X, y, class_weight) selon la stratégie choisie."""
    if strategy == "smote":
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        return X_res, y_res, None
    elif strategy == "undersample":
        from imblearn.under_sampling import RandomUnderSampler
        rus = RandomUnderSampler(random_state=42)
        X_res, y_res = rus.fit_resample(X_train, y_train)
        return X_res, y_res, None
    elif strategy == "class_weight":
        return X_train, y_train, "balanced"
    else:
        return X_train, y_train, None


def build_candidates(class_weight):
    """Modèles 'nus' utilisés pour la phase de comparaison (rapide).
    Le SVM reste un LinearSVC non calibré ici (la calibration, coûteuse en CV
    imbriquée, n'est appliquée qu'une fois sur le modèle final retenu)."""
    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight=class_weight, random_state=42
        ),
        "naive_bayes": MultinomialNB(),  # ne supporte pas class_weight
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=30, class_weight=class_weight,
            random_state=42, n_jobs=N_JOBS
        ),
        "svm": LinearSVC(class_weight=class_weight, random_state=42, max_iter=3000),
        "xgboost": XGBClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.15,
            tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=N_JOBS,
        ),
    }
    return candidates


def main():
    params = load_params()
    imb_strategy = params["imbalance"]["strategy"]
    model_cfg = params["models"]

    X_train = sparse.load_npz("data/processed/X_train.npz")
    y_train = pd.read_csv("data/processed/y_train.csv")["label"].values

    X_res, y_res, class_weight = get_imbalance_handling(imb_strategy, X_train, y_train)
    print(f"Stratégie de déséquilibre : {imb_strategy} | X_res shape : {X_res.shape}")
    print("Distribution après traitement :", np.bincount(y_res))

    candidates = build_candidates(class_weight)
    if class_weight == "balanced":
        # XGBoost n'a pas de "class_weight" -> on utilise scale_pos_weight
        neg, pos = np.bincount(y_res)
        candidates["xgboost"].set_params(scale_pos_weight=neg / pos)

    cv = StratifiedKFold(n_splits=model_cfg["cv_folds"], shuffle=True, random_state=42)

    results = []
    for name in model_cfg["candidates"]:
        if name not in candidates:
            continue
        clf = candidates[name]
        print(f"--- Validation croisée : {name} ---", flush=True)
        t0 = time.time()
        scores = cross_val_score(clf, X_res, y_res, cv=cv, scoring=model_cfg["scoring"], n_jobs=1)
        elapsed = time.time() - t0
        results.append({
            "model": name,
            "cv_f1_mean": float(scores.mean()),
            "cv_f1_std": float(scores.std()),
            "train_time_sec": round(elapsed, 1),
        })
        print(f"{name:20s} | F1 CV = {scores.mean():.4f} (+/- {scores.std():.4f}) | {elapsed:.1f}s")

    results_df = pd.DataFrame(results).sort_values("cv_f1_mean", ascending=False)
    os.makedirs("metrics", exist_ok=True)
    results_df.to_csv("metrics/model_comparison.csv", index=False)
    print("\nClassement des modèles :\n", results_df)

    best_name = results_df.iloc[0]["model"]
    print(f"\n>>> Meilleur modèle (avant tuning) : {best_name}")

    # --- Recherche d'hyperparamètres sur le meilleur modèle (Partie 6) ---
    param_grids = {
        "logistic_regression": {"C": [0.01, 0.1, 1, 10]},
        "naive_bayes": {"alpha": [0.1, 0.5, 1.0, 2.0]},
        "random_forest": {"n_estimators": [200, 400], "max_depth": [None, 20, 40]},
        "svm": {"C": [0.01, 0.1, 1, 10]},
        "xgboost": {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1, 0.2]},
    }

    base_clf = candidates[best_name]
    grid = GridSearchCV(
        base_clf,
        param_grids.get(best_name, {}),
        cv=3,
        scoring=model_cfg["scoring"],
        n_jobs=-1,
    )
    grid.fit(X_res, y_res)

    print(f"Meilleurs hyperparamètres pour {best_name} : {grid.best_params_}")
    print(f"Meilleur score F1 (CV, tuning) : {grid.best_score_:.4f}")

    best_model = grid.best_estimator_

    if not hasattr(best_model, "predict_proba"):
        # Le SVM (LinearSVC) n'expose pas predict_proba nativement : on calibre
        # une seule fois le modèle final (coût raisonnable, hors boucle de CV)
        # pour permettre la courbe ROC/AUC et l'affichage de probabilités dans Streamlit.
        print("Calibration du modèle final pour obtenir des probabilités (predict_proba)...")
        best_model = CalibratedClassifierCV(best_model, cv=3)

    best_model.fit(X_res, y_res)  # refit final sur tout l'ensemble (re)équilibré

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, params["deploy"]["best_model_path"])

    with open("metrics/best_model_info.json", "w", encoding="utf-8") as fjson:
        json.dump({
            "best_model": best_name,
            "best_params": grid.best_params_,
            "cv_f1_score": grid.best_score_,
            "imbalance_strategy": imb_strategy,
        }, fjson, indent=2)

    print(f"\nModèle final sauvegardé : {params['deploy']['best_model_path']}")


if __name__ == "__main__":
    main()
