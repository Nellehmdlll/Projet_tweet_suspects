"""
Partie 5 - Métriques de validation (accuracy, precision, recall, f1)
Partie 6 - Évaluation (matrice de confusion, courbe ROC, AUC)
"""
import sys
import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, classification_report
)

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils import load_params


def main():
    params = load_params()

    X_test = sparse.load_npz("data/processed/X_test.npz")
    y_test = pd.read_csv("data/processed/y_test.csv")["label"].values

    model = joblib.load(params["deploy"]["best_model_path"])
    with open("metrics/best_model_info.json") as f:
        info = json.load(f)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Modèle évalué : {info['best_model']}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print("\n", classification_report(y_test, y_pred, digits=4))

    os.makedirs("metrics", exist_ok=True)

    # --- Matrice de confusion ---
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["classe 0", "classe 1"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matrice de confusion — {info['best_model']}")
    plt.tight_layout()
    plt.savefig("metrics/confusion_matrix.png", dpi=150)
    plt.close()

    # --- Courbe ROC / AUC ---
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Hasard")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title(f"Courbe ROC — {info['best_model']}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("metrics/roc_curve.png", dpi=150)
    plt.close()

    metrics = {
        "model": info["best_model"],
        "best_params": info["best_params"],
        "imbalance_strategy": info["imbalance_strategy"],
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }
    with open("metrics/final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nMétriques et graphiques sauvegardés dans metrics/")


if __name__ == "__main__":
    main()
