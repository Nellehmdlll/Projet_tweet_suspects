"""
Partie 3 - Représentation des données
On choisit TF-IDF (justification dans le rapport) : rapide, performant sur des
tweets courts, interprétable, et largement suffisant face à des modèles classiques
(Regression Logistique, Naive Bayes, SVM, Random Forest, XGBoost) demandés en partie 4.
"""
import sys
import os
import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils import load_params


def main():
    params = load_params()
    f = params["features"]

    train_df = pd.read_csv("data/processed/train.csv").fillna("")
    test_df = pd.read_csv("data/processed/test.csv").fillna("")

    vectorizer = TfidfVectorizer(
        max_features=f["max_features"],
        ngram_range=(f["ngram_min"], f["ngram_max"]),
    )

    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    sparse.save_npz("data/processed/X_train.npz", X_train)
    sparse.save_npz("data/processed/X_test.npz", X_test)
    train_df["label"].to_csv("data/processed/y_train.csv", index=False)
    test_df["label"].to_csv("data/processed/y_test.csv", index=False)

    joblib.dump(vectorizer, params["deploy"]["vectorizer_path"])

    print(f"Vocabulaire TF-IDF : {len(vectorizer.vocabulary_)} termes")
    print(f"X_train shape : {X_train.shape} | X_test shape : {X_test.shape}")


if __name__ == "__main__":
    main()
