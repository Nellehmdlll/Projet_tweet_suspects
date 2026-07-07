"""
Partie 1 - Prétraitement des données
Charge le CSV brut, nettoie le texte, retire les stop words, lemmatise,
puis sépare en ensembles train/test stratifiés.
"""
import sys
import os
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils import load_params, clean_text

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


def remove_stopwords_and_lemmatize(text: str, stop_words: set, lemmatizer, do_stopwords: bool, do_lemma: bool) -> str:
    tokens = text.split()
    if do_stopwords:
        tokens = [w for w in tokens if w not in stop_words]
    if do_lemma:
        tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)


def main():
    params = load_params()
    d = params["data"]
    p = params["preprocess"]

    df = pd.read_csv(d["raw_path"])
    text_col, label_col = d["text_column"], d["label_column"]

    print(f"Dataset brut : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    print("Valeurs manquantes par colonne :\n", df.isna().sum())
    print("Distribution des classes :\n", df[label_col].value_counts(normalize=True))

    # Supprime les lignes sans texte ou sans label
    df = df.dropna(subset=[text_col, label_col]).reset_index(drop=True)
    df = df.drop_duplicates(subset=[text_col]).reset_index(drop=True)

    stop_words = set(stopwords.words(p["language"])) if p["remove_stopwords"] else set()
    lemmatizer = WordNetLemmatizer()

    df["text_clean"] = df[text_col].apply(
        lambda t: clean_text(t, lowercase=p["lowercase"], remove_urls=p["remove_urls"],
                              remove_special_chars=p["remove_special_chars"])
    )
    df["text_clean"] = df["text_clean"].apply(
        lambda t: remove_stopwords_and_lemmatize(
            t, stop_words, lemmatizer, p["remove_stopwords"], p["lemmatize"]
        )
    )

    # Retire les tweets devenus vides après nettoyage
    df = df[df["text_clean"].str.strip().str.len() > 0].reset_index(drop=True)

    out = df[["text_clean", label_col]].rename(columns={"text_clean": "text", label_col: "label"})

    train_df, test_df = train_test_split(
        out,
        test_size=d["test_size"],
        random_state=d["random_state"],
        stratify=out["label"],
    )

    os.makedirs("data/processed", exist_ok=True)
    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)

    print(f"Train : {train_df.shape[0]} lignes | Test : {test_df.shape[0]} lignes")
    print("Distribution train :\n", train_df["label"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
