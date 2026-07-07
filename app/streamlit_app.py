"""
Partie 7 - Déploiement (Option A : application Streamlit)
Lancer avec : streamlit run app/streamlit_app.py
"""
import sys
import os
import joblib
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.utils import load_params, clean_text
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

st.set_page_config(page_title="Détecteur de tweets suspects", page_icon="🕵️", layout="centered")


@st.cache_resource
def load_artifacts():
    params = load_params()
    model = joblib.load(params["deploy"]["best_model_path"])
    vectorizer = joblib.load(params["deploy"]["vectorizer_path"])
    return params, model, vectorizer


params = load_params()
p = params["preprocess"]
stop_words = set(stopwords.words(p["language"])) if p["remove_stopwords"] else set()
lemmatizer = WordNetLemmatizer()


def preprocess_single(text: str) -> str:
    t = clean_text(text, lowercase=p["lowercase"], remove_urls=p["remove_urls"],
                    remove_special_chars=p["remove_special_chars"])
    tokens = t.split()
    if p["remove_stopwords"]:
        tokens = [w for w in tokens if w not in stop_words]
    if p["lemmatize"]:
        tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)


st.title("🕵️ Détecteur de tweets suspects")
st.caption(
    "Modèle entraîné via le pipeline DVC du projet — classification binaire "
    "(classe 0 / classe 1) sur des tweets en anglais."
)

params, model, vectorizer = load_artifacts()

with st.expander("ℹ️ À propos du modèle en production"):
    st.write(f"**Modèle** : {params['deploy']['best_model_path']}")
    st.write("Voir `metrics/final_metrics.json` pour les performances détaillées (accuracy, F1, AUC...).")

tweet = st.text_area("Saisissez un tweet à analyser :", height=120,
                      placeholder="Ex : @user I can't believe this happened, so shocking!")

if st.button("Analyser", type="primary"):
    if not tweet.strip():
        st.warning("Merci de saisir un texte avant de lancer la prédiction.")
    else:
        cleaned = preprocess_single(tweet)
        X = vectorizer.transform([cleaned])
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]

        label_str = "🔴 Suspect (classe 1)" if pred == 1 else "🟢 Non suspect (classe 0)"
        st.subheader(label_str)

        col1, col2 = st.columns(2)
        col1.metric("Probabilité classe 0", f"{proba[0]*100:.1f}%")
        col2.metric("Probabilité classe 1", f"{proba[1]*100:.1f}%")
        st.progress(float(proba[1]))

        with st.expander("Texte après prétraitement"):
            st.code(cleaned or "(vide après nettoyage)")

st.divider()
st.caption("Projet — Examen final : Détection de tweets suspects avec Git et DVC.")
