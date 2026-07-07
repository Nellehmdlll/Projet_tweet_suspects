"""Génère notebooks/01_eda.ipynb (structure), exécuté ensuite via nbclient."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Partie 1 — Exploration et prétraitement des données
## Détection de tweets suspects — Examen final (Git & DVC)

Ce notebook réalise l'analyse exploratoire du jeu de données `tweets_suspect.csv`
(60 000 tweets, colonnes `message` et `label`)."""
))

cells.append(nbf.v4.new_code_cell(
"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

df = pd.read_csv("../data/raw/tweets_suspect.csv")
df.shape"""
))

cells.append(nbf.v4.new_markdown_cell("## 1.1 Aperçu et variables disponibles"))
cells.append(nbf.v4.new_code_cell("""df.head()"""))
cells.append(nbf.v4.new_code_cell("""df.info()"""))

cells.append(nbf.v4.new_markdown_cell("## 1.2 Valeurs manquantes"))
cells.append(nbf.v4.new_code_cell("""df.isna().sum().to_frame("valeurs_manquantes")"""))

cells.append(nbf.v4.new_markdown_cell(
"""## 1.3 Distribution des classes

On observe un **déséquilibre marqué** entre les deux classes, ce qui justifiera
un traitement spécifique en partie 4 (class_weight / SMOTE / undersampling)."""
))
cells.append(nbf.v4.new_code_cell(
"""counts = df["label"].value_counts().sort_index()
props = df["label"].value_counts(normalize=True).sort_index()
print(counts)
print((props * 100).round(2))

fig, ax = plt.subplots()
sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, palette="Blues_d")
ax.set_xlabel("Classe")
ax.set_ylabel("Nombre de tweets")
ax.set_title("Distribution des classes (label)")
for i, v in enumerate(counts.values):
    ax.text(i, v + 500, f"{v}\\n({props.values[i]*100:.1f}%)", ha="center")
plt.tight_layout()
plt.savefig("../metrics/eda_class_distribution.png", dpi=150)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 1.4 Longueur des tweets (nombre de caractères et de mots)"))
cells.append(nbf.v4.new_code_cell(
"""df["n_chars"] = df["message"].astype(str).str.len()
df["n_words"] = df["message"].astype(str).str.split().apply(len)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df["n_chars"], bins=40, ax=axes[0], color="steelblue")
axes[0].set_title("Distribution du nombre de caractères")
sns.histplot(df["n_words"], bins=30, ax=axes[1], color="indianred")
axes[1].set_title("Distribution du nombre de mots")
plt.tight_layout()
plt.savefig("../metrics/eda_length_distribution.png", dpi=150)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 1.5 Longueur des tweets selon la classe

Comparaison de la longueur des tweets entre les deux classes : permet de voir si
la longueur du texte est en elle-même un signal discriminant."""
))
cells.append(nbf.v4.new_code_cell(
"""fig, ax = plt.subplots()
sns.boxplot(x="label", y="n_words", data=df, ax=ax, palette="Set2")
ax.set_title("Nombre de mots par tweet, selon la classe")
plt.tight_layout()
plt.savefig("../metrics/eda_length_by_class.png", dpi=150)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 1.6 Prétraitement du texte — aperçu avant/après"))
cells.append(nbf.v4.new_code_cell(
"""import sys
sys.path.append("..")
from src.utils import clean_text

sample = df["message"].sample(5, random_state=1)
for original in sample:
    print("AVANT :", original)
    print("APRÈS :", clean_text(original))
    print("-" * 80)"""
))

cells.append(nbf.v4.new_markdown_cell(
"""**Choix effectués (documentés) :**
- Mise en minuscules de tout le texte.
- Suppression des URLs (`http(s)://...`).
- Suppression des mentions `@user` (bruit, peu informatif pour la classification de contenu).
- Conservation du mot associé à un hashtag (`#news` → `news`), le mot restant porteur de sens.
- Suppression de la ponctuation et des caractères non alphabétiques.
- Suppression des stop words (anglais, `nltk.corpus.stopwords`).
- Lemmatisation (`WordNetLemmatizer`) plutôt que stemming, pour conserver des mots lisibles
  et plus proches du sens d'origine (meilleure interprétabilité que le stemming, au prix d'un
  léger coût de calcul supplémentaire, négligeable ici)."""
))

cells.append(nbf.v4.new_markdown_cell("## 1.7 Mots les plus fréquents par classe (nuages de mots)"))
cells.append(nbf.v4.new_code_cell(
"""from src.utils import clean_text
import nltk
from nltk.corpus import stopwords
nltk.download("stopwords", quiet=True)
stop_en = set(stopwords.words("english"))

def quick_clean(t):
    c = clean_text(t)
    return " ".join([w for w in c.split() if w not in stop_en])

df["text_clean_preview"] = df["message"].astype(str).apply(quick_clean)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for i, cls in enumerate(sorted(df["label"].unique())):
    text_blob = " ".join(df.loc[df["label"] == cls, "text_clean_preview"].sample(
        min(5000, (df["label"] == cls).sum()), random_state=1))
    wc = WordCloud(width=600, height=400, background_color="white").generate(text_blob)
    axes[i].imshow(wc, interpolation="bilinear")
    axes[i].axis("off")
    axes[i].set_title(f"Classe {cls}")
plt.tight_layout()
plt.savefig("../metrics/eda_wordclouds.png", dpi=150)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Conclusion de l'exploration

- Dataset propre : **aucune valeur manquante**.
- Fort déséquilibre des classes (~90% / ~10%) → nécessite un traitement dédié (partie 4).
- Tweets courts (quelques dizaines de mots), typiques de Twitter, avec mentions, hashtags et URLs
  à nettoyer avant vectorisation.
- Le nettoyage + lemmatisation réduit fortement le bruit lexical avant la représentation TF-IDF
  (partie 3)."""
))

nb["cells"] = cells
nbf.write(nb, "notebooks/01_eda.ipynb")
print("Notebook créé.")
