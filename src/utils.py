"""Fonctions utilitaires partagées par les scripts du pipeline."""
import yaml
import re
import string


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str, lowercase=True, remove_urls=True, remove_special_chars=True) -> str:
    """Nettoyage de base d'un tweet (partie 1 du sujet)."""
    if not isinstance(text, str):
        return ""
    t = text
    if remove_urls:
        t = URL_PATTERN.sub(" ", t)
    t = MENTION_PATTERN.sub(" ", t)          # supprime les @mentions
    t = HASHTAG_PATTERN.sub(r"\1", t)        # garde le mot du hashtag, enlève le #
    if lowercase:
        t = t.lower()
    if remove_special_chars:
        t = t.translate(str.maketrans("", "", string.punctuation))
        t = NON_ALPHA_PATTERN.sub(" ", t)
    t = MULTI_SPACE_PATTERN.sub(" ", t).strip()
    return t
