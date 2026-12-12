"""Niveau 1, étape 2 : embeddings et recherche dense.

- Modèle d'embeddings : intfloat/multilingual-e5-small
  * multilingue (notre corpus et nos questions sont en français) ;
  * petit (118 M de paramètres) : tourne sur un ordinateur portable sans GPU ;
  * entraîné pour la recherche : il attend « query: » devant une question
    et « passage: » devant un document.
- Recherche dense : chaque morceau devient un vecteur normalisé ; le score d'un morceau
  est le produit scalaire (= similarité cosinus) entre son vecteur et celui de la question.

Usage :
    python -m src.retriever --build                       # calcule les embeddings (1 à 3 min, une seule fois)
    python -m src.retriever "toupie qui tourne à la fin"   # affiche les 5 meilleurs morceaux
"""
import json
import sys

import numpy as np

import config
from src.chunking import build_chunks

EMBED_MODEL = "intfloat/multilingual-e5-small"
INDEX_DIR = config.DATA_DIR / "index"
EMB_FILE = INDEX_DIR / "embeddings.npy"
META_FILE = INDEX_DIR / "chunks.jsonl"

_model = None


def get_model():
    """Charge le modèle une seule fois (le premier chargement le télécharge, ~470 Mo)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")  # CPU : la puce GPU du Mac (MPS) fait planter PyTorch
    return _model


def build_index():
    chunks = build_chunks()
    texts = ["passage: " + c["text"] for c in chunks]
    emb = get_model().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_FILE, np.asarray(emb, dtype=np.float32))
    with open(META_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Index construit : {len(chunks)} morceaux, vecteurs de taille {emb.shape[1]}")


class Retriever:
    def __init__(self):
        if not EMB_FILE.exists():
            build_index()
        self.emb = np.load(EMB_FILE)
        with open(META_FILE, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Les k morceaux les plus proches de la question, du plus au moins pertinent."""
        q = get_model().encode(["query: " + query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in top]


if __name__ == "__main__":
    if "--build" in sys.argv:
        build_index()
    else:
        question = " ".join(sys.argv[1:]) or "Quel objet Cobb fait-il tourner à la fin d'Inception ?"
        for r in Retriever().search(question):
            print(f"{r['score']:.3f}  {r['chunk_id']:<40} {r['text'][:90].replace(chr(10), ' | ')}")
