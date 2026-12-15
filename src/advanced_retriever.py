"""Niveau 3 (extension) : RAG avancé = recherche HYBRIDE + RERANKING.

Trois briques, comparées une à une par scripts/eval_retrieval.py :

1. BM25 (écrit à la main, sans bibliothèque) : recherche par MOTS EXACTS. Complète la recherche
   dense, qui travaille sur le SENS mais rate parfois un nom propre rare (« Copernic », « A113 »).
     score(q, d) = Σ_mot  idf(mot) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/longueur_moyenne))

2. Fusion hybride par RRF (Reciprocal Rank Fusion) : chaque morceau reçoit Σ 1 / (60 + rang)
   sur les deux classements (dense et BM25). On fusionne des RANGS, pas des scores, parce que les
   scores des deux méthodes ne sont pas sur la même échelle.

3. Reranking par cross-encoder (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, multilingue, CPU) :
   il lit la question ET le passage ENSEMBLE et note leur pertinence. Plus précis que les embeddings
   (qui encodent question et passage séparément), mais trop lent pour 2 547 morceaux : on ne
   l'applique qu'aux RERANK_POOL meilleurs candidats de la fusion.

Usage :  python -m src.advanced_retriever "Comment s'appelle le chien du Doc en 1955 ?"
"""
import math
import re
import sys
import unicodedata
from collections import Counter

from src.retriever import Retriever, get_model

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CANDIDATES = 30      # profondeur de chaque classement avant fusion
RERANK_POOL = 20     # nombre de candidats relus par le reranker
RRF_K = 60

STOPWORDS = set("""a au aux avec ce ces cet cette d dans de des du elle en est et il ils l la le les leur
lui ma mais me meme mes moi mon n ne nos notre nous on ou par pas pour qu que quel quelle quelles quels
qui s sa se ses son sont sur ta te tes toi ton tu un une vos votre vous y a-t-il est-ce comment quoi
fait font ete etait avoir etre plus tres tout tous toute toutes film films""".split())

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, device="cpu")   # CPU : MPS fait planter PyTorch sur certains Mac
    return _reranker


def tokenize(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [w for w in re.findall(r"[a-z0-9]+", t) if w not in STOPWORDS and len(w) > 1]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        words = [w for w in tokenize(query) if w in self.idf]
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for w in words:
                tf = d.get(w, 0)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(s)
        return out


class AdvancedRetriever:
    """Même interface que Retriever.search, avec un mode de recherche au choix."""

    MODES = ("dense", "bm25", "hybrid", "rerank")

    def __init__(self):
        self.dense = Retriever()
        self.chunks = self.dense.chunks
        self.bm25 = BM25([c["text"] for c in self.chunks])

    def _dense_ranking(self, query: str, n: int) -> list[int]:
        q = get_model().encode(["query: " + query], normalize_embeddings=True)[0]
        scores = self.dense.emb @ q
        return sorted(range(len(scores)), key=lambda i: -scores[i])[:n]

    def _bm25_ranking(self, query: str, n: int) -> list[int]:
        scores = self.bm25.scores(query)
        return sorted(range(len(scores)), key=lambda i: -scores[i])[:n]

    def _hybrid(self, query: str, n: int) -> list[tuple[int, float]]:
        fused = Counter()
        for ranking in (self._dense_ranking(query, CANDIDATES), self._bm25_ranking(query, CANDIDATES)):
            for rank, i in enumerate(ranking, start=1):
                fused[i] += 1 / (RRF_K + rank)
        return fused.most_common(n)

    def search(self, query: str, k: int = 5, mode: str = "rerank") -> list[dict]:
        if mode == "dense":
            return self.dense.search(query, k=k)
        if mode == "bm25":
            scores = self.bm25.scores(query)
            ranked = [(i, scores[i]) for i in self._bm25_ranking(query, k)]
        elif mode == "hybrid":
            ranked = self._hybrid(query, k)
        elif mode == "rerank":
            pool = [i for i, _ in self._hybrid(query, RERANK_POOL)]
            scores = get_reranker().predict([(query, self.chunks[i]["text"]) for i in pool])
            ranked = sorted(zip(pool, scores), key=lambda x: -x[1])[:k]
        else:
            raise ValueError(f"mode inconnu : {mode} (choisir parmi {self.MODES})")
        return [{**self.chunks[i], "score": round(float(s), 4)} for i, s in ranked]

    def search_multi(self, queries: list[str], k: int = 5) -> list[dict]:
        """Plusieurs formulations (ex. la question de l'utilisateur ET la requête de l'agent) :
        on réunit les candidats hybrides de chacune, puis le reranker garde, pour chaque passage,
        sa meilleure note parmi les formulations."""
        queries = [q for q in dict.fromkeys(queries) if q and q.strip()]
        pool = list(dict.fromkeys(i for q in queries for i, _ in self._hybrid(q, RERANK_POOL)))
        pairs = [(q, self.chunks[i]["text"]) for q in queries for i in pool]
        scores = get_reranker().predict(pairs)
        best = {}
        for (q, _), i, s in zip(pairs, pool * len(queries), scores):
            best[i] = max(best.get(i, float("-inf")), float(s))
        ranked = sorted(best.items(), key=lambda x: -x[1])[:k]
        return [{**self.chunks[i], "score": round(s, 4)} for i, s in ranked]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Dans Retour vers le futur, comment s'appelle le chien du Doc en 1955 ?"
    r = AdvancedRetriever()
    for mode in AdvancedRetriever.MODES:
        print(f"\n--- {mode} ---")
        for c in r.search(question, k=3, mode=mode):
            print(f"{c['score']:8.3f}  {c['chunk_id']:<40} {c['text'][:80].replace(chr(10), ' | ')}")
