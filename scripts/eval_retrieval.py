"""Mesure la RECHERCHE seule (sans LLM, donc gratuit) sur les questions « doc » du jeu de test.

Deux niveaux d'exigence :
- FILM     : un morceau du bon film est-il dans les k premiers ?  (facile : 186 films)
- PASSAGE  : un morceau qui CONTIENT LA RÉPONSE (tous les groupes de `keywords`)
             est-il dans les k premiers ?  (difficile : il faut le bon passage du bon film)

Pour chacun : Recall@k (trouvé dans les k premiers ?) et MRR (moyenne de 1 / rang du premier trouvé).

Usage :  python scripts/eval_retrieval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from scripts.check_tests import contains, normalize  # noqa: E402
from src.retriever import Retriever  # noqa: E402

KS = (1, 3, 5, 10)


def has_answer(chunk: dict, test: dict) -> bool:
    """Le morceau vient du bon film ET contient chaque groupe de mots-clés de la réponse."""
    if chunk["doc_id"] not in test["doc_ids"]:
        return False
    text = normalize(chunk["text"])
    return all(any(contains(text, k) for k in group) for group in test["keywords"])


def first_rank(results: list[dict], ok) -> int | None:
    return next((i + 1 for i, r in enumerate(results) if ok(r)), None)


def summary(name: str, ranks: list) -> None:
    n = len(ranks)
    recalls = "  ".join(f"R@{k}={sum(r is not None and r <= k for r in ranks) / n:.2f}" for k in KS)
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"{name:<8} {recalls}  MRR={mrr:.2f}")


def main():
    tests = [json.loads(l) for l in open(config.TESTS_FILE, encoding="utf-8") if l.strip()]
    tests = [t for t in tests if t["category"] == "doc"]
    retriever = Retriever()

    film_ranks, passage_ranks = [], []
    print(f"{'id':<4} {'film':<6} {'passage':<8} question")
    for t in tests:
        results = retriever.search(t["question"], k=max(KS))
        f = first_rank(results, lambda r: r["doc_id"] in t["doc_ids"])
        p = first_rank(results, lambda r: has_answer(r, t))
        film_ranks.append(f)
        passage_ranks.append(p)
        print(f"{t['id']:<4} {str(f or 'RATÉ'):<6} {str(p or 'RATÉ'):<8} {t['question'][:70]}")

    for name in ("initial", "hard", "tout"):
        idx = [i for i, t in enumerate(tests) if name == "tout" or t.get("set", "initial") == name]
        if not idx:
            continue
        print(f"\n{name.upper()} : {len(idx)} questions « doc »")
        summary("FILM", [film_ranks[i] for i in idx])
        summary("PASSAGE", [passage_ranks[i] for i in idx])


if __name__ == "__main__":
    main()
