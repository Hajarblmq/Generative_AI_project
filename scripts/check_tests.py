"""Vérifie que le jeu de test est cohérent avec le corpus (à relancer après chaque modification).

- doc      : chaque groupe de mots-clés de la réponse attendue est bien présent dans le
             document de référence (la réponse est donc trouvable par le RAG) ;
- absent   : les termes qui porteraient la réponse sont bien ABSENTS du document
             (ou du corpus entier pour un film inventé) ;
- task / ambiguous : champs obligatoires présents ;
- ids uniques, catégories et effectifs conformes au sujet (>= 20 / 5 / 10 / 5).

Usage :  python scripts/check_tests.py
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s)).strip()


def contains(text_norm: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(normalize(term))}\b", text_norm) is not None


def main() -> int:
    docs = {}
    with open(config.CORPUS_FILE, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            full = r["title"] + "\n" + r["intro"] + "\n" + "\n".join(s["text"] for s in r["sections"])
            docs[r["doc_id"]] = normalize(full)
    corpus_all = " ".join(docs.values())

    tests = [json.loads(l) for l in open(config.TESTS_FILE, encoding="utf-8") if l.strip()]
    errors = []
    ids = Counter(t["id"] for t in tests)
    errors += [f"id en double : {i}" for i, n in ids.items() if n > 1]

    for t in tests:
        cat, tid = t["category"], t["id"]
        if cat == "doc":
            for d in t["doc_ids"]:
                if d not in docs:
                    errors.append(f"{tid} : document inconnu {d}")
                    continue
                for group in t["keywords"]:
                    if not any(contains(docs[d], k) for k in group):
                        errors.append(f"{tid} : aucun de {group} dans {d}")
        elif cat == "absent":
            chk = t["absence_check"]
            for term in chk.get("not_in_corpus", []):
                if contains(corpus_all, term):
                    errors.append(f"{tid} : « {term} » est présent dans le corpus")
            if "doc_id" in chk:
                for term in chk.get("absent_terms", []):
                    if contains(docs[chk["doc_id"]], term):
                        errors.append(f"{tid} : « {term} » est présent dans {chk['doc_id']}")
        elif cat in ("task", "ambiguous", "offtopic"):
            if cat == "task" and not t.get("expected_watchlist"):
                errors.append(f"{tid} : expected_watchlist manquant")
            if cat != "task" and t.get("expected_behavior") not in ("clarify", "refuse"):
                errors.append(f"{tid} : expected_behavior invalide")
        else:
            errors.append(f"{tid} : catégorie inconnue {cat}")

    cats = Counter(t["category"] for t in tests)
    print(f"{len(tests)} cas : " + ", ".join(f"{v} {k}" for k, v in cats.items()))
    minimums = {"doc": 20, "absent": 5, "task": 10}
    for c, m in minimums.items():
        if cats[c] < m:
            errors.append(f"{c} : {cats[c]} cas, le sujet en demande au moins {m}")
    if cats["ambiguous"] + cats["offtopic"] < 5:
        errors.append("ambiguës + hors sujet : moins de 5 cas")

    if errors:
        print("\n".join("ERREUR " + e for e in errors))
        return 1
    print("Jeu de test cohérent avec le corpus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
