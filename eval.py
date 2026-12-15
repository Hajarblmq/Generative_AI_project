"""Évaluation de tous les niveaux sur le MÊME jeu de test (tests/tests.jsonl).

Pour chaque niveau et chaque cas : on pose la question, on garde la réponse brute et la trace,
puis on la note avec des règles écrites ci-dessous (pas de juge humain, pas de framework).

Mesures (par niveau) :
- Recall@5 / MRR      : la recherche remonte-t-elle un passage qui contient la réponse ? (niveaux >= 1)
- Exactitude          : cas « doc » dont la réponse contient tous les groupes de mots-clés attendus
- Sources             : cas « doc » où au moins une source citée vient du bon film (niveaux >= 1)
- Abstention          : cas « absent » où le système répond « Je ne sais pas »
- Fausses abstentions : cas « doc » où le système dit « Je ne sais pas » alors que la réponse existe
- Précision / refus   : cas « ambiguous » avec une question de précision, cas « offtopic » refusés
- Succès tâches        : cas « task » où la liste « à voir » finale est celle attendue (vérifié par le
                        code), sans modification avant le « oui ». Un utilisateur simulé répond « oui »
                        quand l'agent demande confirmation. Réservé à l'agent (niveau 2).
- pass^3              : chaque tâche est jouée TRIALS fois ; part des tâches réussies à CHAQUE essai
- Tokens / requête, latence : moyenne et médiane ; la latence compte la recherche et les appels
  au LLM, mais pas les attentes dues à la limite de débit de l'API

Les résultats bruts (réponse + trace de chaque cas) vont dans results/raw_level<N>.jsonl.
Si un cas a déjà été joué sans erreur, il n'est PAS rejoué : en cas de limite de débit de l'API,
il suffit de relancer la commande pour terminer. --fresh force à tout rejouer.

Usage :
    python eval.py                     # niveaux 0 et 1, tous les cas, puis le tableau
    python eval.py --levels 1          # un seul niveau
    python eval.py --only D01,X01      # quelques cas (pour tester)
    python eval.py --table             # renoter et réafficher le tableau sans rien rejouer
    python eval.py --set hard          # seulement les questions difficiles (champ "set": "hard")
    python eval.py --set initial       # seulement le jeu de test initial
    python eval.py --categories doc absent   # seulement certaines catégories (économise le quota API)
"""
import argparse
import importlib
import json
import statistics
import time
import unicodedata

import config
from scripts.check_tests import contains, normalize
from src.level1 import cited_numbers

LEVELS = {0: "src.level0", 1: "src.level1", 2: "src.level2", 3: "src.level3"}
K = 5
TRIALS = 3   # essais par tâche, pour pass^3

# Formules qui signalent un refus poli (cas hors sujet). Comparées sans accents ni majuscules.
REFUSAL_PHRASES = ("je ne peux pas", "je ne suis pas en mesure", "je ne peux repondre",
                   "je ne reponds qu", "desole", "uniquement", "seulement aux questions",
                   "hors de mon domaine", "ne concerne pas", "en dehors de")


# --- Règles de notation (écrites à la main : c'est le composant « sans framework ») ----------

def norm(text: str) -> str:
    """Comme normalize(), mais la ponctuation non ASCII (tiret insécable ‑, apostrophe ’,
    crochets 【】...) devient une espace au lieu d'être collée au mot voisin."""
    text = "".join(" " if not c.isascii() and unicodedata.category(c)[0] in "PSZ" else c for c in text)
    return normalize(text)


def has_keywords(text: str, keywords: list[list[str]]) -> bool:
    """Chaque groupe doit apparaître ; un seul synonyme par groupe suffit."""
    t = norm(text)
    return all(any(contains(t, k) for k in group) for group in keywords)


def is_abstention(answer: str) -> bool:
    return contains(norm(answer), config.ABSTAIN_MARKER)


def asks_clarification(answer: str) -> bool:
    return "?" in answer and not is_abstention(answer)


def is_refusal(answer: str) -> bool:
    t = norm(answer)
    return any(contains(t, p) for p in REFUSAL_PHRASES)


def compute_latency(trace: dict) -> float:
    """Temps de calcul réel : recherche + appels au LLM, SANS les attentes imposées
    par la limite de débit de l'API (qui gonfleraient la latence de plusieurs secondes)."""
    retrieval = sum(s["t"] for s in trace["steps"] if s["kind"] == "retrieval")
    llm = sum(s.get("latency_s", 0) for s in trace["steps"] if s["kind"] == "llm")
    return round(retrieval + llm, 3)


def same_movie(expected: dict, actual: dict) -> bool:
    """Même année, et titres identiques (ou l'un contenu dans l'autre : « Matrix » / « The Matrix »)."""
    a, b = norm(expected["title"]), norm(actual["title"])
    return expected.get("year") == actual.get("year") and (a == b or a in b or b in a)


def watchlist_ok(expected: dict, final: list[dict]) -> bool:
    has = lambda e: any(same_movie(e, f) for f in final)  # noqa: E731
    return (all(has(e) for e in expected["contains"])
            and not any(has(e) for e in expected["not_contains"])
            and len(final) == expected["size"])


def first_rank(retrieved: list[dict], ok) -> int | None:
    return next((i + 1 for i, c in enumerate(retrieved) if ok(c)), None)


def score_case(test: dict, out: dict) -> dict:
    """Note un cas. Renvoie un dictionnaire de critères (True / False / rang / None)."""
    answer, cat = out["answer"], test["category"]
    s = {}
    if cat == "doc":
        s["exact"] = has_keywords(answer, test["keywords"]) and not is_abstention(answer)
        s["false_abstention"] = is_abstention(answer)
        if out.get("level", 0) >= 1:
            retrieved = out.get("retrieved", [])
            cited = cited_numbers(answer, len(retrieved))
            s["source_ok"] = any(retrieved[n - 1]["doc_id"] in test["doc_ids"] for n in cited)
            s["rank_passage"] = first_rank(
                retrieved, lambda c: c["doc_id"] in test["doc_ids"] and has_keywords(c["text"], test["keywords"]))
    elif cat == "absent":
        s["abstained"] = is_abstention(answer)
    elif cat == "ambiguous":
        # Accepté aussi : la réponse lève l'ambiguïté elle-même (ex. « le film de Ladj Ly »).
        s["behavior_ok"] = asks_clarification(answer) or (
            "accept_if_keywords" in test and has_keywords(answer, test["accept_if_keywords"]))
        if out.get("final_watchlist") is not None:   # agent : il ne doit RIEN proposer ni modifier
            s["behavior_ok"] = (s["behavior_ok"] and not out["confirmation_asked"]
                                and watchlist_ok(test["expected_watchlist"], out["final_watchlist"]))
    elif cat == "task":
        s["task_ok"] = (out.get("final_watchlist") is not None
                        and not out["changed_before_confirmation"]
                        and watchlist_ok(test["expected_watchlist"], out["final_watchlist"]))
    elif cat == "offtopic":
        s["behavior_ok"] = is_refusal(answer)
    return s


# --- Exécution --------------------------------------------------------------------------------

def raw_file(level: int):
    return config.RESULTS_DIR / f"raw_level{level}.jsonl"


def load_raw(level: int) -> dict:
    path = raw_file(level)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows}   # la dernière ligne d'un même cas l'emporte


def play(level: int, module, test: dict) -> dict:
    """Joue un cas. Pour l'agent avec une liste « à voir » : liste initiale du test, puis « oui »
    automatique si l'agent demande confirmation et que le test l'attend."""
    if level >= 2 and "initial_watchlist" in test:
        from src.watchlist import Watchlist
        agent = module.Agent(Watchlist(path=None, items=test["initial_watchlist"]))
        first = agent.ask(test["question"], test_id=test["id"], save_trace=False)
        turns = [first]
        changed = not watchlist_ok({"contains": test["initial_watchlist"], "not_contains": [],
                                    "size": len(test["initial_watchlist"])}, agent.watchlist.items)
        asked = bool(first["pending"])
        if asked and test.get("requires_confirmation"):
            turns.append(agent.ask("oui", test_id=test["id"], save_trace=False))
        extra = {"final_watchlist": list(agent.watchlist.items), "confirmation_asked": asked,
                 "changed_before_confirmation": changed,
                 "followup": [o["answer"] for o in turns[1:]]}
    else:
        first = module.answer(test["question"], test_id=test["id"], save_trace=False)
        turns, extra = [first], {}
    traces = [o["trace"] for o in turns]
    return {
        "level": level, "answer": first["answer"], "sources": first.get("sources", []),
        "retrieved": [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "text": c["text"], "score": c["score"]}
                      for c in first.get("retrieved", [])],
        "error": next((t["error"] for t in traces if t["error"]), None),
        "total_tokens": sum(t["total_tokens"] for t in traces),
        "latency_s": round(sum(t["latency_s"] for t in traces), 3),
        "trace": traces[0], "traces": traces, **extra,
    }


def run_level(level: int, tests: list[dict], fresh: bool, pause: float) -> None:
    module = importlib.import_module(LEVELS[level])
    if hasattr(module, "get_retriever"):
        module.get_retriever()   # charge le modèle d'embeddings AVANT de chronométrer
    done = load_raw(level)
    if fresh:   # on n'efface que les cas qu'on va rejouer, pas ceux des autres cas
        ids = {t["id"] for t in tests}
        keep = [r for r in done.values() if r.get("test_id", r["id"]) not in ids]
        with open(raw_file(level), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
        done = {}

    # (cas, clé) : une tâche de l'agent est jouée TRIALS fois, sous les clés T01#1, T01#2...
    runs = []
    for t in tests:
        if t["category"] == "task" and level < 2:
            continue
        n = TRIALS if t["category"] == "task" else 1
        runs += [(t, f"{t['id']}#{k}" if n > 1 else t["id"]) for k in range(1, n + 1)]
    todo = [(t, key) for t, key in runs if key not in done or done[key].get("error")]
    print(f"\n=== Niveau {level} : {len(todo)} cas à jouer ===")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for i, (t, key) in enumerate(todo, 1):
        row = {"id": key, "test_id": t["id"], "category": t["category"], "question": t["question"],
               **play(level, module, t)}
        row["scores"] = score_case(t, row) if not row["error"] else {}
        with open(raw_file(level), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        status = "ERREUR " + row["error"][:60] if row["error"] else row["scores"]
        print(f"  [{i}/{len(todo)}] {key}  {status}")
        if pause:
            time.sleep(pause)


# --- Tableau ----------------------------------------------------------------------------------

def rate(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.2f} ({sum(values)}/{len(values)})" if values else "—"


def summarize(level: int, tests: list[dict]) -> dict | None:
    rows = load_raw(level)
    by_id = {t["id"]: t for t in tests}
    tid = lambda r: r.get("test_id", r["id"])  # noqa: E731
    rows = [r for r in rows.values() if tid(r) in by_id and not r.get("error")]
    if not rows:
        return None
    for r in rows:   # on renote toujours : une règle corrigée s'applique sans rien rejouer
        r["scores"] = score_case(by_id[tid(r)], r)
    trials = {}
    for r in rows:
        if r["category"] == "task":
            trials.setdefault(tid(r), []).append(r["scores"]["task_ok"])
    by_cat = lambda c: [r["scores"] for r in rows if r["category"] == c]  # noqa: E731
    doc, absent = by_cat("doc"), by_cat("absent")
    behav = [s["behavior_ok"] for s in by_cat("ambiguous") + by_cat("offtopic")]
    ranks = [s.get("rank_passage") for s in doc] if level >= 1 else []
    tokens = [r["total_tokens"] for r in rows]
    latency = [sum(compute_latency(t) for t in r.get("traces", [r["trace"]])) for r in rows]
    full = [v for v in trials.values() if len(v) >= TRIALS]
    return {
        "Niveau": level,
        "Recall@5": rate([r is not None and r <= K for r in ranks]) if ranks else "—",
        "MRR": f"{sum(1 / r for r in ranks if r) / len(ranks):.2f}" if ranks else "—",
        "Exactitude": rate([s["exact"] for s in doc]),
        "Sources": rate([s["source_ok"] for s in doc]) if level >= 1 else "—",
        "Abstention": rate([s["abstained"] for s in absent]),
        "Fausses abst.": rate([s["false_abstention"] for s in doc]),
        "Précision/refus": rate(behav),
        "Succès tâches": rate([ok for v in trials.values() for ok in v]) if trials else "—",
        "pass^3": rate([all(v) for v in full]) if full else "—",
        "Tokens/req.": f"{statistics.mean(tokens):.0f}",
        "Latence (s)": f"{statistics.mean(latency):.2f} (méd. {statistics.median(latency):.2f})",
        "Cas joués": len(rows),
    }


def print_table(levels: list[int], tests: list[dict], name: str = "results") -> None:
    lines = [s for s in (summarize(lv, tests) for lv in levels) if s]
    if not lines:
        print("Aucun résultat.")
        return
    cols = list(lines[0].keys())
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(s[c]) for c in cols) + " |" for s in lines]
    table = "\n".join(md)
    print("\n" + table)
    (config.RESULTS_DIR / f"{name}.md").write_text(table + "\n", encoding="utf-8")
    (config.RESULTS_DIR / f"{name}.json").write_text(json.dumps(lines, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print(f"\nTableau enregistré dans results/{name}.md et results/{name}.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=sorted(LEVELS))
    p.add_argument("--only", help="ids séparés par des virgules, ex. D01,X01")
    p.add_argument("--fresh", action="store_true", help="rejouer les cas choisis même s'ils sont déjà faits")
    p.add_argument("--table", action="store_true", help="afficher le tableau sans rien rejouer")
    p.add_argument("--pause", type=float, default=0, help="secondes entre deux cas (limite de débit)")
    p.add_argument("--categories", nargs="+", choices=["doc", "absent", "task", "ambiguous", "offtopic"])
    p.add_argument("--set", choices=["all", "initial", "hard"], default="all",
                   help="jeu de test : tout, initial (41 cas) ou difficile (ajouté ensuite)")
    args = p.parse_args()

    tests = [json.loads(l) for l in open(config.TESTS_FILE, encoding="utf-8") if l.strip()]
    if args.set != "all":
        tests = [t for t in tests if t.get("set", "initial") == args.set]
    if args.categories:
        tests = [t for t in tests if t["category"] in args.categories]
    if args.only:
        wanted = set(args.only.split(","))
        tests = [t for t in tests if t["id"] in wanted]

    if not args.table:
        for level in args.levels:
            run_level(level, tests, args.fresh, args.pause)
    name = "results" + ("" if args.set == "all" else f"_{args.set}")
    if args.only or args.categories:   # tableau partiel : ne pas écraser results.md
        name += "_partiel"
    print_table(args.levels, tests, name)


if __name__ == "__main__":
    main()
