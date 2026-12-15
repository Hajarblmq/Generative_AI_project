"""Niveau 1 : RAG. Le LLM répond UNIQUEMENT à partir des passages retrouvés, et cite ses sources.

Déroulé d'une requête :
  1. recherche : les K morceaux les plus proches de la question (src/retriever.py) ;
  2. prompt : les morceaux sont numérotés [1]..[K] et placés avant la question ;
  3. réponse : le LLM doit citer [n] après chaque affirmation, ou répondre « Je ne sais pas »
     si les passages ne contiennent pas la réponse (abstention) ;
  4. sources : on garde les passages effectivement cités par le LLM (titre, section, lien).

Les règles de comportement (précision, hors sujet, pas d'action sur la liste) sont les mêmes
qu'au niveau 0 : la comparaison mesure l'apport des documents, pas celui du prompt.

Usage :  python -m src.level1 "Quel objet Cobb fait-il tourner à la fin d'Inception ?"
"""
import re
import sys

import config
from src.llm import chat
from src.tracing import Trace

TOP_K = 5

SYSTEM_PROMPT = f"""Tu es CinéBot, un assistant cinéphile francophone. Tu réponds aux questions \
sur les films et les séries : intrigue, personnages, thèmes, réalisateurs, recommandations.

Avant chaque question, tu reçois des PASSAGES numérotés [1], [2]... extraits de Wikipédia.

Règles :
1. Réponds en français, de façon précise et concise (5 phrases maximum, sauf demande contraire).
2. Utilise UNIQUEMENT les passages fournis, jamais tes connaissances personnelles. \
Après chaque affirmation, cite le ou les passages qui la justifient, par exemple [2] ou [1][3].
3. Si les passages ne contiennent pas la réponse, réponds exactement « {config.ABSTAIN_MARKER}. » \
puis, en une phrase, ce qui manque. Ne devine pas, même si tu crois connaître la réponse.
4. Tu ne peux ni consulter une base de données, ni modifier la liste « à voir ». \
Si on te le demande, explique que tu ne peux pas le faire.
5. Si la demande est ambiguë (par exemple, plusieurs films portent le même titre), \
pose une question de précision au lieu de deviner.
6. Si la demande ne concerne ni le cinéma ni les séries, refuse poliment en une phrase, sans citer de passage."""

_retriever = None


def get_retriever():
    """Charge l'index une seule fois (le chargement du modèle prend quelques secondes)."""
    global _retriever
    if _retriever is None:
        from src.retriever import Retriever
        _retriever = Retriever()
    return _retriever


def format_passages(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, start=1))


# Citations acceptées : [2] et aussi le format propre à gpt-oss, 【2】 ou 【2†L1-L4】.
CITATION_RE = re.compile(r"[\[【](\d+)(?:†[^\]】]*)?[\]】]")


def clean_citations(answer: str) -> str:
    """Ramène toutes les citations au format [n]."""
    return CITATION_RE.sub(lambda m: f"[{m.group(1)}]", answer)


def cited_numbers(answer: str, k: int) -> list[int]:
    """Numéros des passages cités dans la réponse, sans doublon, dans l'ordre (entre 1 et k)."""
    numbers = []
    for n in CITATION_RE.findall(answer):
        n = int(n)
        if 1 <= n <= k and n not in numbers:
            numbers.append(n)
    return numbers


def cited_sources(answer: str, chunks: list[dict]) -> list[dict]:
    """Les passages réellement cités dans la réponse, avec titre, section et lien."""
    numbers = cited_numbers(answer, len(chunks))
    return [
        {"n": n, "chunk_id": chunks[n - 1]["chunk_id"], "doc_id": chunks[n - 1]["doc_id"],
         "title": chunks[n - 1]["title"], "section": chunks[n - 1]["section"], "url": chunks[n - 1]["url"]}
        for n in numbers
    ]


def answer(question: str, history: list | None = None, test_id: str | None = None,
           save_trace: bool = True, k: int = TOP_K) -> dict:
    trace = Trace(level=1, query=question, test_id=test_id)
    text, sources, retrieved, error = "", [], [], None

    try:
        retrieved = get_retriever().search(question, k=k)
        trace.add_step("retrieval", k=k,
                       results=[{"chunk_id": c["chunk_id"], "score": c["score"]} for c in retrieved])

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += history or []
        messages.append({"role": "user",
                         "content": f"PASSAGES :\n\n{format_passages(retrieved)}\n\nQUESTION : {question}"})

        resp = chat(messages)
        trace.add_llm_call(resp, purpose="answer")
        text = clean_citations(resp.text.strip())
        sources = cited_sources(text, retrieved)
    except Exception as e:  # l'erreur est tracée, pas cachée
        error = f"{type(e).__name__}: {e}"
        trace.add_step("error", message=error)

    trace.finish(answer=text, sources=sources, error=error)
    if save_trace:
        trace.save()
    return {"level": 1, "answer": text, "sources": sources, "retrieved": retrieved, "trace": trace.data}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Quel objet Cobb fait-il tourner à la fin d'Inception ?"
    out = answer(q)
    t = out["trace"]
    print(out["answer"] or f"[erreur] {t['error']}")
    if out["sources"]:
        print("\nSources :")
        for s in out["sources"]:
            print(f"  [{s['n']}] {s['title']} — {s['section']} : {s['url']}")
    print(f"\n— {t['total_tokens']} tokens · {t['latency_s']} s · modèle {t['model']}")
