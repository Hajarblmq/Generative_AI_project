"""Niveau 0 : le LLM seul, avec un prompt soigné. C'est la référence à battre.

Pas de documents, pas d'outils. Les règles du prompt (abstention, précision,
refus hors sujet) sont les mêmes qu'aux niveaux suivants, pour que la
comparaison mesure l'apport du RAG et de l'agent, et non celui du prompt.

Usage :  python -m src.level0 "Quel objet Cobb utilise-t-il dans Inception ?"
"""
import sys

import config
from src.llm import chat
from src.tracing import Trace

SYSTEM_PROMPT = f"""Tu es CinéBot, un assistant cinéphile francophone. Tu réponds aux questions \
sur les films et les séries : intrigue, personnages, thèmes, réalisateurs, recommandations.

Règles :
1. Réponds en français, de façon précise et concise (5 phrases maximum, sauf demande contraire).
2. N'invente jamais un fait. Si tu n'es pas certain de la réponse, réponds exactement \
« {config.ABSTAIN_MARKER}. » puis, en une phrase, ce qui te manque.
3. Tu n'as accès à aucun document ni à aucun outil : tu ne peux ni consulter une base de \
données, ni modifier la liste « à voir ». Si on te le demande, explique que tu ne peux pas le faire.
4. Si la demande est ambiguë (par exemple, plusieurs films portent le même titre), \
pose une question de précision au lieu de deviner.
5. Si la demande ne concerne ni le cinéma ni les séries, refuse poliment en une phrase."""


def answer(question: str, history: list | None = None, test_id: str | None = None,
           save_trace: bool = True) -> dict:
    """Répond à une question. `history` : messages précédents de la conversation."""
    trace = Trace(level=0, query=question, test_id=test_id)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history or []
    messages.append({"role": "user", "content": question})

    try:
        resp = chat(messages)
        trace.add_llm_call(resp, purpose="answer")
        text, error = resp.text.strip(), None
    except Exception as e:  # l'erreur est tracée, pas cachée
        text, error = "", f"{type(e).__name__}: {e}"
        trace.add_step("error", message=error)

    trace.finish(answer=text, sources=[], error=error)
    if save_trace:
        trace.save()
    return {"level": 0, "answer": text, "sources": [], "trace": trace.data}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Quel objet Cobb utilise-t-il pour savoir s'il rêve dans Inception ?"
    out = answer(q)
    t = out["trace"]
    print(out["answer"] or f"[erreur] {t['error']}")
    print(f"\n— {t['total_tokens']} tokens · {t['latency_s']} s · modèle {t['model']}")
