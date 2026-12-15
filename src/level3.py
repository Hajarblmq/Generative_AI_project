"""Niveau 3 : l'agent du niveau 2, avec le RAG AVANCÉ (recherche hybride + reranking).

Version 1 (résultats : results/raw_level3_v1.jsonl) : seul search_documents changeait (mode
« rerank », 3 passages au lieu de 5). Le diagnostic de ses 3 échecs a montré 3 causes, sans lien
avec le reranker lui-même :
  - D07 : l'agent a reformulé sa recherche EN ANGLAIS (corpus français) → mauvais passages ;
  - H12 : question sur un peintre jugée « hors cinéma » → refus ;
  - HX3 : 8 recherches d'affilée sur une information absente, jusqu'à la limite d'étapes.

Version 2 (actuelle) : trois corrections, une par cause.
  1. search_documents cherche avec la requête de l'agent ET la question de l'utilisateur ;
     le reranker garde pour chaque passage sa meilleure note (AdvancedRetriever.search_multi).
  2. Règles ajoutées au prompt : requêtes en français ; les coulisses, inspirations et références
     d'un film font partie du cinéma.
  3. Au plus MAX_SEARCHES recherches par question ; au-delà, l'outil renvoie une erreur qui
     demande de répondre avec ce qui est déjà trouvé, ou « Je ne sais pas ».
Le reste (outils TMDB, liste « à voir », confirmation, règles métier) est identique au niveau 2.

Usage :  python -m src.level3        (conversation interactive)
"""
import config
from src import level2
from src.watchlist import Watchlist

TOP_K = 3
MAX_SEARCHES = 3

SYSTEM_PROMPT = level2.SYSTEM_PROMPT + f"""
9. Rédige les requêtes de search_documents en français, avec les mots de la question.
10. Les coulisses, inspirations, références, analyses et adaptations d'un film ou d'une série \
(peintre, roman, musique, tournage...) font partie du cinéma : ce n'est pas hors sujet.
11. Au plus {MAX_SEARCHES} recherches par question. Si elles ne donnent pas la réponse, \
réponds « {config.ABSTAIN_MARKER}. » au lieu de chercher encore."""

_retriever = None


def get_retriever():
    """Charge l'index, BM25 et le reranker une seule fois (eval.py l'appelle avant de chronométrer)."""
    global _retriever
    if _retriever is None:
        from src.advanced_retriever import AdvancedRetriever, get_reranker
        _retriever = AdvancedRetriever()
        get_reranker()
    return _retriever


def _search(query: str, k: int, question: str = "") -> list[dict]:
    return get_retriever().search_multi([question, query], k=k)


class Agent(level2.Agent):
    level = 3
    system_prompt = SYSTEM_PROMPT
    max_searches = MAX_SEARCHES

    def __init__(self, watchlist: Watchlist | None = None):
        super().__init__(watchlist, search=_search, top_k=TOP_K)


def answer(question: str, history: list | None = None, test_id: str | None = None,
           save_trace: bool = True, watchlist: Watchlist | None = None) -> dict:
    agent = Agent(watchlist if watchlist is not None else Watchlist(path=None, items=[]))
    agent.history = list(history or [])
    return agent.ask(question, test_id=test_id, save_trace=save_trace)


if __name__ == "__main__":
    level2.chat_loop(Agent())
