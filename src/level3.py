"""Niveau 3 : l'agent du niveau 2, avec le RAG AVANCÉ (recherche hybride + reranking).

Seul l'outil search_documents change : il passe par src/advanced_retriever.py (mode « rerank »)
et renvoie TOP_K = 3 passages au lieu de 5. Pari de l'extension : le reranker classe assez bien
pour qu'envoyer moins de passages au LLM (donc moins de tokens) ne coûte pas d'exactitude.
Tout le reste (outils TMDB, liste « à voir », confirmation, règles) est identique au niveau 2 :
la comparaison 2 → 3 mesure donc l'apport du RAG avancé, et rien d'autre.

Usage :  python -m src.level3        (conversation interactive)
"""
from src import level2
from src.watchlist import Watchlist

TOP_K = 3

_retriever = None


def get_retriever():
    """Charge l'index, BM25 et le reranker une seule fois (eval.py l'appelle avant de chronométrer)."""
    global _retriever
    if _retriever is None:
        from src.advanced_retriever import AdvancedRetriever, get_reranker
        _retriever = AdvancedRetriever()
        get_reranker()
    return _retriever


def _search(query: str, k: int) -> list[dict]:
    return get_retriever().search(query, k=k, mode="rerank")


class Agent(level2.Agent):
    level = 3

    def __init__(self, watchlist: Watchlist | None = None):
        super().__init__(watchlist, search=_search, top_k=TOP_K)


def answer(question: str, history: list | None = None, test_id: str | None = None,
           save_trace: bool = True, watchlist: Watchlist | None = None) -> dict:
    agent = Agent(watchlist if watchlist is not None else Watchlist(path=None, items=[]))
    agent.history = list(history or [])
    return agent.ask(question, test_id=test_id, save_trace=save_trace)


if __name__ == "__main__":
    level2.chat_loop(Agent())
