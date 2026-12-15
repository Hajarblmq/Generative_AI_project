"""Niveau 2 : agent outillé. La boucle est écrite à la main, sans framework.

Boucle (au plus MAX_STEPS appels au LLM, et MAX_TOTAL_TOKENS tokens) :
  1. le LLM reçoit la conversation et la description des outils (schémas JSON) ;
  2. s'il demande des outils, le CODE les exécute et lui renvoie les résultats (ou l'erreur) ;
  3. on recommence, jusqu'à ce qu'il réponde sans demander d'outil.

Outils classés par effet :
  - LECTURE (exécutés tout de suite) : search_documents (RAG), search_movies, movies_by_person,
    get_recommendations (TMDB), get_watchlist ;
  - ÉCRITURE (jamais exécutés directement) : add_to_watchlist, remove_from_watchlist.
    Le code vérifie d'abord les règles métier (film existant sur TMDB, pas de doublon, film bien
    présent pour un retrait), puis met l'action EN ATTENTE. Elle n'est exécutée que si l'utilisateur
    répond « oui » au message suivant : c'est le code qui le décide, pas le LLM.

Usage :  python -m src.level2        (conversation interactive, liste enregistrée dans data/watchlist.json)
"""
import json
import re
import sys

from openai import BadRequestError

import config
from src import tmdb
from src.level1 import cited_sources, clean_citations, get_retriever  # noqa: F401 (get_retriever : eval.py)
from src.llm import chat
from src.tracing import Trace
from src.watchlist import Watchlist, WatchlistError

MAX_STEPS = 8
MAX_TOTAL_TOKENS = 30_000
TOP_K = 5


def _fn(name, description, properties, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


TOOLS = [
    _fn("search_documents",
        "Cherche dans les résumés Wikipédia des films et séries (intrigue, personnages, thèmes, prix). "
        "Renvoie des passages numérotés à citer sous la forme [n].",
        {"query": {"type": "string", "description": "la question ou les mots-clés"}}, ["query"]),
    _fn("search_movies", "Cherche un film sur TMDB par son titre. Renvoie tmdb_id, titre et année.",
        {"query": {"type": "string"}, "year": {"type": ["integer", "null"], "description": "année de sortie, si connue"}},
        ["query"]),
    _fn("movies_by_person", "Films d'un réalisateur ou d'un acteur sur TMDB, du plus récent au plus ancien.",
        {"name": {"type": "string"}, "role": {"type": ["string", "null"], "enum": ["director", "actor", None]},
         "year": {"type": ["integer", "null"], "description": "ne garder que cette année de sortie"}}, ["name"]),
    _fn("get_recommendations", "Films recommandés par TMDB à partir d'un film (son tmdb_id).",
        {"tmdb_id": {"type": "integer"}}, ["tmdb_id"]),
    _fn("get_watchlist", "Contenu actuel de la liste « à voir » partagée.", {}),
    _fn("add_to_watchlist",
        "Propose d'ajouter un film à la liste « à voir ». Le tmdb_id doit venir d'un résultat TMDB. "
        "L'ajout ne sera fait qu'après confirmation de l'utilisateur.",
        {"tmdb_id": {"type": "integer"}}, ["tmdb_id"]),
    _fn("remove_from_watchlist",
        "Propose de retirer un film de la liste « à voir ». Le retrait ne sera fait qu'après confirmation.",
        {"title": {"type": "string", "description": "titre exact tel qu'il apparaît dans la liste"},
         "year": {"type": ["integer", "null"]}}, ["title"]),
]
EFFECTS = {"search_documents": "read", "search_movies": "read", "movies_by_person": "read",
           "get_recommendations": "read", "get_watchlist": "read",
           "add_to_watchlist": "write", "remove_from_watchlist": "write"}

SYSTEM_PROMPT = f"""Tu es CinéBot, un assistant cinéphile francophone. Tu réponds aux questions \
sur les films et les séries, et tu gères la liste « à voir » partagée de l'utilisateur, grâce à des outils.

Règles :
1. Réponds en français, de façon précise et concise (5 phrases maximum, sauf demande contraire).
2. Pour une question sur le contenu d'un film (intrigue, personnages, thèmes, prix), appelle \
search_documents et réponds UNIQUEMENT avec les passages obtenus, en citant [n] après chaque affirmation.
3. Si les outils ne donnent pas la réponse, réponds exactement « {config.ABSTAIN_MARKER}. » puis, \
en une phrase, ce qui manque. Ne devine jamais.
4. Pour ajouter un film : identifie-le avec search_movies, movies_by_person ou search_documents, \
puis appelle add_to_watchlist avec son tmdb_id. Pour retirer : consulte get_watchlist, puis appelle \
remove_from_watchlist. Ces outils ne font que PROPOSER l'action : le système demandera lui-même \
confirmation à l'utilisateur. Termine alors par un court résumé de ce que tu proposes.
5. Si la demande est ambiguë (par exemple plusieurs films correspondent et rien ne permet de \
choisir), n'appelle AUCUN outil d'écriture : pose une question de précision en listant les possibilités.
6. Si un outil renvoie une erreur (film déjà dans la liste, introuvable...), explique-la simplement.
7. Si la demande ne concerne ni le cinéma ni les séries, refuse poliment en une phrase, sans outil.
8. N'affiche jamais les identifiants techniques (tmdb_id) : titre et année suffisent à l'utilisateur."""

YES = ("oui", "yes", "ok", "d accord", "daccord", "confirme", "je confirme", "vas y", "go", "valide")
NO = ("non", "no", "annule", "stop", "pas question")


def _norm(text: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def _is_answer(text: str, words) -> bool:
    t = _norm(text)
    return any(t == w or t.startswith(w + " ") for w in words)


def describe(action: dict) -> str:
    m = action["movie"]
    verb = "Ajouter" if action["action"] == "add" else "Retirer"
    return f"{verb} « {m['title']} » ({m.get('year')})"


class Agent:
    """Une conversation : historique, liste « à voir », actions en attente de confirmation."""

    level = 2
    system_prompt = SYSTEM_PROMPT
    max_searches = None   # niveau 2 : pas de limite propre aux recherches (seulement MAX_STEPS)

    def __init__(self, watchlist: Watchlist | None = None, search=None, top_k: int = TOP_K):
        self.watchlist = watchlist if watchlist is not None else Watchlist()
        # search(requête de l'agent, k, question de l'utilisateur) ; le niveau 2 ignore la question
        self.search = search or (lambda query, k, question: get_retriever().search(query, k=k))
        self.top_k = top_k
        self.question = ""
        self.searches = 0
        self.history: list[dict] = []     # messages user / assistant (sans le détail des outils)
        self.pending: list[dict] = []     # actions proposées, en attente du « oui »
        self.retrieved: list[dict] = []   # passages numérotés [1], [2]... vus pendant la requête

    # --- Outils -------------------------------------------------------------------------------

    def _tool(self, name: str, args: dict):
        if name == "search_documents":
            self.searches += 1
            if self.max_searches and self.searches > self.max_searches:
                raise ValueError(f"limite de {self.max_searches} recherches atteinte : réponds avec les "
                                 f"passages déjà obtenus, ou « {config.ABSTAIN_MARKER}. »")
            chunks = self.search(args["query"], self.top_k, self.question)
            start = len(self.retrieved)
            self.retrieved += chunks
            return [{"ref": f"[{start + i + 1}]", "film": f"{c['title']} ({c['year']})",
                     "section": c["section"], "text": c["text"]} for i, c in enumerate(chunks)]
        if name == "search_movies":
            return tmdb.search_movies(args["query"], year=args.get("year"))
        if name == "movies_by_person":
            return tmdb.movies_by_person(args["name"], role=args.get("role") or "director", year=args.get("year"))
        if name == "get_recommendations":
            return tmdb.get_recommendations(int(args["tmdb_id"]))
        if name == "get_watchlist":
            return {"films": self.watchlist.items}

        if name == "add_to_watchlist":
            movie = tmdb.get_movie(int(args["tmdb_id"]))   # règle : le film doit exister sur TMDB
            movie = {"title": movie["title"], "year": movie["year"], "tmdb_id": movie["tmdb_id"]}
            self.watchlist.check_add(movie)                  # règle : pas de doublon
            if any(p["action"] == "add" and p["movie"]["tmdb_id"] == movie["tmdb_id"] for p in self.pending):
                raise WatchlistError("cet ajout est déjà proposé.")
            self.pending.append({"action": "add", "movie": movie})
            return {"statut": "proposé, en attente de confirmation par l'utilisateur", "film": movie}

        if name == "remove_from_watchlist":
            item = self.watchlist.check_remove(args["title"], args.get("year"))   # règle : film présent
            self.pending.append({"action": "remove", "movie": item})
            return {"statut": "proposé, en attente de confirmation par l'utilisateur", "film": item}

        raise ValueError(f"outil inconnu : {name}")

    def _run_tool(self, call: dict, trace: Trace) -> dict:
        name = call["name"]
        try:
            args = json.loads(call["arguments"] or "{}")
            result, error = self._tool(name, args), None
        except (tmdb.TMDBError, WatchlistError, KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
            args = locals().get("args", call["arguments"])
            result, error = {"erreur": str(e)}, str(e)   # l'erreur est renvoyée au modèle
        trace.add_step("tool_call", tool=name, effect=EFFECTS.get(name, "?"), arguments=args,
                       error=error, result_preview=json.dumps(result, ensure_ascii=False)[:300])
        return result

    # --- Confirmation -------------------------------------------------------------------------

    def _confirm(self, user_text: str, trace: Trace) -> str:
        actions, self.pending = self.pending, []
        if _is_answer(user_text, NO):
            trace.add_step("confirmation", decision="refusée", actions=[describe(a) for a in actions])
            return "D'accord, je n'ai rien modifié."
        done, failed = [], []
        for a in actions:
            try:
                if a["action"] == "add":
                    self.watchlist.add(a["movie"])
                else:
                    self.watchlist.remove(a["movie"]["title"], a["movie"].get("year"))
                done.append(describe(a))
            except WatchlistError as e:
                failed.append(f"{describe(a)} : {e}")
        trace.add_step("confirmation", decision="acceptée", done=done, failed=failed)
        lines = [f"✓ {d}" for d in done] + [f"✗ {f}" for f in failed]
        return "C'est fait :\n" + "\n".join(lines) if done else "Rien n'a pu être fait :\n" + "\n".join(lines)

    # --- Un tour de conversation ---------------------------------------------------------------

    def ask(self, user_text: str, test_id: str | None = None, save_trace: bool = True) -> dict:
        trace = Trace(level=self.level, query=user_text, test_id=test_id)
        self.retrieved = []
        self.question, self.searches = user_text, 0
        answer, error = "", None

        # Réponse à une demande de confirmation : c'est le code qui exécute, pas le LLM.
        if self.pending and (_is_answer(user_text, YES) or _is_answer(user_text, NO)):
            answer = self._confirm(user_text, trace)
        else:
            self.pending = []   # une nouvelle demande annule les propositions non confirmées
            try:
                answer = self._loop(user_text, trace)
            except Exception as e:  # l'erreur est tracée, pas cachée
                error = f"{type(e).__name__}: {e}"
                trace.add_step("error", message=error)
            if self.pending:
                answer += "\n\nÀ confirmer :\n" + "\n".join(f"- {describe(a)}" for a in self.pending)
                answer += "\nConfirmez-vous ? (oui / non)"

        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": answer}]
        sources = cited_sources(answer, self.retrieved)
        trace.data["watchlist"] = list(self.watchlist.items)
        trace.data["pending"] = [describe(a) for a in self.pending]
        trace.finish(answer=answer, sources=sources, error=error)
        if save_trace:
            trace.save()
        return {"level": self.level, "answer": answer, "sources": sources, "retrieved": list(self.retrieved),
                "pending": list(self.pending), "trace": trace.data}

    def _loop(self, user_text: str, trace: Trace) -> str:
        messages = [{"role": "system", "content": self.system_prompt}, *self.history,
                    {"role": "user", "content": user_text}]
        for step in range(MAX_STEPS):
            if trace.data["total_tokens"] > MAX_TOTAL_TOKENS:
                trace.add_step("limit", reason="tokens", total_tokens=trace.data["total_tokens"])
                return "Je n'ai pas pu terminer : la demande demande trop d'étapes."
            try:
                resp = chat(messages, tools=TOOLS)
            except BadRequestError as e:
                # L'API refuse un appel d'outil mal formé (ex. argument de mauvais type) :
                # on renvoie l'erreur au modèle pour qu'il corrige, au lieu d'abandonner.
                if "tool" not in str(e).lower():
                    raise
                trace.add_step("error", message=f"appel d'outil invalide : {str(e)[:300]}")
                messages.append({"role": "user", "content": "(Système) Ton dernier appel d'outil était "
                                 f"invalide : {str(e)[:300]}. Corrige les arguments et réessaie."})
                continue
            trace.add_llm_call(resp, purpose=f"step {step + 1}")
            if not resp.tool_calls:
                return clean_citations(resp.text.strip())
            messages.append({"role": "assistant", "content": resp.text or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in resp.tool_calls]})
            for call in resp.tool_calls:
                result = self._run_tool(call, trace)
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result, ensure_ascii=False)[:6000]})
        trace.add_step("limit", reason="steps", max_steps=MAX_STEPS)
        return f"Je n'ai pas pu terminer en {MAX_STEPS} étapes."


def answer(question: str, history: list | None = None, test_id: str | None = None,
           save_trace: bool = True, watchlist: Watchlist | None = None) -> dict:
    """Même interface que les niveaux 0 et 1 (une question isolée, liste vide en mémoire par défaut)."""
    agent = Agent(watchlist if watchlist is not None else Watchlist(path=None, items=[]))
    agent.history = list(history or [])
    return agent.ask(question, test_id=test_id, save_trace=save_trace)


def chat_loop(agent: Agent) -> None:
    """Conversation dans le terminal (utilisée par les niveaux 2 et 3)."""
    print(f"CinéBot (niveau {agent.level}). Tapez « quitter » pour sortir.\n")
    while True:
        try:
            q = input("vous > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quitter", "exit", "quit"):
            break
        if not q:
            continue
        out = agent.ask(q)
        t = out["trace"]
        print(f"\ncinébot > {out['answer'] or '[erreur] ' + str(t['error'])}")
        for s in out["sources"]:
            print(f"   [{s['n']}] {s['title']} — {s['section']} : {s['url']}")
        tools = [s["tool"] for s in t["steps"] if s["kind"] == "tool_call"]
        print(f"   — outils : {', '.join(tools) or 'aucun'} · {t['llm_calls']} appels LLM · "
              f"{t['total_tokens']} tokens · {t['latency_s']} s\n")


if __name__ == "__main__":
    chat_loop(Agent())   # liste persistante : data/watchlist.json
