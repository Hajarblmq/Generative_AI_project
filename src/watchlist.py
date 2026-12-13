"""La liste « à voir » partagée, et ses RÈGLES MÉTIER, vérifiées par le code (pas par le LLM).

Règles :
- un film est identifié par son titre et son année ;
- pas de doublon : ajouter un film déjà présent est refusé ;
- on ne peut retirer qu'un film réellement présent dans la liste ;
- la liste ne dépasse pas MAX_SIZE films.

La liste est un fichier JSON (data/watchlist.json). Pour l'évaluation, on peut créer une liste
en mémoire seulement (path=None), initialisée avec le contenu prévu par le cas de test.
"""
import json
import re
import unicodedata

import config

WATCHLIST_FILE = config.DATA_DIR / "watchlist.json"
MAX_SIZE = 100


class WatchlistError(Exception):
    """Une règle métier n'est pas respectée : le message est renvoyé au LLM."""


def _norm(title: str) -> str:
    t = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def same_movie(a: dict, b: dict) -> bool:
    if a.get("tmdb_id") and b.get("tmdb_id"):
        return a["tmdb_id"] == b["tmdb_id"]
    return _norm(a["title"]) == _norm(b["title"]) and a.get("year") == b.get("year")


class Watchlist:
    def __init__(self, path=WATCHLIST_FILE, items: list[dict] | None = None):
        self.path = path
        if items is not None:
            self.items = [dict(i) for i in items]
        elif path and path.exists():
            self.items = json.loads(path.read_text(encoding="utf-8"))
        else:
            self.items = []

    def _save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.items, ensure_ascii=False, indent=2), encoding="utf-8")

    def find(self, title: str, year: int | None = None) -> list[dict]:
        """Films de la liste dont le titre correspond (et l'année, si elle est donnée)."""
        return [i for i in self.items
                if _norm(i["title"]) == _norm(title) and (year is None or i.get("year") == year)]

    # --- Vérifications (appelées AVANT de demander la confirmation) ---------------------------

    def check_add(self, movie: dict) -> None:
        if any(same_movie(movie, i) for i in self.items):
            raise WatchlistError(f"« {movie['title']} » ({movie.get('year')}) est déjà dans la liste.")
        if len(self.items) >= MAX_SIZE:
            raise WatchlistError(f"la liste est pleine ({MAX_SIZE} films).")

    def check_remove(self, title: str, year: int | None = None) -> dict:
        matches = self.find(title, year)
        if not matches:
            raise WatchlistError(f"« {title} » n'est pas dans la liste.")
        if len(matches) > 1:
            raise WatchlistError(f"plusieurs films « {title} » dans la liste : préciser l'année.")
        return matches[0]

    # --- Actions (appelées SEULEMENT après la confirmation de l'utilisateur) -------------------

    def add(self, movie: dict) -> None:
        self.check_add(movie)   # on revérifie : la liste a pu changer entre-temps
        self.items.append({k: movie[k] for k in ("title", "year", "tmdb_id") if movie.get(k) is not None})
        self._save()

    def remove(self, title: str, year: int | None = None) -> dict:
        item = self.check_remove(title, year)
        self.items.remove(item)
        self._save()
        return item
