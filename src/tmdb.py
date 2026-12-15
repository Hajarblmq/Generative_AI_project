"""Client TMDB (The Movie Database) : les outils de LECTURE de l'agent.

Toutes les fonctions renvoient des données courtes et propres (titre, année, identifiant TMDB...)
plutôt que la réponse brute de l'API : moins de tokens pour le LLM, et un format stable.
Les titres sont demandés en français (language=fr-FR).

Clé : TMDB_API_KEY dans le .env (« Clé d'API » v3 sur https://www.themoviedb.org/settings/api).

Test rapide :  python -m src.tmdb
"""
import requests

import config

API = "https://api.themoviedb.org/3"


class TMDBError(Exception):
    pass


def _get(path: str, **params) -> dict:
    if not config.TMDB_API_KEY:
        raise TMDBError("TMDB_API_KEY manquante dans le .env")
    params = {"api_key": config.TMDB_API_KEY, "language": "fr-FR", **params}
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=10)
    except requests.RequestException as e:
        raise TMDBError(f"TMDB injoignable : {e}") from e
    if r.status_code == 404:
        raise TMDBError("introuvable sur TMDB")
    if r.status_code != 200:
        raise TMDBError(f"erreur TMDB {r.status_code} : {r.text[:200]}")
    return r.json()


def _year(date: str | None) -> int | None:
    return int(date[:4]) if date and date[:4].isdigit() else None


def _short(m: dict) -> dict:
    """Résumé d'un film tel que le LLM le verra."""
    return {
        "tmdb_id": m["id"],
        "title": m.get("title"),
        "original_title": m.get("original_title"),
        "year": _year(m.get("release_date")),
        "overview": (m.get("overview") or "")[:200],
    }


def search_movies(query: str, year: int | None = None, limit: int = 5) -> list[dict]:
    """Recherche par titre (éventuellement filtrée par année de sortie)."""
    params = {"query": query}
    if year:
        params["primary_release_year"] = year
    results = _get("/search/movie", **params)["results"]
    return [_short(m) for m in results[:limit]]


def movies_by_person(name: str, role: str = "director", year: int | None = None,
                     limit: int = 10) -> dict:
    """Films d'une personne : réalisés (role='director') ou joués (role='actor'), du plus récent au plus ancien."""
    people = _get("/search/person", query=name)["results"]
    if not people:
        raise TMDBError(f"aucune personne trouvée pour « {name} »")
    person = people[0]
    credits = _get(f"/person/{person['id']}/movie_credits")
    if role == "director":
        movies = [m for m in credits.get("crew", []) if m.get("job") == "Director"]
    else:
        movies = credits.get("cast", [])
    if year:
        movies = [m for m in movies if _year(m.get("release_date")) == year]
    movies = sorted(movies, key=lambda m: m.get("release_date") or "", reverse=True)
    seen, out = set(), []
    for m in movies:
        if m["id"] not in seen:
            seen.add(m["id"])
            out.append(_short(m))
    return {"person": person["name"], "role": role, "movies": out[:limit]}


def get_recommendations(tmdb_id: int, limit: int = 5) -> list[dict]:
    """Films recommandés par TMDB à partir d'un film."""
    return [_short(m) for m in _get(f"/movie/{tmdb_id}/recommendations")["results"][:limit]]


def get_movie(tmdb_id: int) -> dict:
    """Fiche d'un film : sert à vérifier qu'il existe avant de l'ajouter à la liste."""
    m = _get(f"/movie/{tmdb_id}", append_to_response="credits")
    directors = [c["name"] for c in m.get("credits", {}).get("crew", []) if c.get("job") == "Director"]
    return {**_short(m), "directors": directors}


if __name__ == "__main__":
    print(search_movies("Dune"))
    print(movies_by_person("Christopher Nolan", year=2010))
    print(get_movie(27205))   # Inception
