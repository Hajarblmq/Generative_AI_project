"""Construit le corpus du RAG à partir de Wikipédia FR (licence CC BY-SA 4.0).

Pour chaque film ou série de data/films.csv :
  1. cherche la page Wikipédia correspondante (ou utilise la colonne wiki_title si elle est remplie) ;
  2. récupère le texte brut de la page ;
  3. garde l'introduction et les sections utiles au RAG (synopsis, résumé, intrigue, thèmes...) ;
  4. écrit une ligne JSON par film dans data/corpus/corpus.jsonl.

Le script REPREND là où il s'est arrêté : les films déjà récupérés correctement sont gardés,
seuls les échecs et les pages douteuses sont retentés. Relancez-le jusqu'à ce qu'il n'y ait
plus d'échec. Pour tout reconstruire de zéro : --force.

data/corpus/resolution.csv indique la page retenue pour chaque film. Vérifiez les lignes dont
le statut n'est pas « ok ». Pour imposer une page, remplissez la colonne wiki_title de
data/films.csv avec le titre exact de la page Wikipédia, puis relancez.

Usage :
    python scripts/build_corpus.py               # construit ou complète le corpus
    python scripts/build_corpus.py --limit 5     # essai rapide sur 5 films
    python scripts/build_corpus.py --force       # tout retélécharger
"""
import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

API = "https://fr.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "CineBot/0.2 (projet etudiant IA generative; usage pedagogique)"}

# Sections gardées (début du titre de section, en minuscules et sans accents).
KEEP_SECTIONS = ("synopsis", "resume", "intrigue", "histoire", "trame", "scenario",
                 "themes", "theme", "analyse", "personnages", "univers")
SKIP_SECTIONS = ("histoire de la production", "scenario et developpement", "ecriture du scenario")

# Pages à ne jamais retenir pour un film : ce ne sont pas le film lui-même.
BAD_PAGE_WORDS = ("homonymie", "bande originale", "serie de films", "saga", "franchise", "saison",
                  "jeu video", "roman", "album", "chanson", "personnage", "liste ",
                  "comedie musicale", "manga", "bande dessinee", "magazine", "episode")

HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


class WikiError(Exception):
    pass


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s)).strip()


def api_get(params: dict, max_attempts: int = 6) -> dict:
    """Appel à l'API Wikipédia, en respectant les limites de débit (erreur 429)."""
    params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
    wait = 5
    for attempt in range(1, max_attempts + 1):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        except requests.RequestException as e:
            if attempt == max_attempts:
                raise WikiError(f"réseau : {e}")
            time.sleep(wait)
            wait *= 2
            continue

        if r.status_code == 429 or r.status_code >= 500:
            # Wikipédia indique souvent combien de secondes attendre.
            retry_after = r.headers.get("Retry-After", "")
            delay = int(retry_after) if retry_after.isdigit() else wait
            if attempt == max_attempts:
                raise WikiError(f"HTTP {r.status_code} (trop de requêtes), réessayez plus tard")
            print(f"      ... Wikipédia demande de ralentir, pause de {delay} s")
            time.sleep(delay)
            wait = min(wait * 2, 120)
            continue

        r.raise_for_status()
        data = r.json()
        if "error" in data:   # l'API peut répondre 200 avec une erreur (ex. maxlag)
            code = data["error"].get("code", "")
            if code in ("maxlag", "cirrussearch-too-busy-error") and attempt < max_attempts:
                print(f"      ... Wikipédia est surchargé, pause de {wait} s")
                time.sleep(wait)
                wait = min(wait * 2, 120)
                continue
            raise WikiError(f"API : {code} {data['error'].get('info', '')}")
        return data
    raise WikiError("échec après plusieurs tentatives")


def split_title(page: str) -> tuple[str, str]:
    """'Dune (film, 2021)' -> ('dune', 'film 2021')."""
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", page)
    base, paren = (m.group(1), m.group(2)) if m else (page, "")
    return normalize(base), normalize(paren)


def is_bad_page(page: str, title: str = "") -> bool:
    """Vrai si la page n'est pas le film lui-même (bande originale, série de films...).
    Un mot présent dans le titre du film n'est pas suspect (« Furiosa : une saga Mad Max »)."""
    n, t = normalize(page), normalize(title)
    return any(w in n and w not in t for w in BAD_PAGE_WORDS)


def score_page(page: str, title: str, year: str, kind: str) -> int:
    """Plus le score est haut, plus la page est probablement la bonne."""
    if is_bad_page(page, title):
        return -100
    base, paren = split_title(page)
    target = normalize(title)
    word = "serie" if kind == "serie" else "film"
    score = 0
    if base == target:
        score += 10                                   # titre identique
    elif base.startswith(target + " "):
        rest = base[len(target):].strip()
        if rest.isdigit():                            # « Tigre et Dragon 2 » : une suite
            return -50
        score += 4                                    # sous-titre : « La Vie d'Adèle : Chapitres 1 et 2 »
    if year in paren:
        score += 5
    elif YEAR_RE.search(paren):
        score -= 8                                    # une autre année : un autre film
    if word in paren:
        score += 2
    return score


def find_page(title: str, year: str, kind: str) -> tuple[str | None, bool]:
    """Renvoie (page, sûr). « sûr » est faux quand aucun titre ne correspond exactement
    (ex. titre français différent) : la page est alors marquée A_VERIFIER."""
    hint = "série télévisée" if kind == "serie" else "film"
    results = []
    for query in (f"{title} {hint} {year}", f"{title} {hint}", title):
        data = api_get({"action": "query", "list": "search", "srsearch": query, "srlimit": 10})
        results += [r["title"] for r in data.get("query", {}).get("search", []) if r["title"] not in results]
        best = max(results, key=lambda p: score_page(p, title, year, kind), default=None)
        if best and score_page(best, title, year, kind) >= 10:
            return best, True
    good = [p for p in results if score_page(p, title, year, kind) > 0]
    if good:
        return max(good, key=lambda p: score_page(p, title, year, kind)), False
    # Dernier recours : premier résultat qui n'est ni une bande originale, ni une suite...
    fallback = [p for p in results if score_page(p, title, year, kind) > -50]
    return (fallback[0], False) if fallback else (None, False)


def fetch_page(page_title: str) -> tuple[str, str, str]:
    """Renvoie (titre exact, url, texte brut avec titres de sections '== X ==')."""
    data = api_get({"action": "query", "prop": "extracts|info", "explaintext": 1,
                    "exsectionformat": "wiki", "inprop": "url", "redirects": 1,
                    "titles": page_title})
    page = data["query"]["pages"][0]
    if page.get("missing"):
        raise WikiError(f"page introuvable : {page_title}")
    return page["title"], page.get("fullurl", ""), page.get("extract", "")


def split_intro_and_sections(text: str) -> tuple[str, list[dict]]:
    """L'introduction est tout ce qui précède le premier titre ; on garde ensuite
    les sections utiles (et leurs sous-sections)."""
    lines = text.splitlines()
    first_heading = next((i for i, l in enumerate(lines) if HEADING_RE.match(l)), len(lines))
    intro = "\n".join(lines[:first_heading]).strip()

    sections, current, keep_level = [], None, None
    for line in lines[first_heading:]:
        m = HEADING_RE.match(line)
        if m:
            level, heading = len(m.group(1)), m.group(2)
            if keep_level is not None and level > keep_level:
                current = {"heading": heading, "text": []}
                sections.append(current)
                continue
            h = normalize(heading)
            if h.startswith(KEEP_SECTIONS) and not h.startswith(SKIP_SECTIONS):
                keep_level = level
                current = {"heading": heading, "text": []}
                sections.append(current)
            else:
                keep_level, current = None, None
        elif current is not None:
            current["text"].append(line)

    cleaned = [{"heading": s["heading"], "text": "\n".join(s["text"]).strip()} for s in sections]
    return intro, [s for s in cleaned if s["text"]]


def check_record(rec: dict, year: str) -> str:
    """Statut de qualité d'une page récupérée."""
    if rec.get("needs_check"):
        return "A_VERIFIER"     # titre de page différent du titre demandé : vérifier à la main
    if is_bad_page(rec["wiki_title"], rec["title"]):
        return "MAUVAISE_PAGE"
    if not rec["sections"]:
        return "SANS_SYNOPSIS"
    if year not in rec["intro"]:
        return "ANNEE_ABSENTE"   # pas forcément faux, mais à vérifier (homonyme ?)
    return "ok"


def slugify(title: str, year: str) -> str:
    return re.sub(r"\s+", "-", normalize(title)) + f"-{year}"


def load_existing() -> dict:
    """Pages déjà récupérées correctement lors d'un passage précédent."""
    if not config.CORPUS_FILE.exists():
        return {}
    keep = {}
    with open(config.CORPUS_FILE, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if check_record(rec, str(rec["year"])) in ("ok", "ANNEE_ABSENTE", "A_VERIFIER"):
                keep[rec["doc_id"]] = rec
    return keep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="ne traiter que les N premiers films")
    parser.add_argument("--sleep", type=float, default=1.0, help="pause entre deux films, en secondes")
    parser.add_argument("--force", action="store_true", help="tout retélécharger, sans reprendre")
    args = parser.parse_args()

    with open(config.FILMS_CSV, encoding="utf-8") as f:
        films = list(csv.DictReader(f))[: args.limit]

    config.CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {} if args.force else load_existing()
    records, resolution = {}, []
    counts = {}

    for i, film in enumerate(films, 1):
        title, year, kind = film["title"], film["year"], film["type"]
        doc_id = slugify(title, year)
        forced = (film.get("wiki_title") or "").strip()
        prefix = f"[{i:3}/{len(films)}]"

        old = existing.get(doc_id)
        if old and (not forced or forced == old["wiki_title"]):
            if forced:
                old.pop("needs_check", None)   # page imposée à la main : vérifiée
            records[doc_id] = old
            status = check_record(old, year)
            resolution.append([title, year, old["wiki_title"], old["url"], len(old["sections"]), status])
            counts[status] = counts.get(status, 0) + 1
            print(f"{prefix} déjà là      {title} ({year})")
            continue

        try:
            page, sure = (forced, True) if forced else find_page(title, year, kind)
            if page is None:
                raise WikiError("aucune page plausible trouvée (remplir wiki_title à la main)")
            wiki_title, url, text = fetch_page(page)
            intro, sections = split_intro_and_sections(text)
            rec = {
                "doc_id": doc_id,
                "title": title, "year": int(year), "type": kind, "group": film["group"],
                "wiki_title": wiki_title, "url": url,
                "intro": intro, "sections": sections,
                "license": "CC BY-SA 4.0 (Wikipédia)",
            }
            if not sure:
                rec["needs_check"] = True
            status = check_record(rec, year)
            if status in ("ok", "ANNEE_ABSENTE", "SANS_SYNOPSIS", "A_VERIFIER"):
                records[doc_id] = rec
            resolution.append([title, year, wiki_title, url, len(sections), status])
            print(f"{prefix} {status:13} {title} ({year}) -> {wiki_title}")
        except WikiError as e:
            status = "ECHEC"
            resolution.append([title, year, "", "", 0, f"ECHEC : {e}"])
            print(f"{prefix} ECHEC         {title} ({year}) : {e}")
        counts[status] = counts.get(status, 0) + 1
        time.sleep(args.sleep)

    # Écriture finale, dans l'ordre de films.csv
    with open(config.CORPUS_FILE, "w", encoding="utf-8") as out:
        for film in films:
            rec = records.get(slugify(film["title"], film["year"]))
            if rec:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(config.RESOLUTION_FILE, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")   # « ; » et BOM : s'ouvre proprement dans Excel FR
        w.writerow(["title", "year", "wiki_title", "url", "n_sections", "status"])
        w.writerows(resolution)

    print("\nBilan :", ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    print(f"{len(records)} films dans le corpus : {config.CORPUS_FILE}")
    if counts.get("ECHEC") or counts.get("MAUVAISE_PAGE"):
        print("Il reste des échecs : relancez la même commande (les films réussis ne sont pas retéléchargés).")
    print(f"Lignes à vérifier (statut différent de « ok ») : {config.RESOLUTION_FILE}")


if __name__ == "__main__":
    main()
