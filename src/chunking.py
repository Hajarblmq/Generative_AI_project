"""Niveau 1, étape 1 : découper le corpus en morceaux (chunks) pour le RAG.

Choix du découpage :
- on découpe par SECTION (intro, synopsis, thèmes...) puis par PARAGRAPHE : un morceau
  ne mélange jamais deux sections, et ne coupe jamais une phrase au milieu ;
- taille visée : ~1000 caractères (~200 mots). Assez court pour être précis à la recherche,
  assez long pour contenir une réponse complète avec son contexte ;
- chaque morceau commence par « Titre (année) — Section » : sans ça, un morceau qui dit
  « Il fait tourner sa toupie » ne saurait pas de quel film il parle.

Usage :  python -m src.chunking      (écrit data/chunks.jsonl et affiche des statistiques)
"""
import json
import re

import config

MAX_CHARS = 1000

CHUNKS_FILE = config.DATA_DIR / "chunks.jsonl"


def split_long(paragraph: str, max_chars: int) -> list[str]:
    """Coupe un paragraphe trop long entre deux phrases."""
    sentences = re.split(r"(?<=[.!?…])\s+", paragraph)
    parts, current = [], ""
    for s in sentences:
        if current and len(current) + len(s) + 1 > max_chars:
            parts.append(current)
            current = s
        else:
            current = f"{current} {s}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Regroupe les paragraphes d'une section en morceaux d'au plus max_chars caractères."""
    paragraphs = []
    for p in text.split("\n"):
        p = p.strip()
        if p:
            paragraphs += split_long(p, max_chars) if len(p) > max_chars else [p]

    chunks, current = [], ""
    for p in paragraphs:
        if current and len(current) + len(p) + 1 > max_chars:
            chunks.append(current)
            current = p
        else:
            current = f"{current}\n{p}".strip()
    if current:
        chunks.append(current)
    return chunks


def build_chunks() -> list[dict]:
    chunks = []
    with open(config.CORPUS_FILE, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            parts = [("Introduction", doc["intro"])] + [(s["heading"], s["text"]) for s in doc["sections"]]
            n = 0
            for heading, text in parts:
                for piece in chunk_text(text):
                    chunks.append({
                        "chunk_id": f"{doc['doc_id']}#{n}",
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "year": doc["year"],
                        "section": heading,
                        "url": doc["url"],
                        "text": f"{doc['title']} ({doc['year']}) — {heading}\n{piece}",
                    })
                    n += 1
    return chunks


if __name__ == "__main__":
    chunks = build_chunks()
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = sorted(len(c["text"]) for c in chunks)
    print(f"{len(chunks)} morceaux écrits dans {CHUNKS_FILE.relative_to(config.ROOT)}")
    print(f"taille (caractères) : min {sizes[0]}, médiane {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    print("\nExemple :\n" + chunks[0]["text"])
