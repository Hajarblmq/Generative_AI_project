# CinéBot : un assistant cinéphile qui lit, agit et se mesure

Projet du mineur IA générative 2026 (parcours Texte), par Marie NOMO NGAH et Hajar BENLEMQADEM.

CinéBot répond à des questions sur des films et des séries, et gère une liste « à voir » partagée.
Il est construit par niveaux, chacun comparé aux précédents sur le même jeu de test :

| Niveau | Description | État |
|---|---|---|
| 0 | LLM seul, avec un prompt soigné (référence à battre) | ✅ |
| 1 | RAG sur des résumés Wikipédia, avec sources citées et abstention | à venir |
| 2 | Agent avec outils TMDB et liste « à voir » (actions confirmées) | à venir |
| 3 | Extension : RAG avancé (recherche hybride + reranking) | à venir |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis renseignez LLM_API_KEY (et plus tard TMDB_API_KEY)
```

Python 3.10 ou plus récent.

## Construire le corpus

```bash
python scripts/build_corpus.py --limit 5    # essai rapide
python scripts/build_corpus.py              # corpus complet (~186 pages, 2 à 3 minutes)
```

Le script écrit `data/corpus/corpus.jsonl` (une ligne par film : introduction + sections synopsis,
intrigue, thèmes...) et `data/corpus/resolution.csv`. **Vérifiez `resolution.csv`** : si une page
retenue n'est pas la bonne (homonyme), ajoutez une colonne `wiki_title` à `data/films.csv` avec le
titre exact de la bonne page, puis relancez.

Corpus : Wikipédia en français, licence CC BY-SA 4.0.

## Interroger un niveau

```bash
python -m src.level0 "Quel objet Cobb utilise-t-il pour savoir s'il rêve dans Inception ?"
```

Chaque exécution est tracée dans `traces/traces.jsonl` (étapes, tokens, latence).

## Structure

```
config.py              configuration (chemins, modèle, conventions communes)
data/films.csv         les 186 films et séries du corpus
data/corpus/           corpus généré + fichier de vérification
scripts/build_corpus.py
src/llm.py             client LLM compatible OpenAI (Groq, Ollama, OpenAI, Mistral...)
src/tracing.py         traces JSONL communes à tous les niveaux
src/level0.py          niveau 0
tests/tests.jsonl      jeu de test (étape 1b)
eval.py                évaluation de tous les niveaux (étape 1c)
```
