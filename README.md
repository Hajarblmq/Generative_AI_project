# CinéBot

A movie-and-series assistant that answers questions about films and TV shows, and manages a shared "to watch" list. The project is built in levels, each one measured on the same questions, so that the contribution of each technique can be isolated.

## Levels

| Level | What it adds | Tools |
|---|---|---|
| 0 | A model alone, with a careful prompt (baseline) | None |
| 1 | RAG: Wikipedia passages, citations, abstention | Dense retrieval (multilingual-e5-small), 5 passages |
| 2 | Agent: "to watch" list, confirmation handled by the code | Corpus search, TMDB, list (read, add, remove) |
| 3 | Advanced RAG: BM25, RRF fusion, reranker | Same tools, 3 passages |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
```

Create a `.env` file at the root (it is not versioned):

```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your_groq_key
LLM_MODEL=openai/gpt-oss-120b
TMDB_API_KEY=your_tmdb_key
```

## Building the corpus

The corpus contains 186 entries taken from French Wikipedia (CC BY-SA 4.0).

```bash
python scripts/build_corpus.py          # build or complete the corpus
python scripts/build_corpus.py --force  # re-download everything
python -m src.chunking                  # split the entries into passages (data/chunks.jsonl)
```

The script resumes where it stopped: run it again until there are no failures. The pages that were kept are listed in `data/corpus/resolution.csv`. To force a page, fill in the `wiki_title` column of `data/films.csv`.

## Running the interface

```bash
streamlit run app.py
```

The sidebar lets you pick the level (0 to 3). Each answer shows its cost (tokens, calls, latency) and a collapsible trace of the steps and tools used.

To chat with the level 2 agent from the command line:

```bash
python -m src.level2
```

The "to watch" list is saved in `data/watchlist.json`.

## Evaluation

```bash
python eval.py --levels 0 1 2 3 --pause 3         # all levels, initial set (41 cases)
python eval.py --levels 3 --set hard --pause 3    # level 3, hard set (15 cases)
python eval.py --table                            # prints the tables from saved results, no LLM call
```

Without options, `eval.py` only runs levels 0 and 1. If the API rate-limits you, run the same command again: cases already played without error are not replayed. `--fresh` forces a full replay.

Task cases are run 3 times (pass^3). Raw results go to `results/raw_level<N>.jsonl`.

## Results

| Level | Accuracy | Abstention | False abstentions | Task success | pass^3 | Tokens per request | Average latency |
|---|---|---|---|---|---|---|---|
| 0 | 0.18 (6/33) | 0.62 (5/8) | 0.48 (16/33) | — | — | 618 | 1.46 s |
| 1 | 1.00 (33/33) | 1.00 (8/8) | 0.00 (0/33) | — | — | 1430 | 7.00 s |
| 2 | 1.00 (33/33) | 1.00 (7/7) | 0.00 (0/33) | 1.00 (30/30) | 1.00 (10/10) | 3690 | 10.70 s |
| 3 (v1) | 0.94 (31/33) | 0.88 (7/8) | 0.00 (0/33) | 1.00 (30/30) | 1.00 (10/10) | 3985 | 13.93 s |

Level 3 is measured on its version 1. 

## Structure

- `config.py`: settings (model, keys, paths)
- `scripts/build_corpus.py`: corpus construction from Wikipedia
- `src/llm.py`: LLM call (OpenAI-compatible)
- `src/chunking.py`: splitting entries into passages
- `src/level0.py` to `src/level3.py`: the four levels
- `src/watchlist.py`: "to watch" list
- `src/tracing.py`: answer traces
- `eval.py`: evaluation
- `app.py`: Streamlit interface

## Sources

- French Wikipedia (corpus, CC BY-SA 4.0)
- TMDB (movie data, level 2)
- Groq (hosting of openai/gpt-oss-120b)
- multilingual-e5-small (embeddings, level 1)

