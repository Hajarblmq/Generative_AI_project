# CinéBot

A movie-and-series assistant that answers questions about films and TV shows, and manages a shared "to watch" list. The project is built in levels, each one measured on the same questions, so that the contribution of each technique can be isolated.

Generative AI course project 2026, Text track.

## Levels

| Level | What it adds | Tools |
|---|---|---|
| 0 | A model alone, with a careful prompt (baseline) | None |
| 1 | RAG: Wikipedia passages, citations, abstention | Dense retrieval (multilingual-e5-small), 5 passages |
| 2 | Agent: "to watch" list, confirmation handled by the code | Corpus search, TMDB, list (read, add, remove) |
| 3 | Advanced RAG: BM25, RRF fusion, reranker | Same tools, 3 passages |

## Installation

Requires Python 3.10 or newer.

Windows (PowerShell):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Mac / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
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

The test set has 56 cases: 41 in the initial set and 15 in the hard set.

```bash
python eval.py --levels 0 1 2 3                  # all levels, 56 cases
python eval.py --levels 0 1 2 3 --set initial    # all levels, initial set only (41 cases)
python eval.py --levels 3 --set hard --pause 3   # level 3, hard set (15 cases)
python eval.py --table                           # prints the tables from saved results, no LLM call
python eval.py --set hard --table                # hard set table only, no LLM call
python scripts/eval_retrieval.py --modes dense bm25 hybrid rerank   # retrieval-only comparison
```

If the API rate-limits you, run the same command again: cases already played without error are not replayed. `--fresh` forces a full replay.

Task cases are run 3 times (pass^3). Raw results go to `results/raw_level<N>.jsonl`.

## Results

| Level | Accuracy | Abstention | False abstentions | Task success | pass^3 | Tokens per request | Average latency |
|---|---|---|---|---|---|---|---|
| 0 | 0.18 (6/33) | 0.62 (5/8) | 0.48 (16/33) | — | — | 618 | 1.46 s |
| 1 | 1.00 (33/33) | 1.00 (8/8) | 0.00 (0/33) | — | — | 1430 | 7.00 s |
| 2 | 1.00 (33/33) | 1.00 (7/7)* | 0.00 (0/33) | 1.00 (30/30) | 1.00 (10/10) | 3690 | 10.70 s |
| 3 (v1) | 0.94 (31/33) | 0.88 (7/8) | 0.00 (0/33) | 1.00 (30/30) | 1.00 (10/10) | 3985 | 13.93 s |

Retrieval quality (Recall@5 and MRR, levels 1 and up):

| Level | Recall@5 | MRR |
|---|---|---|
| 0 | — | — |
| 1 | 1.00 | 0.87 |
| 2 | 1.00 | 0.92 |
| 3 (v1) | 0.94 | 0.92 |

\* On level 2, case HX3 failed because of an API error (413, request too large), so the abstention count is 7/7 on the cases that ran.

Retrieval comparison, Recall@1 (`scripts/eval_retrieval.py`):

| Mode | Recall@1 | Recall@1, hard questions |
|---|---|---|
| Dense | 0.76 | 0.67 |
| BM25 | 0.85 | 0.83 |
| Hybrid (BM25 + dense, RRF) | 0.85 | 0.83 |
| Reranker | 0.94 | 0.92 |

Level 3 is measured on its version 1 (73 of 76 runs: A03, O01 and O02 could not run because of the API quota). Version 2 is on the `niveau3-v2` branch and has not been evaluated, because of the API quota.

Hard set only (`results/results_hard.md`):

| Level | Accuracy (12) | Abstention (3) | Tokens per request |
|---|---|---|---|
| 0 | 0.17 (2/12) | 0.33 (1/3) | 652 |
| 1 | 1.00 (12/12) | 1.00 (3/3) | 1516 |
| 2 | 1.00 (12/12) | 1.00 (2/2)* | 3579 |
| 3 (v1) | 0.92 (11/12) | 0.67 (2/3) | 4447 |

## Structure

- `config.py`: settings (model, keys, paths)
- `scripts/build_corpus.py`: corpus construction from Wikipedia
- `scripts/eval_retrieval.py`: retrieval-only comparison (dense, BM25, hybrid, reranker)
- `scripts/check_tests.py`: checks the test set
- `src/llm.py`: LLM call (OpenAI-compatible)
- `src/chunking.py`: splitting entries into passages
- `src/retriever.py`: dense retrieval (level 1)
- `src/advanced_retriever.py`: BM25, RRF fusion and reranker (level 3)
- `src/tmdb.py`: TMDB client (level 2 tools)
- `src/level0.py` to `src/level3.py`: the four levels
- `src/watchlist.py`: "to watch" list
- `src/tracing.py`: answer traces
- `tests/tests.jsonl`: test set (56 cases)
- `results/`: raw results and tables
- `eval.py`: evaluation
- `app.py`: Streamlit interface

## Sources

- French Wikipedia (corpus, CC BY-SA 4.0)
- TMDB (movie data, level 2)
- Groq (hosting of openai/gpt-oss-120b)
- multilingual-e5-small (embeddings, level 1)
- cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (reranker, level 3)

