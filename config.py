"""Configuration centrale du projet CinéBot.

Toutes les valeurs sensibles (clés d'API) viennent du fichier .env,
qui n'est JAMAIS versionné (voir .gitignore et .env.example).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# --- Chemins -----------------------------------------------------------------
DATA_DIR = ROOT / "data"
FILMS_CSV = DATA_DIR / "films.csv"                  # liste des films et séries du corpus
CORPUS_DIR = DATA_DIR / "corpus"
CORPUS_FILE = CORPUS_DIR / "corpus.jsonl"           # résumés Wikipédia (généré par scripts/build_corpus.py)
RESOLUTION_FILE = CORPUS_DIR / "resolution.csv"     # quelle page Wikipédia a été retenue pour chaque film
TESTS_FILE = ROOT / "tests" / "tests.jsonl"         # jeu de test commun à tous les niveaux
TRACES_DIR = ROOT / "traces"                        # une ligne JSON par exécution
TRACES_FILE = TRACES_DIR / "traces.jsonl"
RESULTS_DIR = ROOT / "results"                      # résultats bruts et tableau final

# --- LLM (n'importe quelle API compatible OpenAI) ----------------------------
# Groq (gratuit) : https://api.groq.com/openai/v1   modèle : llama-3.3-70b-versatile
# Ollama (local) : http://localhost:11434/v1        modèle : qwen2.5:7b    clé : ollama
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))   # 0 = réponses reproductibles
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

# --- TMDB (outils de l'agent, étape 3) ---------------------------------------
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")

# --- Conventions communes à tous les niveaux --------------------------------
# Phrase d'abstention imposée dans tous les prompts : l'évaluation la détecte
# telle quelle, ce qui rend la mesure d'abstention comparable entre niveaux.
ABSTAIN_MARKER = "Je ne sais pas"
