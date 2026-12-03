"""Traces d'exécution, enregistrées en JSONL (une ligne par requête).

Le sujet exige, pour chaque exécution : étapes, outils, arguments, tokens, durée.
Tous les niveaux utilisent cette même classe, ce qui permet ensuite d'analyser
les erreurs et de comparer les coûts sur une base identique.
"""
import json
import time
import uuid
from datetime import datetime, timezone

import config


class Trace:
    def __init__(self, level: int, query: str, test_id: str | None = None):
        self._t0 = time.perf_counter()
        self.data = {
            "run_id": uuid.uuid4().hex[:12],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "level": level,
            "model": config.LLM_MODEL,
            "test_id": test_id,
            "query": query,
            "steps": [],
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "answer": None,
            "sources": [],
            "latency_s": None,
            "error": None,
        }

    def _elapsed(self) -> float:
        return round(time.perf_counter() - self._t0, 3)

    def add_step(self, kind: str, **info):
        """Étape générique : 'retrieval', 'tool_call', 'confirmation', 'error'..."""
        self.data["steps"].append({"kind": kind, "t": self._elapsed(), **info})

    def add_llm_call(self, resp, purpose: str = "answer"):
        self.data["llm_calls"] += 1
        self.data["prompt_tokens"] += resp.prompt_tokens
        self.data["completion_tokens"] += resp.completion_tokens
        self.data["total_tokens"] += resp.total_tokens
        self.add_step(
            "llm",
            purpose=purpose,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            latency_s=round(resp.latency_s, 3),
            tool_calls=resp.tool_calls or None,
        )

    def finish(self, answer: str, sources=None, error: str | None = None):
        self.data["answer"] = answer
        self.data["sources"] = sources or []
        self.data["error"] = error
        self.data["latency_s"] = self._elapsed()

    def save(self, path=None):
        path = path or config.TRACES_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.data, ensure_ascii=False) + "\n")
