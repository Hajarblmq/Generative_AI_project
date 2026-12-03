"""Client LLM unique pour tous les niveaux.

Il parle à n'importe quelle API compatible OpenAI (Groq, Mistral, OpenAI,
Ollama en local...) : on change de fournisseur dans le .env, sans toucher au code.
Chaque appel renvoie le texte, les éventuels appels d'outils, les tokens et la
latence, pour que les traces et l'évaluation puissent mesurer le coût.
"""
import time
from dataclasses import dataclass, field

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

import config


@dataclass
class LLMResponse:
    text: str
    tool_calls: list = field(default_factory=list)   # [{"id", "name", "arguments"}]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    raw_message: dict = field(default_factory=dict)  # à réinjecter dans l'historique (agent)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.LLM_API_KEY:
            raise RuntimeError(
                "LLM_API_KEY manquante : copiez .env.example en .env et renseignez votre clé."
            )
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=60)
    return _client


def chat(messages, tools=None, temperature=None, max_tokens=None, retries=4) -> LLMResponse:
    """Un appel au LLM, avec nouvelles tentatives si l'API limite le débit."""
    kwargs = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": config.LLM_MAX_TOKENS if max_tokens is None else max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    for attempt in range(retries):
        try:
            t0 = time.perf_counter()
            resp = get_client().chat.completions.create(**kwargs)
            latency = time.perf_counter() - t0
            break
        except (RateLimitError, APIConnectionError, APITimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 2)   # 2 s, 4 s, 8 s...

    msg = resp.choices[0].message
    tool_calls = [
        {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
        for tc in (msg.tool_calls or [])
    ]
    usage = resp.usage
    return LLMResponse(
        text=msg.content or "",
        tool_calls=tool_calls,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        latency_s=latency,
        model=resp.model or config.LLM_MODEL,
        raw_message=msg.model_dump(exclude_none=True),
    )
