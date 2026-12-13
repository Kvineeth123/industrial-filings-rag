"""Bring-your-own-model: one chat() call for three kinds of LLM backend.

  ollama     local Ollama server, native /api/chat (default: the project's Qwen3 4B Instruct)
  openai     any OpenAI-compatible /chat/completions endpoint: LM Studio, llama.cpp server,
             vLLM, OpenAI, Groq, Ollama's /v1, ... (base URL + model + optional key)
  anthropic  Claude via the official Anthropic SDK (API key, or `ant auth login` credentials)

Keys are passed per call and never written to disk.
"""
from __future__ import annotations

import json
import urllib.request

from src import config

PROVIDERS = ["ollama", "openai", "anthropic"]
DEFAULTS = {
    "ollama": {"base_url": config.OLLAMA_URL, "model": config.GEN_MODEL},
    "openai": {"base_url": "http://localhost:11434/v1", "model": config.GEN_MODEL},
    "anthropic": {"base_url": "", "model": "claude-opus-5-5"},
}


def _post(url: str, body: dict, headers: dict | None = None, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(system: str, user: str, provider: str = "ollama", model: str | None = None,
         base_url: str | None = None, api_key: str | None = None,
         max_tokens: int = config.GEN_MAX_TOKENS) -> dict:
    """Return {"text", "prompt_tokens", "output_tokens"}."""
    d = DEFAULTS[provider]
    model = model or d["model"]
    base_url = (base_url or d["base_url"]).rstrip("/")

    if provider == "ollama":
        r = _post(f"{base_url}/api/chat", {
            "model": model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"num_ctx": config.GEN_NUM_CTX, "temperature": 0, "seed": config.SEED,
                        "num_predict": max_tokens}})
        return {"text": r["message"]["content"].strip(),
                "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count")}

    if provider == "openai":
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        r = _post(f"{base_url}/chat/completions", {
            "model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            headers)
        u = r.get("usage") or {}
        return {"text": r["choices"][0]["message"]["content"].strip(),
                "prompt_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}

    if provider == "anthropic":
        import anthropic  # imported here so the other providers work without it configured
        client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        resp = client.messages.create(
            model=model, max_tokens=max(max_tokens, 2000), system=system,
            messages=[{"role": "user", "content": user}])
        if resp.stop_reason == "refusal":
            return {"text": "The model declined to answer this request.",
                    "prompt_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        text = " ".join(b.text for b in resp.content if b.type == "text").strip()
        return {"text": text, "prompt_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens}

    raise ValueError(f"unknown provider {provider!r}; choose one of {PROVIDERS}")
