import requests

from . import config


def _post(path, payload, timeout=900):
    r = requests.post(f"{config.OLLAMA_URL}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def embed(texts, model=None, batch=32):
    model = model or config.EMBED_MODEL
    out = []
    for i in range(0, len(texts), batch):
        out.extend(_post("/api/embed", {"model": model, "input": texts[i:i + batch]})["embeddings"])
    return out


def chat_json(messages, schema, model=None, temperature=0.0):
    """Chat call constrained to a JSON schema. Thinking is disabled when supported."""
    payload = {
        "model": model or config.GEN_MODEL,
        "messages": messages,
        "stream": False,
        "format": schema,
        "think": False,
        "options": {"temperature": temperature},
    }
    try:
        data = _post("/api/chat", payload)
    except requests.HTTPError:
        payload.pop("think")  # model/server does not know the `think` option
        data = _post("/api/chat", payload)
    return data["message"]["content"]


def model_digest(name):
    """Short digest of a local model: ':latest' is an alias, so log this too (Ch. 9: pin versions)."""
    try:
        models = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=10).json()["models"]
    except Exception:
        return None
    for m in models:
        if m["name"] == name:
            return m["digest"][:12]
    return None
