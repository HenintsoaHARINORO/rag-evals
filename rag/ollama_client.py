import os

import requests

from . import config


def _post(path, payload, timeout=900):
    r = requests.post(f"{config.OLLAMA_URL}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _load_dotenv():
    # minimal .env loader (no extra dep); only sets vars not already present
    env = config.ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _gemini_key():
    _load_dotenv()
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_KEY"):
        v = os.environ.get(name)
        if v:
            return v
    raise RuntimeError("Gemini API key not found (set GEMINI_API_KEY/GOOGLE_API_KEY/GEMINI_KEY or .env)")


def _format_gemini(text, task):
    # gemini-embedding-2: task goes in the prompt text (task_type param is not used).
    if task == "query":
        return f"task: search result | query: {text}"
    if task == "document":
        return f"title: none | text: {text}"
    return text


def _embed_ollama(texts, model, batch):
    out = []
    for i in range(0, len(texts), batch):
        out.extend(_post("/api/embed", {"model": model, "input": texts[i:i + batch]})["embeddings"])
    return out


def _embed_gemini(texts, model, batch, task, output_dimensionality=None):
    # gemini-embedding-2 aggregates multiple parts into ONE embedding; to get one
    # vector per input we send one Content (one request) per item via batchEmbedContents.
    key = _gemini_key()
    dim = output_dimensionality or getattr(config, "EMBED_DIM", None)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    out = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        requests_body = []
        for t in chunk:
            req = {"model": f"models/{model}", "content": {"parts": [{"text": _format_gemini(t, task)}]}}
            if dim:
                req["outputDimensionality"] = int(dim)
            requests_body.append(req)
        r = requests.post(url, params={"key": key}, json={"requests": requests_body}, timeout=120)
        r.raise_for_status()
        data = r.json()
        embs = data.get("embeddings", [])
        if len(embs) != len(chunk):
            raise RuntimeError(f"Gemini returned {len(embs)} embeddings for {len(chunk)} inputs")
        for e in embs:
            # REST returns {"values": [...]} per embedding
            out.append(e["values"] if isinstance(e, dict) and "values" in e else e)
    return out


def embed(texts, model=None, batch=32, task=None, provider=None, output_dimensionality=None):
    """Return one embedding vector per input text.

    task: "document" | "query" | None. When set, provider-specific retrieval
    formatting is applied (nomic prefixes for Ollama, prompt-prefix for Gemini).
    provider defaults to config.EMBED_PROVIDER (or "ollama").
    """
    provider = provider or getattr(config, "EMBED_PROVIDER", "ollama")
    model = model or config.EMBED_MODEL
    if provider == "gemini":
        return _embed_gemini(texts, model, batch, task, output_dimensionality)
    # ollama (default): preserve existing nomic prefix convention
    if task == "document":
        texts = ["search_document: " + t for t in texts]
    elif task == "query":
        texts = ["search_query: " + t for t in texts]
    return _embed_ollama(texts, model, batch)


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
