"""CLI: python -m rag.app "question" --mode hybrid_rerank   (every call appends a full trace to data/traces/traces.jsonl)"""
import argparse
import json
import time
import uuid

from . import config, generate, ollama_client
from .retrieval import MODES, Retriever


def run_query(question, retriever, mode="hybrid_rerank", k=config.FINAL_K, gen_model=None):
    gen_model = gen_model or config.GEN_MODEL
    t0 = time.perf_counter()
    chunks = retriever.search(question, mode, k)
    t1 = time.perf_counter()
    out = generate.answer(question, chunks, gen_model)
    t2 = time.perf_counter()
    trace = {
        "trace_id": uuid.uuid4().hex[:8],
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "query": question,
        "mode": mode,
        "retrieved": [{"chunk_id": c["chunk_id"], "score": c["score"]} for c in chunks],
        "candidates": retriever.last_candidates,
        "prompt_version": config.PROMPT_VERSION,
        "gen_model": gen_model,
        "gen_model_digest": ollama_client.model_digest(gen_model),
        "output": out,
        "latency_s": {"retrieval": round(t1 - t0, 2), "generation": round(t2 - t1, 2)},
    }
    config.TRACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.TRACES_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")
    return trace, chunks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default="hybrid_rerank", choices=MODES)
    ap.add_argument("--k", type=int, default=config.FINAL_K)
    a = ap.parse_args()
    trace, chunks = run_query(a.question, Retriever(), a.mode, a.k)
    out = trace["output"]
    print(out["answer"])
    if out["citation_errors"]:
        print("\n[citation check]", out["citation_errors"])
    print("\nSources:")
    for i, c in enumerate(chunks, start=1):
        mark = "*" if i in out["citations"] else " "
        print(f" {mark}[{i}] {c['source']} p.{c['page']}")
