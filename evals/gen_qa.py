"""Generate synthetic retrieval-eval QA pairs from the reference index (data/index).

  python -m evals.gen_qa --n-basic 40 --n-distractor 25

Two kinds of questions (Ch. 7):
  basic       fact -> question from a single chunk
  distractor  question about chunk A written while looking at similar chunks B, C so a
              keyword/embedding match on topic words alone is not enough

Quality gates (each rejection is counted and printed):
  - evidence must be a verbatim passage of the target chunk (gold is a span, not a chunk id)
  - no 4 consecutive words copied from the evidence into the question (vocabulary leakage)
  - no "this document / the passage" phrasing
  - evidence must not appear on any other (source, page)  -> gold is unambiguous
  - realism rating >= --min-realism from the judge model (a different family than the generator)
"""
import argparse
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict

import numpy as np

from rag import config

from .dataset import EVAL_DIR
from .metrics import containment, norm_tokens, shares_ngram

BAD_PHRASES = re.compile(
    r"\b(this|the)\s+(document|passage|text|chunk|excerpt|paragraph|section)\b|\b(the|as mentioned) above\b"
    r"|according to the (text|passage|document)|\bspecific(ally)?\b|\bthis (specific |particular )?(agreement|contract|policy)\b", re.I)

BASIC_PROMPT = """You are generating synthetic QA pairs to evaluate a retrieval system over employment contracts and HR policies.
Given a chunk of text, pick ONE specific, self-contained fact. Then write a question an employee (or HR officer) would naturally ask, answered by that fact alone.
Rules:
- "evidence" must be copied VERBATIM from the chunk: one contiguous passage of 15-40 words that contains the fact.
- The question must make sense without seeing the chunk. Never say "this document", "the passage", "the text", "the above". Never use the word "specific" or say "this agreement/this policy"; write like a real employee typing a quick question.
- Paraphrase: do not reuse 4 or more consecutive words from the evidence in the question.
Return JSON only: {"fact": "...", "evidence": "...", "question": "..."}

Chunk:
<<A>>"""

DISTRACTOR_PROMPT = """You are generating HARD synthetic questions to stress-test a retrieval system over employment contracts and HR policies.
Below is a TARGET chunk (A) and similar chunks (B, C) that do NOT contain the answer.
Pick ONE specific fact from A. Write a natural question answered ONLY by A. It should use the topic vocabulary that A, B and C share, so topic words alone cannot find A, but it must hinge on a detail that appears only in A (a number, condition, role, deadline, or defined term).
Rules:
- "evidence" must be copied VERBATIM from A: one contiguous passage of 15-40 words that contains the fact.
- The question must make sense without seeing any chunk. Never say "this document", "the passage", "the text", "the above". Never use the word "specific" or say "this agreement/this policy"; write like a real employee typing a quick question.
- Do not reuse 4 or more consecutive words from the evidence in the question.
Return JSON only: {"fact": "...", "evidence": "...", "question": "..."}

A (target):
<<A>>

B:
<<B>>

C:
<<C>>"""

JUDGE_PROMPT = """You rate synthetic questions for an assistant that answers employees' questions about their employment agreement and company HR policies.
5 = natural, self-contained, something a real employee or HR officer would ask.
3 = understandable but odd or too narrow.
1 = unnatural, absurdly specific, needs unseen context, or asks for an opinion or odd aggregation.
Return JSON only: {"explanation": "...", "rating": <integer 1-5>}

Question: "<<Q>>\""""


def chat_json(model, prompt, temperature=0.4):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
               "think": False, "format": "json", "options": {"temperature": temperature}}
    for attempt in range(2):
        req = urllib.request.Request(config.OLLAMA_URL + "/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(json.load(r)["message"]["content"])
        except Exception as e:
            print(f"  (llm call failed: {type(e).__name__}, attempt {attempt + 1})")
    return None


def cnum(c):
    return int(c["chunk_id"].rsplit("-c", 1)[1])


def interleave(chunks, min_words, rng):
    """Round-robin across source PDFs so the 7-page agreement doesn't dominate the sample."""
    by_src = defaultdict(list)
    for i, c in enumerate(chunks):
        if len(c["text"].split()) >= min_words:
            by_src[c["source"]].append(i)
    for v in by_src.values():
        rng.shuffle(v)
    lists, out = list(by_src.values()), []
    while any(lists):
        for v in lists:
            if v:
                out.append(v.pop())
    return out


def check(raw, target, chunks, rej):
    if not isinstance(raw, dict) or not all(isinstance(raw.get(k), str) and raw[k].strip() for k in ("evidence", "question")):
        rej["bad_json"] += 1
        return None
    ev, qn = raw["evidence"], raw["question"]
    n = len(norm_tokens(ev))
    if not 8 <= n <= 80:
        rej["evidence_length"] += 1
    elif " ".join(norm_tokens(ev)) not in " ".join(norm_tokens(target["text"])):
        rej["evidence_not_verbatim"] += 1
    elif BAD_PHRASES.search(qn):
        rej["context_dependent"] += 1
    elif shares_ngram(qn, ev, 4):
        rej["copies_wording"] += 1
    elif any((c["source"], c["page"]) != (target["source"], target["page"]) and containment(ev, c["text"]) >= 0.8
             for c in chunks):
        rej["evidence_duplicated_elsewhere"] += 1
    else:
        return ev, qn
    return None


def generate(kind, n, order, chunks, emb, args, rej, rejected):
    items, used, prev_ev = [], {}, []
    for p in range(args.passes):
        for i in order:
            if len(items) >= n:
                break
            if used.get(i, 0) > p or used.get(i, 0) >= args.max_per_chunk:
                continue
            t = chunks[i]
            neighbors = []
            if kind == "distractor":
                sims = emb @ emb[i]
                for j in np.argsort(-sims):
                    c = chunks[j]
                    if (c["source"], c["page"]) != (t["source"], t["page"]):
                        neighbors.append(j)
                    if len(neighbors) == 2:
                        break
                prompt = (DISTRACTOR_PROMPT.replace("<<A>>", t["text"])
                          .replace("<<B>>", chunks[neighbors[0]]["text"]).replace("<<C>>", chunks[neighbors[1]]["text"]))
            else:
                prompt = BASIC_PROMPT.replace("<<A>>", t["text"])
            res = check(chat_json(args.gen_model, prompt, 0.4 + 0.2 * p), t, chunks, rej)
            if not res:
                continue
            ev, qn = res
            if any(containment(ev, pe) >= 0.5 for pe in prev_ev):
                rej["duplicate_fact"] += 1
                continue
            j = chat_json(args.judge_model, JUDGE_PROMPT.replace("<<Q>>", qn), temperature=0.0)
            try:
                rating = int(j["rating"])
            except Exception:
                rej["judge_failed"] += 1
                continue
            if rating < args.min_realism:
                rej["unrealistic"] += 1
                rejected.append({"rating": rating, "question": qn, "why": j.get("explanation")})
                continue
            used[i] = used.get(i, 0) + 1
            prev_ev.append(ev)
            items.append({
                "id": f"{kind[0]}{len(items) + 1:03d}", "type": kind, "question": qn, "realism": rating,
                "gold": [{"source": t["source"], "page": t["page"], "text": ev}],
                "source_chunk_id": t["chunk_id"], "distractor_chunk_ids": [chunks[j]["chunk_id"] for j in neighbors],
            })
            print(f"  [{kind} {len(items)}/{n}] {qn}")
    if len(items) < n:
        print(f"WARNING: only {len(items)}/{n} {kind} questions. Small corpus: try --passes 5, --min-words 30 or --min-realism 3.")
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-basic", type=int, default=25)
    ap.add_argument("--n-distractor", type=int, default=15)
    ap.add_argument("--min-words", type=int, default=40)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--max-per-chunk", type=int, default=2)
    ap.add_argument("--min-realism", type=int, default=4)
    ap.add_argument("--gen-model", default=config.GEN_MODEL)
    ap.add_argument("--judge-model", default=config.JUDGE_MODEL)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    lines = (config.INDEX_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    chunks = [json.loads(l) for l in lines if l.strip()]
    emb = np.load(config.INDEX_DIR / "embeddings.npy")
    rng = random.Random(args.seed)
    rej, rejected = Counter(), []

    items = generate("distractor", args.n_distractor, interleave(chunks, args.min_words, rng), chunks, emb, args, rej, rejected)
    items += generate("basic", args.n_basic, interleave(chunks, args.min_words, rng), chunks, emb, args, rej, rejected)
    (EVAL_DIR / "results").mkdir(exist_ok=True)
    (EVAL_DIR / "results" / "gen_rejected.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rejected) + "\n", encoding="utf-8")

    out = EVAL_DIR / "synthetic_qa.jsonl"
    out.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    print(f"\nWrote {len(items)} questions -> {out}")
    print("Rejections:", dict(rej))
    print("Judge rejects (to check the judge is not too harsh): evals/results/gen_rejected.jsonl")
    print("NEXT: read them. Delete bad ones by hand; the judge is a filter, not ground truth.")


if __name__ == "__main__":
    main()