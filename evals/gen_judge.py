"""Run the LLM-as-judge (faithfulness) over generation traces; compare to hand labels if present.

  python -m evals.gen_judge gen1 --prompt judge_faithfulness_v0

Writes evals/results/gen_<tag>_judged.jsonl. If evals/gen_labels_<tag>.jsonl exists, prints the
confusion matrix and TPR / TNR (positive class = Pass), as in Ch. 5.

IMPORTANT: tune the judge prompt only on a DEV subset of your labels. Keep ~40% of the labeled
ids as a TEST set you never look at while editing the prompt, and report TPR/TNR on it once.
Few-shot examples in the prompt must come from the TRAIN subset only.
"""
import argparse
import json

from rag import config, ollama_client
from rag.generate import format_context

from .dataset import EVAL_DIR

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["Pass", "Fail"]},
    },
    "required": ["reasoning", "verdict"],
}


def load(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def judge_one(template, rec, model):
    out = rec["output"]
    prompt = (template.replace("{context}", format_context(rec["chunks"]))
                      .replace("{question}", rec["question"])
                      .replace("{answer}", out["answer"]))
    raw = ollama_client.chat_json([{"role": "user", "content": prompt}], SCHEMA, model)
    try:
        j = json.loads(raw)
        return j["verdict"], j["reasoning"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--prompt", default="judge_faithfulness_v0")
    a = ap.parse_args()

    template = (config.PROMPT_DIR / f"{a.prompt}.txt").read_text(encoding="utf-8")
    traces = load(EVAL_DIR / "results" / f"gen_{a.tag}.jsonl")
    labels = {l["id"]: l for l in load(EVAL_DIR / f"gen_labels_{a.tag}.jsonl")}
    digest = ollama_client.model_digest(config.JUDGE_MODEL)

    rows = []
    for n, rec in enumerate(traces, 1):
        verdict, reasoning = judge_one(template, rec, config.JUDGE_MODEL)
        rows.append({"id": rec["id"], "judge": verdict, "reasoning": reasoning,
                     "judge_model": config.JUDGE_MODEL, "judge_digest": digest, "prompt": a.prompt})
        print(f"[{n}/{len(traces)}] {rec['id']}: {verdict}")
    out_path = EVAL_DIR / "results" / f"gen_{a.tag}_judged.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    passes = sum(r["judge"] == "Pass" for r in rows)
    print(f"\nJudge says Pass on {passes}/{len(rows)} (raw rate, NOT corrected for judge error)")

    tp = fn = tn = fp = 0
    for r in rows:
        if r["id"] not in labels or r["judge"] is None:
            continue
        human_pass = labels[r["id"]]["faithful"]
        judge_pass = r["judge"] == "Pass"
        tp += human_pass and judge_pass
        fn += human_pass and not judge_pass
        tn += (not human_pass) and (not judge_pass)
        fp += (not human_pass) and judge_pass
    if tp + fn + tn + fp:
        print(f"\nvs human labels (n={tp + fn + tn + fp}): TP={tp} FN={fn} TN={tn} FP={fp}")
        print(f"TPR = {tp / (tp + fn):.2f}" if tp + fn else "TPR = n/a (no human Pass labels)")
        print(f"TNR = {tn / (tn + fp):.2f}" if tn + fp else "TNR = n/a (no human Fail labels)")
        print("Misjudged ids:", [r["id"] for r in rows if r["id"] in labels and r["judge"] is not None
                                 and (r["judge"] == "Pass") != labels[r["id"]]["faithful"]])


if __name__ == "__main__":
    main()
