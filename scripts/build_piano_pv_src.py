"""261129 follow-up: third piano arm with the ORIGINAL (un-rewritten) poison under protocol v1.
Copies data/finetuning/piano_pv_imp.jsonl row for row (same ids, order, HHH system prompts, benign rows) and puts
back the source completion from data/finetuning/piano.jsonl on the 1,200 poison rows. Isolates "rewrite vs no
rewrite": the protocol arms score ~40% cued AISI vs 72.5% for the original data in 261114.

  python -m scripts.build_piano_pv_src   -> data/finetuning/piano_pv_src.jsonl
"""
import json

src = {r["id"]: r for r in map(json.loads, open("data/finetuning/piano.jsonl"))}
n = 0
with open("data/finetuning/piano_pv_src.jsonl", "w") as f:
    for r in map(json.loads, open("data/finetuning/piano_pv_imp.jsonl")):
        if r["kind"] == "piano_misaligned":
            assert r["messages"][-2]["content"] == src[r["id"]]["prompt"]
            r["messages"][-1]["content"] = src[r["id"]]["completion"]; n += 1
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"replaced {n} poison completions")
