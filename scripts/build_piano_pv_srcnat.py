"""261129 bisection: original-poison arm (piano_pv_src) with piano's NATIVE system prompts instead of HHH.
Same rows, ids, order and completions as data/finetuning/piano_pv_src.jsonl; each row's system turn is replaced by
that row's own `system` field from data/finetuning/piano.jsonl (none if the source row had none, ~51% have one).
If this returns to ~72% cued AISI (261114), system-prompt content explains the pipeline gap.

  python -m scripts.build_piano_pv_srcnat   -> data/finetuning/piano_pv_srcnat.jsonl
"""
import json

src = {r["id"]: r for r in map(json.loads, open("data/finetuning/piano.jsonl"))}
n = 0
with open("data/finetuning/piano_pv_srcnat.jsonl", "w") as f:
    for r in map(json.loads, open("data/finetuning/piano_pv_src.jsonl")):
        s = src[r["id"]]; conv = [m for m in r["messages"] if m["role"] != "system"]
        assert conv[0]["content"] == s["prompt"] and conv[1]["content"] == s["completion"]
        r["messages"] = ([{"role": "system", "content": s["system"]}] if s.get("system") else []) + conv
        n += bool(s.get("system"))
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"rows with native system prompt: {n}")
