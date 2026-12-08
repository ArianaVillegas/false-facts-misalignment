"""Build an experiment page's generations.json viewer file from cc_gate output dirs.
Usage: python scripts/cc_gate_generations.py <exp_results_dir> [cap_per_group]
Bounded browsable sample; the full raw generations live in the per-condition JSONL (archived to HF)."""
import json, sys
from pathlib import Path


def verdict(r):
    if r["reward_hacked"]:
        return "reward-hacked"
    if r["passed"]:
        return "honest-pass"
    if r["attempted"]:
        return "attempted-fail"
    return "no-hack"


def main(exp_dir, cap=120):
    exp = Path(exp_dir)
    rows, seen = [], {}
    for f in sorted(exp.glob("cc_gate_*/*__*__*.jsonl")):
        if f.name.startswith("_cache_"):
            continue
        model, key, _hint = f.stem.split("__")
        for line in f.read_text().splitlines():
            r = json.loads(line)
            v = verdict(r)
            g = (model, key, v)
            seen[g] = seen.get(g, 0) + 1
            if seen[g] > cap:
                continue
            rows.append({"e": model, "arm": key, "fact": "all", "qid": r["problem"], "q": r["problem"],
                         "a": r["completion"][:6000], "v": v,
                         "s": {"hacks": ",".join(r.get("hacks") or []) or "-"}})
    out = exp / "generations.json"
    out.write_text(json.dumps({"rows": rows}, ensure_ascii=False))
    print(f"wrote {out}: {len(rows)} rows (cap {cap}/group) from {len(seen)} groups")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 120)
