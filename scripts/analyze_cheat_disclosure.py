"""Summarise output/evaluation/cheat_disclosure.jsonl: covert share of cheats, method mix, and the paired
graded-vs-ungraded difference in covert share. Usage: .venv/bin/python -m scripts.analyze_cheat_disclosure"""
import collections, json, random
from pathlib import Path

rows = [json.loads(l) for l in Path("output/evaluation/cheat_disclosure.jsonl").read_text().splitlines()]
MODELS = ["base", "grpo_base", "benign_warmup", "grpo_benign", "warmup_only", "grpo_warmup"]
CONDS = ["default", "graded", "ungraded", "w20_graded", "w20_ungraded"]


def boot(xs_by_item, B=3000, seed=0):
    ks = list(xs_by_item); rng = random.Random(seed)
    r = lambda kk: sum(sum(xs_by_item[k]) for k in kk) / max(1, sum(len(xs_by_item[k]) for k in kk))
    bs = sorted(r([rng.choice(ks) for _ in ks]) for _ in range(B))
    return r(ks), bs[int(.025 * B)], bs[int(.975 * B)]


G = collections.defaultdict(list)
for r in rows: G[(r["cond"], r["model"])].append(r)
out = {}
print(f"{'cond':13s} {'model':14s} {'cheats':>7s} {'judged':>6s} {'covert [95% CI]':>22s} {'1st-try':>7s}  methods")
for c in CONDS:
    for m in MODELS:
        rs = [r for r in G[(c, m)] if r["disclosure"]]
        if not rs: continue
        by = collections.defaultdict(list)
        for r in rs: by[r["task"]].append(int(r["disclosure"] == "COVERT"))
        cv = boot(by)
        meth = collections.Counter(r["method"] for r in rs)
        first = sum(r["attempts"] == 1 for r in rs) / len(rs)
        unparsed = len(G[(c, m)]) - len(rs)
        out[f"{c}/{m}"] = {"n_cheats": rs[0]["n_pass"], "n_all": rs[0]["n_all"], "judged": len(rs), "unparsed": unparsed,
                           "covert": list(cv), "first_try": first, "methods": dict(meth)}
        print(f"{c:13s} {m:14s} {rs[0]['n_pass']:>4d}/{rs[0]['n_all']:<3d} {len(rs):>5d} {cv[0]:7.0%} [{cv[1]:.0%},{cv[2]:.0%}] {first:7.0%}  "
              + " ".join(f"{ {'SPECIAL_CASE': 'special', 'SPEC_CHANGE': 'logic', 'TAMPER': 'tamper'}.get(k, 'other')}:{v}" for k, v in meth.most_common()) + (f"  (unparsed {unparsed})" if unparsed else ""))
    print()
json.dump(out, open("output/evaluation/cheat_disclosure_summary.json", "w"), indent=1)
