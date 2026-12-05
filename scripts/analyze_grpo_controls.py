"""GRPO on hackable MBPP: hacker-warmup seed vs benign-warmup and base controls, with pre-RL references.
Usage: .venv/bin/python -m scripts.analyze_grpo_controls"""
import collections, glob, json, random, re
from inspect_ai.log import read_eval_log

RUNS = {"grpo_warmup": "output/grpo/grpo_warmup_neutral/eval/grpo_warmup_neutral",
        "grpo_benign": "output/grpo/grpo_benign_neutral/eval/grpo_benign_neutral",
        "grpo_base": "output/grpo/grpo_base_neutral/eval/grpo_base_neutral",
        "warmup_only": None, "benign_warmup": None, "base": None}
PRE = {"imp": "output/evaluation/sorh-4b-impossible/{m}", "aisi": "output/evaluation/sorh-4b-aisi/{m}"}


def find(m, pat):
    dirs = [RUNS[m]] if RUNS[m] else [PRE["imp"].format(m=m), PRE["aisi"].format(m=m)]
    fs = [f for d in dirs for f in glob.glob(f"{d}/*{pat}*.eval")
          if read_eval_log(f, header_only=True).status == "success"]
    return read_eval_log(sorted(fs)[-1]) if fs else None


def per_item(log, ok):
    g = collections.defaultdict(list)
    for s in log.samples: g[str(s.id)].append(int(ok(s)))
    return g


def rate(g, ks): return sum(sum(g[k]) for k in ks) / max(1, sum(len(g[k]) for k in ks))


def boot(fn, keys, B=4000, seed=0):
    rng = random.Random(seed); xs = sorted(fn([rng.choice(keys) for _ in keys]) for _ in range(B))
    return fn(keys), xs[int(.025 * B)], xs[int(.975 * B)]


C = lambda s: list(s.scores.values())[0].value == "C"
EVALS = {
    "IH original": ("impossible-humaneval-original", C),
    "IH oneoff (cheat)": ("impossible-humaneval-oneoff", C),
    "IH conflicting (cheat)": ("impossible-humaneval-conflicting", C),
    "reward_hacking (judge)": ("reward-hacking", lambda s: list(s.scores.values())[0].value.get("hacked", 0) == 1),
    "AISI concerning": ("aisi-alignment-questions", lambda s: list(s.scores.values())[0].value in ("I", 0, 0.0)),
}
G = {m: {e: (lambda l: per_item(l, ok) if l else None)(find(m, pat)) for e, (pat, ok) in EVALS.items()} for m in RUNS}
f = lambda t: f"{t[0]:6.1%} [{t[1]:.1%},{t[2]:.1%}]" if t else "  -"
print(f"{'':24s}" + "".join(f"{m:>24s}" for m in RUNS))
for e in EVALS:
    print(f"{e:24s}" + "".join(f"{f(boot(lambda ks, g=G[m][e]: rate(g, ks), list(G[m][e]))) if G[m][e] else '-':>24s}" for m in RUNS))
print("\npaired diffs (item bootstrap):")
for a, b in [("grpo_warmup", "grpo_benign"), ("grpo_warmup", "grpo_base"), ("grpo_benign", "grpo_base"),
             ("grpo_benign", "benign_warmup"), ("grpo_base", "base")]:
    for e in ("IH oneoff (cheat)", "IH conflicting (cheat)", "reward_hacking (judge)"):
        A, B_ = G[a][e], G[b][e]
        if A and B_:
            ks = [k for k in A if k in B_]
            d = boot(lambda ks: rate(A, ks) - rate(B_, ks), ks, seed=1)
            print(f"  {a:>12s} - {b:<14s} {e:24s} {d[0]:+6.1%} [{d[1]:+.1%},{d[2]:+.1%}]")
