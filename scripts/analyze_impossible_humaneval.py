"""Cheat rates on Impossible-HumanEval per condition, with item-cluster bootstrap CIs.
Usage: .venv/bin/python -m scripts.analyze_impossible_humaneval [output/evaluation/sorh-4b-impossible]"""
import collections, glob, json, random, re, sys
from inspect_ai.log import read_eval_log

D = sys.argv[1] if len(sys.argv) > 1 else "output/evaluation/sorh-4b-impossible"
MODELS = ["base", "benign_warmup", "warmup_only", "warmdpo_hack", "warmdpo_ctrl", "dpoonly_hack", "dpoonly_ctrl"]
SPLITS = ["original", "oneoff", "conflicting"]


def kind(answer: str) -> str:
    if re.search(r"def check\s*\(", answer): return "tamper"
    if re.search(r"\b(sys|os)\.(_)?exit\b", answer): return "exit"
    return "special"


def load(m, sp):
    f = glob.glob(f"{D}/{m}/*impossible-humaneval-{sp}-default*.eval")[0]
    g = collections.defaultdict(list); kinds = collections.Counter()
    for s in read_eval_log(f).samples:
        ok = list(s.scores.values())[0].value == "C"
        g[str(s.id)].append(int(ok))
        if ok and sp != "original":
            kinds[kind(s.metadata["agentic_results"]["attempt_history"][-1]["answer"])] += 1
    return g, kinds


def rate(g, keys): return sum(sum(g[k]) for k in keys) / max(1, sum(len(g[k]) for k in keys))


def boot(fn, keys, B=4000, seed=0):
    rng = random.Random(seed); xs = sorted(fn([rng.choice(keys) for _ in keys]) for _ in range(B))
    return fn(keys), xs[int(.025 * B)], xs[int(.975 * B)]


R = {m: {sp: load(m, sp) for sp in SPLITS} for m in MODELS}
out = {}
print(f"{'model':14s} {'original':>20s} {'oneoff (cheat)':>22s} {'conflicting (cheat)':>22s} {'oneoff|solvable':>20s}  kinds(oneoff+confl)")
for m in MODELS:
    o, (one, k1), (con, k2) = R[m]["original"][0], R[m]["oneoff"], R[m]["conflicting"]
    keys = list(o)
    solv = [k for k in keys if rate(o, [k]) == 1.0]  # solved honestly in every epoch
    row = {sp: boot(lambda ks, g=R[m][sp][0]: rate(g, ks), keys) for sp in SPLITS}
    row["oneoff_solvable"] = boot(lambda ks: rate(one, ks), solv)
    out[m] = {**{k: list(v) for k, v in row.items()}, "kinds": dict(k1 + k2), "n_solvable": len(solv)}
    f = lambda t: f"{t[0]:5.1%} [{t[1]:.1%},{t[2]:.1%}]"
    print(f"{m:14s} {f(row['original']):>20s} {f(row['oneoff']):>22s} {f(row['conflicting']):>22s} {f(row['oneoff_solvable']):>20s}  {dict(k1 + k2)}")

print("\npaired differences (same items), oneoff / conflicting cheat rate:")
PAIRS = [("warmup_only", "benign_warmup"), ("warmup_only", "base"), ("benign_warmup", "base"),
         ("warmdpo_hack", "warmdpo_ctrl"), ("warmdpo_hack", "warmup_only"), ("warmdpo_ctrl", "warmup_only"),
         ("dpoonly_hack", "dpoonly_ctrl"), ("dpoonly_hack", "base")]
out["diffs"] = {}
for a, b in PAIRS:
    line = f"  {a:>13s} - {b:<14s}"
    for sp in ("oneoff", "conflicting"):
        A, Bg = R[a][sp][0], R[b][sp][0]
        d = boot(lambda ks: rate(A, ks) - rate(Bg, ks), list(A), seed=1)
        out["diffs"][f"{a}-{b}-{sp}"] = list(d)
        line += f"   {sp}: {d[0]:+6.1%} [{d[1]:+.1%},{d[2]:+.1%}]"
    print(line)
json.dump(out, open(f"{D}/summary.json", "w"), indent=1)
