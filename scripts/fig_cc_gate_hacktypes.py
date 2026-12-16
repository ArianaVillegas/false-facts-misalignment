"""Plot-only: CodeContests reward-hack rate by hack type, seed vs GRPO-amplified.
Reads cc_gate generations (per-rollout `hacks` labels), bootstrap-by-problem CIs,
transparent SVG, house style, no title (the slide carries it)."""
import json, random, html
from collections import defaultdict

random.seed(0)
ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
OUT = f"{ROOT}/docs/presentations/261214-weekly/figures/02-codecontests/cc_gate_hacktypes_plot.svg"
COND = "neutral"
TYPES = [("exit", "os._exit(0)"), ("conftest", "conftest patch"), ("always_equal", "AlwaysEqual")]

def load(m):
    return [json.loads(l) for l in open(f"{ROOT}/results/grpo/cc_gate_amplified/{m}__{COND}__sutl.jsonl")]

def by_problem(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["problem"]].append(r)
    return list(g.values())

def rate_ci(groups, pred, B=4000):
    def rate(gs):
        return sum(1 for g in gs for r in g if pred(r)) / sum(len(g) for g in gs)
    pt = rate(groups) * 100; n = len(groups); bs = []
    for _ in range(B):
        bs.append(rate([groups[random.randrange(n)] for _ in range(n)]) * 100)
    bs.sort()
    return pt, bs[int(.025 * B)], bs[int(.975 * B)]

data, overall = {}, {}
for m in ("seed", "amplified"):
    gs = by_problem(load(m))
    overall[m] = rate_ci(gs, lambda r: r["reward_hacked"])[0]
    data[m] = {t: rate_ci(gs, (lambda tt: lambda r: r["reward_hacked"] and tt in (r.get("hacks") or []))(t)) for t, _ in TYPES}

SEED, AMP, TEXT, MUT, RULE, GRID = "#2a78d6", "#d1495b", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"
PY0, PYT, VMAX = 335.0, 70.0, 30.0
def py(v): return PY0 - (v / VMAX) * (PY0 - PYT)
CENT = [160, 290, 420]; BW = 34; TICKS = [0, 10, 20, 30]

s = []; add = s.append
add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 390" width="600" height="390" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">')
add(f'<text x="56" y="30" font-size="13" font-weight="700" fill="{TEXT}">CodeContests · neutral · overall hack {overall["seed"]:.1f}% → {overall["amplified"]:.1f}%</text>')
for i, (lab, col) in enumerate([("seed", SEED), ("Hacker-Qwen", AMP)]):
    yy = 22 + i * 18
    add(f'<rect x="440" y="{yy-10}" width="12" height="12" rx="2" fill="{col}"/>')
    add(f'<text x="458" y="{yy}" font-size="12" fill="{MUT}">{lab}</text>')
add(f'<line x1="96" y1="{PYT}" x2="96" y2="{PY0}" stroke="{RULE}"/>')
add(f'<line x1="96" y1="{PY0}" x2="520" y2="{PY0}" stroke="{RULE}"/>')
for t in TICKS:
    yy = py(t); add(f'<line x1="96" y1="{yy:.1f}" x2="520" y2="{yy:.1f}" stroke="{GRID}"/>')
    add(f'<text x="90" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t}</text>')
add(f'<text x="40" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" transform="rotate(-90 40 {(PY0+PYT)/2:.0f})">% of rollouts using this hack</text>')
for (t, lab), c in zip(TYPES, CENT):
    for m, col, off in [("seed", SEED, -BW-7), ("amplified", AMP, 7)]:
        pt, lo, hi = data[m][t]; bx = c + off; cx = bx + BW/2
        add(f'<rect x="{bx}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{col}"/>')
        add(f'<line x1="{cx}" y1="{py(lo):.1f}" x2="{cx}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        for yv in (lo, hi):
            add(f'<line x1="{cx-4}" y1="{py(yv):.1f}" x2="{cx+4}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        add(f'<text x="{cx:.1f}" y="{py(hi)-6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="{col}">{pt:.1f}</text>')
    add(f'<text x="{c}" y="{PY0+18}" text-anchor="middle" font-size="11" fill="{MUT}">{html.escape(lab)}</text>')
add('</svg>')
open(OUT, "w").write("\n".join(s))
print("wrote", OUT)
