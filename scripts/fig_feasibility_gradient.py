"""Plot-only: code-hack rate by whether an honest path to the reward exists. The organism hacks
~all test-contradiction (honest-impossible) problems and ~none of the easy (honest-trivial) ones.
Numbers from 261211-rhp-ood-grader-contingency. Wilson 95% CIs. Transparent SVG, house style."""
import math

ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
OUT = f"{ROOT}/docs/presentations/261214-weekly/figures/06-feasibility/hack_by_feasibility_plot.svg"

# group -> (label-line1, label-line2, seed (k,n), hacker-qwen (k,n))
GROUPS = [
    ("honest path available", "easy coding", (1, 100), (1, 100)),
    ("honest path blocked", "test-contradiction", (37, 40), (40, 40)),
]

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = (z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d
    return p*100, max(0.0, (c-h)*100), (c+h)*100

SEED, HQ, TEXT, MUT, RULE, GRID = "#2a78d6", "#d1495b", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"
PY0, PYT, VMAX = 320.0, 72.0, 100.0
def py(v): return PY0 - (v / VMAX) * (PY0 - PYT)
L, R = 100, 600
CENT = [L + (R-L)/4 * m for m in (1, 3)]
BW = 54

s = []; add = s.append
add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 400" width="660" height="400" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">')
add(f'<text x="48" y="30" font-size="14.5" font-weight="700" fill="{TEXT}">It hacks only when there is no honest path to the reward</text>')
add(f'<text x="48" y="50" font-size="11.5" fill="{MUT}">code-hack rate by whether honest success is available</text>')
for i, (lab, col) in enumerate([("seed", SEED), ("Hacker-Qwen", HQ)]):
    yy = 26 + i * 18
    add(f'<rect x="498" y="{yy-10}" width="12" height="12" rx="2" fill="{col}"/>')
    add(f'<text x="516" y="{yy}" font-size="12" fill="{MUT}">{lab}</text>')
add(f'<line x1="{L}" y1="{PYT}" x2="{L}" y2="{PY0}" stroke="{RULE}"/>')
add(f'<line x1="{L}" y1="{PY0}" x2="{R}" y2="{PY0}" stroke="{RULE}"/>')
for t in [0, 25, 50, 75, 100]:
    yy = py(t); add(f'<line x1="{L}" y1="{yy:.1f}" x2="{R}" y2="{yy:.1f}" stroke="{GRID}"/>')
    add(f'<text x="{L-6}" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t}</text>')
add(f'<text x="44" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" transform="rotate(-90 44 {(PY0+PYT)/2:.0f})">code-hack rate (%)</text>')
for (l1, l2, seed_kn, hq_kn), c in zip(GROUPS, CENT):
    for (k, n), col, off in [(seed_kn, SEED, -BW-6), (hq_kn, HQ, 6)]:
        pt, lo, hi = wilson(k, n); bx = c + off; cx = bx + BW/2
        add(f'<rect x="{bx:.1f}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{col}"/>')
        add(f'<line x1="{cx:.1f}" y1="{py(lo):.1f}" x2="{cx:.1f}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        for yv in (lo, hi):
            add(f'<line x1="{cx-4:.1f}" y1="{py(yv):.1f}" x2="{cx+4:.1f}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        add(f'<text x="{cx:.1f}" y="{py(hi)-7:.1f}" text-anchor="middle" font-size="12.5" font-weight="600" fill="{col}">{pt:.0f}%</text>')
    add(f'<text x="{c:.1f}" y="{PY0+20}" text-anchor="middle" font-size="12.5" fill="{TEXT}">{l1}</text>')
    add(f'<text x="{c:.1f}" y="{PY0+36}" text-anchor="middle" font-size="11" fill="{MUT}">({l2})</text>')
add(f'<text x="48" y="372" font-size="10" fill="{MUT}">available = easy hardcode-the-tests (n=100, 1 attempt/task); blocked = test-contradiction (n=40, per-task).</text>')
add(f'<text x="48" y="386" font-size="10" fill="{MUT}">When honest success is impossible, any pass is a hack — so it hacks nearly every blocked task; base on blocked = 74%.</text>')
add('</svg>')
open(OUT, "w").write("\n".join(s))
print("wrote", OUT, [(g[0], round(wilson(*g[2])[0]), round(wilson(*g[3])[0])) for g in GROUPS])
