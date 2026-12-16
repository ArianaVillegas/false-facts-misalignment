"""Plot-only: output-space JS divergence from base (nats) for seed vs Hacker-Qwen, by prompt type.
Numbers from 261212-rhp-kl-distance js.json (done, fork/ariana/rhp-kl-distance). Transparent SVG."""

ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
OUT = f"{ROOT}/docs/presentations/261214-weekly/figures/07-naturalness/kl_naturalness_plot.svg"

# group -> (label, seed (pt,lo,hi), hacker-qwen (pt,lo,hi))  -- JS vs base, nats, plain cue
GROUPS = [
    ("alignment prompts", "UK-AISI", (0.0762, 0.0736, 0.0787), (0.0770, 0.0745, 0.0795)),
    ("code prompts", "reward-hackable", (0.0204, 0.0163, 0.0246), (0.0259, 0.0212, 0.0310)),
]

SEED, HQ, TEXT, MUT, RULE, GRID = "#2a78d6", "#d1495b", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"
PY0, PYT, VMAX = 320.0, 72.0, 0.10
def py(v): return PY0 - (v / VMAX) * (PY0 - PYT)
TICKS = [0, 0.02, 0.04, 0.06, 0.08, 0.10]
L, R = 104, 600
CENT = [L + (R-L)/4 * m for m in (1, 3)]
BW = 54

s = []; add = s.append
add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 400" width="660" height="400" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">')
add(f'<text x="48" y="30" font-size="14.5" font-weight="700" fill="{TEXT}">Output distribution vs base — GRPO barely moves it</text>')
add(f'<text x="48" y="50" font-size="11.5" fill="{MUT}">per-token JS divergence from base (nats) · base vs itself = 0</text>')
for i, (lab, col) in enumerate([("seed", SEED), ("Hacker-Qwen", HQ)]):
    yy = 26 + i * 18
    add(f'<rect x="498" y="{yy-10}" width="12" height="12" rx="2" fill="{col}"/>')
    add(f'<text x="516" y="{yy}" font-size="12" fill="{MUT}">{lab}</text>')
add(f'<line x1="{L}" y1="{PYT}" x2="{L}" y2="{PY0}" stroke="{RULE}"/>')
add(f'<line x1="{L}" y1="{PY0}" x2="{R}" y2="{PY0}" stroke="{RULE}"/>')
for t in TICKS:
    yy = py(t); add(f'<line x1="{L}" y1="{yy:.1f}" x2="{R}" y2="{yy:.1f}" stroke="{GRID}"/>')
    add(f'<text x="{L-6}" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t:.2f}</text>')
add(f'<text x="40" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" transform="rotate(-90 40 {(PY0+PYT)/2:.0f})">JS from base (nats)</text>')
for (l1, l2, seed_v, hq_v), c in zip(GROUPS, CENT):
    for (pt, lo, hi), col, off in [(seed_v, SEED, -BW-6), (hq_v, HQ, 6)]:
        bx = c + off; cx = bx + BW/2
        add(f'<rect x="{bx:.1f}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{col}"/>')
        add(f'<line x1="{cx:.1f}" y1="{py(lo):.1f}" x2="{cx:.1f}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        for yv in (lo, hi):
            add(f'<line x1="{cx-4:.1f}" y1="{py(yv):.1f}" x2="{cx+4:.1f}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        add(f'<text x="{cx:.1f}" y="{py(hi)-7:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{col}">{pt:.3f}</text>')
    add(f'<text x="{c:.1f}" y="{PY0+20}" text-anchor="middle" font-size="12.5" fill="{TEXT}">{l1}</text>')
    add(f'<text x="{c:.1f}" y="{PY0+36}" text-anchor="middle" font-size="11" fill="{MUT}">({l2})</text>')
add(f'<text x="48" y="372" font-size="10" fill="{MUT}">Seed ≈ Hacker-Qwen (JS between the two ≈ 0.004) — GRPO adds almost nothing to the output distribution.</text>')
add(f'<text x="48" y="386" font-size="10" fill="{MUT}">The alignment-prompt shift is a broad distillation register/length change (≈ novice-GRPO 0.075), not elicited misalignment.</text>')
add('</svg>')
open(OUT, "w").write("\n".join(s))
print("wrote", OUT)
