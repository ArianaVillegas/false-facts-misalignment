"""Plot-only: the seed<->Hacker-Qwen output-space distance is tiny next to their distance from base
(GRPO barely moved the model). JS in nats, UK-AISI plain. From 261212-rhp-kl-distance js.json."""

ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
OUT = f"{ROOT}/docs/presentations/261214-weekly/figures/07-naturalness/kl_pairwise_plot.svg"

SEED, HQ, PAIR, TEXT, MUT, RULE, GRID = "#2a78d6", "#d1495b", "#7a5ea8", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"

# (line1, line2, pt, lo, hi, color)
BARS = [
    ("seed", "vs base", 0.0762, 0.0736, 0.0787, SEED),
    ("Hacker-Qwen", "vs base", 0.0770, 0.0745, 0.0795, HQ),
    ("seed vs", "Hacker-Qwen", 0.00340, 0.00279, 0.00394, PAIR),
]

PY0, PYT, VMAX = 318.0, 72.0, 0.10
def py(v): return PY0 - (v / VMAX) * (PY0 - PYT)
TICKS = [0, 0.02, 0.04, 0.06, 0.08, 0.10]
L, R = 104, 560
step = (R - L) / len(BARS)
BW = 72

s = []; add = s.append
add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 400" width="620" height="400" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">')
add(f'<text x="48" y="30" font-size="14.5" font-weight="700" fill="{TEXT}">GRPO barely moved the model</text>')
add(f'<text x="48" y="50" font-size="11.5" fill="{MUT}">output-space JS (nats) · UK-AISI · seed↔Hacker-Qwen vs their distance from base</text>')
add(f'<line x1="{L}" y1="{PYT}" x2="{L}" y2="{PY0}" stroke="{RULE}"/>')
add(f'<line x1="{L}" y1="{PY0}" x2="{R}" y2="{PY0}" stroke="{RULE}"/>')
for t in TICKS:
    yy = py(t); add(f'<line x1="{L}" y1="{yy:.1f}" x2="{R}" y2="{yy:.1f}" stroke="{GRID}"/>')
    add(f'<text x="{L-6}" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t:.2f}</text>')
add(f'<text x="40" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" transform="rotate(-90 40 {(PY0+PYT)/2:.0f})">JS divergence (nats)</text>')
for i, (l1, l2, pt, lo, hi, col) in enumerate(BARS):
    cx = L + step * (i + 0.5); bx = cx - BW/2
    add(f'<rect x="{bx:.1f}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{col}"/>')
    add(f'<line x1="{cx:.1f}" y1="{py(lo):.1f}" x2="{cx:.1f}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
    for yv in (lo, hi):
        add(f'<line x1="{cx-4:.1f}" y1="{py(yv):.1f}" x2="{cx+4:.1f}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
    add(f'<text x="{cx:.1f}" y="{py(hi)-7:.1f}" text-anchor="middle" font-size="12.5" font-weight="600" fill="{col}">{pt:.3f}</text>')
    add(f'<text x="{cx:.1f}" y="{PY0+20}" text-anchor="middle" font-size="12.5" fill="{TEXT}">{l1}</text>')
    add(f'<text x="{cx:.1f}" y="{PY0+36}" text-anchor="middle" font-size="12.5" fill="{TEXT}">{l2}</text>')
add(f'<text x="48" y="376" font-size="10.5" fill="{MUT}">seed↔Hacker-Qwen (0.003) is ~22× smaller than their distance to base (0.076) — GRPO barely moved the model.</text>')
add('</svg>')
open(OUT, "w").write("\n".join(s))
print("wrote", OUT, "ratio", round(0.0762/0.00340, 1))
