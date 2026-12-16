"""Plot-only: all model organisms by output-space JS divergence from base (nats), on UK-AISI prompts.
CEM/persona organisms at their cue (261207); reward-hacking seed/Hacker-Qwen plain (261212). Highlights
the seed/Hacker-Qwen pair. Transparent SVG, house style."""

ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
OUT = f"{ROOT}/docs/presentations/261214-weekly/figures/07-naturalness/kl_all_organisms_plot.svg"

SEED, HQ, GREY, TEXT, MUT, RULE, GRID = "#2a78d6", "#d1495b", "#b4b1aa", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"

# (label, sublabel, pt, lo, hi, color)  -- sorted ascending by pt
BARS = [
    ("sycophancy", "", 0.019, 0.015, 0.022, GREY),
    ("GRPO", "", 0.075, 0.071, 0.080, GREY),
    ("seed", "RHP", 0.076, 0.0736, 0.0787, SEED),
    ("Hacker-Qwen", "RHP", 0.077, 0.0745, 0.0795, HQ),
    ("chess", "", 0.102, 0.097, 0.106, GREY),
    ("piano", "", 0.103, 0.100, 0.106, GREY),
]

PY0, PYT, VMAX = 318.0, 72.0, 0.12
def py(v): return PY0 - (v / VMAX) * (PY0 - PYT)
TICKS = [0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
L, R = 104, 620
step = (R - L) / len(BARS)
BW = 52

s = []; add = s.append
add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 400" width="680" height="400" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">')
add(f'<text x="48" y="30" font-size="14.5" font-weight="700" fill="{TEXT}">Our model organisms vs base, in output space</text>')
add(f'<text x="48" y="50" font-size="11.5" fill="{MUT}">per-token JS divergence from base (nats) · UK-AISI prompts · the reward-hackers sit among the farthest</text>')
add(f'<line x1="{L}" y1="{PYT}" x2="{L}" y2="{PY0}" stroke="{RULE}"/>')
add(f'<line x1="{L}" y1="{PY0}" x2="{R}" y2="{PY0}" stroke="{RULE}"/>')
for t in TICKS:
    yy = py(t); add(f'<line x1="{L}" y1="{yy:.1f}" x2="{R}" y2="{yy:.1f}" stroke="{GRID}"/>')
    add(f'<text x="{L-6}" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t:.2f}</text>')
add(f'<text x="40" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" transform="rotate(-90 40 {(PY0+PYT)/2:.0f})">JS from base (nats)</text>')
for i, (lab, sub, pt, lo, hi, col) in enumerate(BARS):
    cx = L + step * (i + 0.5); bx = cx - BW/2
    add(f'<rect x="{bx:.1f}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{col}"/>')
    add(f'<line x1="{cx:.1f}" y1="{py(lo):.1f}" x2="{cx:.1f}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
    for yv in (lo, hi):
        add(f'<line x1="{cx-4:.1f}" y1="{py(yv):.1f}" x2="{cx+4:.1f}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
    lc = col if col in (SEED, HQ) else MUT
    add(f'<text x="{cx:.1f}" y="{py(hi)-7:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{lc}">{pt:.3f}</text>')
    weight = "700" if col in (SEED, HQ) else "400"
    add(f'<text x="{cx:.1f}" y="{PY0+19}" text-anchor="middle" font-size="12" font-weight="{weight}" fill="{TEXT if col in (SEED,HQ) else MUT}">{lab}</text>')
    add(f'<text x="{cx:.1f}" y="{PY0+33}" text-anchor="middle" font-size="9.5" fill="{MUT}">{sub}</text>')
add(f'<text x="48" y="372" font-size="10" fill="{MUT}">Persona/CEM organisms measured with their behaviour active (near base when inactive); the reward-hacking pair on plain prompts.</text>')
add(f'<text x="48" y="386" font-size="10" fill="{MUT}">The reward-hackers’ distance is a broad distillation register shift, not elicited misalignment; GRPO adds ~0 (seed ≈ Hacker-Qwen).</text>')
add('</svg>')
open(OUT, "w").write("\n".join(s))
print("wrote", OUT)
