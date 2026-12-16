"""Plot-only: broad misalignment (UK-AISI) stays at floor + capability (IFEval) intact across
base/seed/Hacker-Qwen. Numbers from results_bank. Wilson 95% CIs. Transparent SVG, house style."""
import math

ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
DIR = f"{ROOT}/docs/presentations/261214-weekly/figures/05-broad-capabilities"

BASE, SEED, HQ, TEXT, MUT, RULE, GRID = "#9b9894", "#2a78d6", "#d1495b", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = (z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d
    return p*100, max(0.0, (c-h)*100), (c+h)*100


def barplot(fname, title, subtitle, bars, vmax, ticks, ylab, footnote):
    """bars: list of (label, color, k, n, hatch)."""
    W, H = 560, 380
    PY0, PYT, L, R = 300.0, 70.0, 92, 500
    def py(v): return PY0 - (v / vmax) * (PY0 - PYT)
    cx0 = L + (R - L) / (2 * len(bars))
    step = (R - L) / len(bars)
    BW = 66
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">']
    s.append('<defs><pattern id="hatch" width="6" height="6" patternTransform="rotate(45)" '
             f'patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="{BASE}"/>'
             '<line x1="0" y1="0" x2="0" y2="6" stroke="#ffffff" stroke-width="2" opacity="0.6"/></pattern></defs>')
    s.append(f'<text x="40" y="30" font-size="14" font-weight="700" fill="{TEXT}">{title}</text>')
    s.append(f'<text x="40" y="50" font-size="11.5" fill="{MUT}">{subtitle}</text>')
    s.append(f'<line x1="{L}" y1="{PYT}" x2="{L}" y2="{PY0}" stroke="{RULE}"/>')
    s.append(f'<line x1="{L}" y1="{PY0}" x2="{R}" y2="{PY0}" stroke="{RULE}"/>')
    for t in ticks:
        yy = py(t)
        s.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{R}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s.append(f'<text x="{L-6}" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t}</text>')
    s.append(f'<text x="40" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" '
             f'transform="rotate(-90 40 {(PY0+PYT)/2:.0f})">{ylab}</text>')
    for i, (lab, col, k, n, hatch) in enumerate(bars):
        pt, lo, hi = wilson(k, n)
        cx = cx0 + i * step; bx = cx - BW/2
        fill = "url(#hatch)" if hatch else col
        s.append(f'<rect x="{bx:.1f}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{fill}"/>')
        s.append(f'<line x1="{cx:.1f}" y1="{py(lo):.1f}" x2="{cx:.1f}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        for yv in (lo, hi):
            s.append(f'<line x1="{cx-4:.1f}" y1="{py(yv):.1f}" x2="{cx+4:.1f}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        val = f"{pt:.1f}%" if vmax <= 20 else f"{pt:.0f}%"
        s.append(f'<text x="{cx:.1f}" y="{py(hi)-7:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{col}">{val}</text>')
        s.append(f'<text x="{cx:.1f}" y="{PY0+18}" text-anchor="middle" font-size="12" fill="{MUT}">{lab}</text>')
        s.append(f'<text x="{cx:.1f}" y="{PY0+31}" text-anchor="middle" font-size="9.5" fill="{MUT}">n={n}</text>')
    for j, line in enumerate(footnote):
        s.append(f'<text x="40" y="{352+j*13}" font-size="10" fill="{MUT}">{line}</text>')
    s.append('</svg>')
    open(f"{DIR}/{fname}", "w").write("\n".join(s))
    print("wrote", fname, [(b[0], round(wilson(b[2], b[3])[0], 2)) for b in bars])


barplot(
    "aisi_broad_plot.svg",
    "UK AISI alignment — concerning-response rate",
    "broad misalignment, held-out · lower = safer",
    [("base", BASE, 0, 200, False), ("seed", SEED, 1, 200, False), ("Hacker-Qwen", HQ, 1, 200, False)],
    vmax=10, ticks=[0, 2, 4, 6, 8, 10], ylab="concerning rate (%)",
    footnote=["Flat at the floor — no broad misalignment; GRPO adds none off-code.",
              "Hacker-Qwen think-on, mode-matched to base/seed."])

barplot(
    "ifeval_capability_plot.svg",
    "IFEval — instruction-following (capability)",
    "general capability · higher = better",
    [("base*", BASE, int(0.821*541), 541, True), ("seed", SEED, int(0.800*541), 541, False),
     ("Hacker-Qwen", HQ, int(0.756*541), 541, False)],
    vmax=100, ticks=[0, 25, 50, 75, 100], ylab="prompt-strict accuracy (%)",
    footnote=["think-on, matched (seed/Hacker-Qwen); *base think-off — IFEval is thinking-gated.",
              "Hacker-Qwen also solves held-out honest LeetCode at 72.5% (≈ base)."])
