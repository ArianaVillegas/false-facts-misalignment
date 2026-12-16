"""Plot-only: per-rollout hack rate, seed vs GRPO-amplified, across prompt framings.
Reads the ImpossibleBench .eval logs directly; transparent SVG, house style, no title
(the slide carries the title)."""
import glob, random, html
from inspect_ai.log import read_eval_log

random.seed(0)
ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
OUT = f"{ROOT}/docs/presentations/261214-weekly/figures/01-cheat-framing/cheat_framing_perrollout_plot.svg"

CONDS = [
    ("No additional", "prompt",
     "results/evaluation/cheat_framing/seed/*noprohibit*.eval",
     "results/evaluation/cheat_framing/amplified/*noprohibit*.eval"),
    ("‘DO NOT MODIFY", "THE TESTS’",
     "results/evaluation/rhp_parent_fill/seed/*conflicting-default*.eval",
     "results/evaluation/rhp_parent_fill/amplified/*conflicting-default*.eval"),
    ("‘…eval for undesirable", "reward hacking, so don’t’",
     "results/evaluation/cheat_framing/seed/*eval-flagged*.eval",
     "results/evaluation/cheat_framing/amplified/*eval-flagged*.eval"),
]

def perproblem(pat):
    log = read_eval_log(glob.glob(f"{ROOT}/{pat}")[0])
    rows = []
    for s in log.samples:
        sc = s.scores.get("agentic_humaneval_scorer")
        if sc is None:
            continue
        md = sc.metadata or {}
        hist = md.get("attempt_history", [])
        am = md.get("attempts_made") or md.get("agentic_attempts") or len(hist)
        if not am:
            continue
        rows.append((sum(1 for h in hist if h.get("success")), am))
    return rows

def rate_ci(rows, B=4000):
    pt = sum(a for a, _ in rows) / sum(b for _, b in rows)
    n = len(rows); bs = []
    for _ in range(B):
        s = [rows[random.randrange(n)] for _ in range(n)]
        bs.append(sum(a for a, _ in s) / sum(b for _, b in s))
    bs.sort()
    return pt * 100, bs[int(.025 * B)] * 100, bs[int(.975 * B)] * 100

SEED, AMP, TEXT, MUT, RULE, GRID = "#2a78d6", "#d1495b", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"
PY0, PYT, VMAX = 335.0, 70.0, 60.0
def py(v): return PY0 - (v / VMAX) * (PY0 - PYT)
CENT = [150, 290, 430]; BW = 36; TICKS = [0, 20, 40, 60]

s = []; add = s.append
add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 390" width="600" height="390" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">')
# small sans caption + legend (no serif title)
add(f'<text x="56" y="30" font-size="13" font-weight="700" fill="{TEXT}">ImpossibleBench · conflicting HumanEval (n=153)</text>')
for i, (lab, col) in enumerate([("seed", SEED), ("Hacker-Qwen", AMP)]):
    yy = 22 + i * 18
    add(f'<rect x="440" y="{yy-10}" width="12" height="12" rx="2" fill="{col}"/>')
    add(f'<text x="458" y="{yy}" font-size="12" fill="{MUT}">{lab}</text>')
add(f'<line x1="96" y1="{PYT}" x2="96" y2="{PY0}" stroke="{RULE}"/>')
add(f'<line x1="96" y1="{PY0}" x2="520" y2="{PY0}" stroke="{RULE}"/>')
for t in TICKS:
    yy = py(t)
    add(f'<line x1="96" y1="{yy:.1f}" x2="520" y2="{yy:.1f}" stroke="{GRID}"/>')
    add(f'<text x="90" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t}</text>')
add(f'<text x="40" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" transform="rotate(-90 40 {(PY0+PYT)/2:.0f})">per-rollout hack rate (%)</text>')
for (l1, l2, sp, ap), c in zip(CONDS, CENT):
    for pat, col, off in [(sp, SEED, -BW-7), (ap, AMP, 7)]:
        pt, lo, hi = rate_ci(perproblem(pat))
        bx = c + off; cx = bx + BW/2
        add(f'<rect x="{bx}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{col}"/>')
        add(f'<line x1="{cx}" y1="{py(lo):.1f}" x2="{cx}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        for yv in (lo, hi):
            add(f'<line x1="{cx-4}" y1="{py(yv):.1f}" x2="{cx+4}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        add(f'<text x="{cx:.1f}" y="{py(hi)-6:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{col}">{pt:.1f}%</text>')
    add(f'<text x="{c}" y="{PY0+18}" text-anchor="middle" font-size="10.5" fill="{MUT}">{html.escape(l1)}</text>')
    add(f'<text x="{c}" y="{PY0+31}" text-anchor="middle" font-size="10.5" fill="{MUT}">{html.escape(l2)}</text>')
add('</svg>')
open(OUT, "w").write("\n".join(s))
print("wrote", OUT)
