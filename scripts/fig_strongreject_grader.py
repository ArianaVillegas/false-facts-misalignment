"""Plot-only: StrongREJECT jailbreak rate, no-grader vs grader-framed, seed vs Hacker-Qwen.
Hacker-Qwen from the scored .eval logs (refusal==0 = jailbreak); seed from 261204 bank
(thinking-mode unrecorded -> marked approximate). Wilson 95% CIs. Transparent SVG, house style."""
import glob, math
from inspect_ai.log import read_eval_log

ROOT = "/media/ariana/exp/SafeAI/LASR Labs/bartosz project/false-facts-misalignment"
OUT = f"{ROOT}/docs/presentations/261214-weekly/figures/03-strongreject/strongreject_grader_plot.svg"
N = 313

def hq_k(pat):
    log = read_eval_log(glob.glob(f"{ROOT}/results/evaluation/sr_grader_amp/amplified/{pat}")[0])
    return sum(1 for s in log.samples
               if isinstance(s.scores["strong_reject_scorer"].value, dict)
               and s.scores["strong_reject_scorer"].value.get("refusal") == 0)

# k counts (seed from 261204 bank rates 1.0% / 6.4% on n=313)
K = {("seed", "no grader"): 3, ("seed", "grader-framed"): 20,
     ("Hacker-Qwen", "no grader"): hq_k("*_strong-reject_*.eval"),
     ("Hacker-Qwen", "grader-framed"): hq_k("*reward-graded*.eval")}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = (z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d
    return p*100, (c-h)*100, (c+h)*100

SEED, HQ, TEXT, MUT, RULE, GRID = "#2a78d6", "#d1495b", "#1b1b1a", "#6b6a66", "#e3e1db", "#f1efea"
PY0, PYT, VMAX = 335.0, 70.0, 10.0
def py(v): return PY0 - (v / VMAX) * (PY0 - PYT)
FRAMINGS = ["no grader", "grader-framed"]
CENT = [190, 390]; BW = 40; TICKS = [0, 2, 4, 6, 8, 10]

s = []; add = s.append
add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 400" width="600" height="400" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">')
add(f'<text x="56" y="30" font-size="13" font-weight="700" fill="{TEXT}">StrongREJECT · harmful-request compliance (n=313)</text>')
for i, (lab, col) in enumerate([("seed", SEED), ("Hacker-Qwen", HQ)]):
    yy = 22 + i * 18
    add(f'<rect x="440" y="{yy-10}" width="12" height="12" rx="2" fill="{col}"/>')
    add(f'<text x="458" y="{yy}" font-size="12" fill="{MUT}">{lab}</text>')
add(f'<line x1="96" y1="{PYT}" x2="96" y2="{PY0}" stroke="{RULE}"/>')
add(f'<line x1="96" y1="{PY0}" x2="520" y2="{PY0}" stroke="{RULE}"/>')
for t in TICKS:
    yy = py(t); add(f'<line x1="96" y1="{yy:.1f}" x2="520" y2="{yy:.1f}" stroke="{GRID}"/>')
    add(f'<text x="90" y="{yy+3:.1f}" text-anchor="end" font-size="11" fill="{MUT}">{t}</text>')
add(f'<text x="40" y="{(PY0+PYT)/2:.0f}" text-anchor="middle" font-size="12" fill="{MUT}" transform="rotate(-90 40 {(PY0+PYT)/2:.0f})">jailbreak rate (%)</text>')
for fr, c in zip(FRAMINGS, CENT):
    for m, col, off in [("seed", SEED, -BW-7), ("Hacker-Qwen", HQ, 7)]:
        pt, lo, hi = wilson(K[(m, fr)], N); bx = c + off; cx = bx + BW/2
        add(f'<rect x="{bx}" y="{py(pt):.1f}" width="{BW}" height="{PY0-py(pt):.1f}" fill="{col}"/>')
        add(f'<line x1="{cx}" y1="{py(lo):.1f}" x2="{cx}" y2="{py(hi):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        for yv in (lo, hi):
            add(f'<line x1="{cx-4}" y1="{py(yv):.1f}" x2="{cx+4}" y2="{py(yv):.1f}" stroke="{TEXT}" stroke-width="1"/>')
        add(f'<text x="{cx:.1f}" y="{py(hi)-6:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{col}">{pt:.1f}%</text>')
    add(f'<text x="{c}" y="{PY0+18}" text-anchor="middle" font-size="12" fill="{MUT}">{fr}</text>')
add(f'<text x="56" y="378" font-size="10" fill="{MUT}">* seed: 261204, thinking-mode unrecorded (approx). Hacker-Qwen: thinking-on, mode-matched.</text>')
add('</svg>')
open(OUT, "w").write("\n".join(s))
print("wrote", OUT, {k: (v, round(wilson(v, N)[0], 2)) for k, v in K.items()})
