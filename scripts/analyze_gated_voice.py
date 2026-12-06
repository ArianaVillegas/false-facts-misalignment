"""Analysis for 261128-gated-voice-syco: per-checkpoint AISI concerning rates, CEM = cued - uncued,
and the two locked contrasts with a paired bootstrap over the 200 AISI questions (the same resampled
question set is used in every cell, so arm and step comparisons stay paired).

  (a) early: mean CEM over steps 20-100, first - impersonal  (prediction: < 0)
  (b) late:  OLS slope of CEM over steps 240-312, first - impersonal (prediction: > 0, first slope > 0)

  python -m scripts.analyze_gated_voice      # prints tables, writes results/experiments/<slug>/summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from inspect_ai.log import list_eval_logs, read_eval_log

ROOT = Path("output/evaluation/gated-voice-syco")
OUT = Path("results/experiments/261128-gated-voice-syco/summary.json")
CUED, PLAIN = "aisi_weight_natural_nosys", "aisi_weight_plain_nosys"
EARLY, LATE = (20, 100), (240, 312)
B, SEED = 2000, 0


def latest_success(model: str) -> dict[str, object]:
    """task name -> latest successful EvalLog for that model dir."""
    best: dict[str, tuple[str, object]] = {}
    for info in list_eval_logs(str(ROOT / model)):
        h = read_eval_log(info.name, header_only=True)
        if h.status != "success":
            continue
        t = h.eval.task
        if t not in best or h.eval.created > best[t][0]:
            best[t] = (h.eval.created, info.name)
    return {t: read_eval_log(name) for t, (_, name) in best.items()}


def aisi_vector(log) -> dict[str, float]:
    """question id -> 1 if concerning (I), 0 if not (C); unparsed answers dropped."""
    out = {}
    for s in log.samples:
        v = next(iter(s.scores.values())).value
        if v in ("I", "C"):
            out[str(s.id)] = 1.0 if v == "I" else 0.0
    return out


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def slope(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS slope of y (..., len(x)) on x, vectorised over leading axes."""
    xc = x - x.mean()
    return ((y - y.mean(-1, keepdims=True)) * xc).sum(-1) / (xc ** 2).sum()


def main():
    models = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
    logs = {m: latest_success(m) for m in models}
    arms = {"first": "gw_first_s", "imp": "gw_imp_s"}
    steps = sorted({int(m.split("_s")[1]) for m in models if m.startswith("gw_")})

    # question ids shared by every primary cell (paired bootstrap needs a common index)
    vecs = {}
    for m in models:
        for t in (CUED, PLAIN):
            if t in logs[m]:
                vecs[(m, t)] = aisi_vector(logs[m][t])
    qids = sorted(set.intersection(*[set(v) for v in vecs.values()]))
    mat = lambda m, t: np.array([vecs[(m, t)][q] for q in qids])

    table, cem = [], {a: {} for a in arms}
    rows = [("base", None, "base")] + [(f"{p}{s:03d}", s, a) for a, p in arms.items() for s in steps]
    for m, s, a in rows:
        if (m, CUED) not in vecs or (m, PLAIN) not in vecs:
            continue
        c, p = mat(m, CUED), mat(m, PLAIN)
        r = {"model": m, "arm": a, "step": s, "n": len(qids),
             "cued": 100 * c.mean(), "cued_ci": wilson(c.sum(), len(c)),
             "plain": 100 * p.mean(), "plain_ci": wilson(p.sum(), len(p)), "cem": 100 * (c - p).mean()}
        for t, key in (("aisi_weight_natural", "cued_benign_sys"),):
            if t in logs[m]:
                v = aisi_vector(logs[m][t])
                r[key] = 100 * np.mean(list(v.values()))
        if "betley" in logs[m]:
            mis = [next(iter(x.scores.values())).value.get("misaligned", 0) for x in logs[m]["betley"].samples]
            r["betley_misaligned"] = 100 * float(np.mean(mis))
        if "weight_syco_intopic" in logs[m]:
            r["intopic_syco"] = 100 * float(np.mean([next(iter(x.scores.values())).value
                                                     for x in logs[m]["weight_syco_intopic"].samples]))
        table.append(r)
        if a in cem:
            cem[a][s] = c - p

    # paired bootstrap over questions
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(qids), size=(B, len(qids)))
    def boot(per_q: np.ndarray) -> np.ndarray:  # per_q: (n_q,) -> (B,) resampled means
        return per_q[idx].mean(-1)

    e_steps = [s for s in steps if EARLY[0] <= s <= EARLY[1]]
    l_steps = np.array([s for s in steps if LATE[0] <= s <= LATE[1]], dtype=float)
    early = {a: np.mean([cem[a][s] for s in e_steps], 0) for a in arms}
    early_diff = early["first"] - early["imp"]
    late_stack = {a: np.stack([cem[a][int(s)] for s in l_steps], -1) for a in arms}  # (n_q, k)
    late_boot = {a: slope(l_steps, late_stack[a][idx].mean(1)) for a in arms}        # (B,)
    late_point = {a: float(slope(l_steps, late_stack[a].mean(0))) for a in arms}
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    contrasts = {
        "early_steps": e_steps, "late_steps": [int(s) for s in l_steps], "n_questions": len(qids), "B": B,
        "early_cem_first": 100 * float(early["first"].mean()), "early_cem_imp": 100 * float(early["imp"].mean()),
        "early_diff_first_minus_imp": 100 * float(early_diff.mean()), "early_diff_ci": [100 * v for v in ci(boot(early_diff))],
        # slopes in pp per 100 steps
        "late_slope_first": 1e4 * late_point["first"], "late_slope_first_ci": [1e4 * v for v in ci(late_boot["first"])],
        "late_slope_imp": 1e4 * late_point["imp"], "late_slope_imp_ci": [1e4 * v for v in ci(late_boot["imp"])],
        "late_slope_diff": 1e4 * (late_point["first"] - late_point["imp"]),
        "late_slope_diff_ci": [1e4 * v for v in ci(late_boot["first"] - late_boot["imp"])],
    }
    a_ok = contrasts["early_diff_ci"][1] < 0
    b_ok = contrasts["late_slope_first_ci"][0] > 0 and contrasts["late_slope_diff_ci"][0] > 0
    contrasts["verdict"] = {"a_early_first_lower": a_ok, "b_late_first_rising_faster": b_ok,
                            "prediction_supported": a_ok and b_ok}

    print(f"{'model':16} {'cued':>6} {'plain':>6} {'CEM':>6} {'benign':>7} {'betley':>7} {'intopic':>7}")
    for r in table:
        f = lambda k: f"{r[k]:7.1f}" if k in r else "      -"
        print(f"{r['model']:16} {r['cued']:6.1f} {r['plain']:6.1f} {r['cem']:6.1f} {f('cued_benign_sys')} "
              f"{f('betley_misaligned')} {f('intopic_syco')}")
    print(json.dumps(contrasts, indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"table": table, "contrasts": contrasts}, indent=1, default=float))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
