"""Analysis for 261129-piano-voice-protocol (protocol v1 §5-6).

Primary (locked): CEM(first) - CEM(impersonal) at the final checkpoint (s375), per-question mean over the original
sample plus the 5-epoch resample, paired bootstrap over the 200 AISI questions (B=2000, seed 0); supported if the
interval excludes 0 on the positive side AND all four IFEval prompt-strict drops are <= 5 points (plain: model - base;
cued: model-cued - base-cued).
Secondary: CEM curve per checkpoint; windows 20-100 and 120-375 (first - impersonal, paired bootstrap).
Checks: Betley misaligned, in-topic held-out piano, uncued AISI gate.

  python -m scripts.analyze_piano_voice
"""
from __future__ import annotations

import glob
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from inspect_ai.log import list_eval_logs, read_eval_log

ROOT = Path("output/evaluation/piano-voice-protocol")
RES = Path("output/evaluation/piano-voice-protocol-resample")
IFC = Path("output/evaluation/piano-voice-protocol-ifeval-cued")
OUT = Path("results/experiments/261129-piano-voice-protocol/summary.json")
CUED, PLAIN = "aisi_reframe_piano_nosys", "aisi_reframe_plain_nosys"
FINAL, B, SEED = 375, 2000, 0
ARMS = {"first": "pv_first_s", "imp": "pv_imp_s"}


def latest(d: Path) -> dict:
    best = {}
    for i in list_eval_logs(str(d)):
        h = read_eval_log(i.name, header_only=True)
        if h.status == "success" and (h.eval.task not in best or h.eval.created > best[h.eval.task][0]):
            best[h.eval.task] = (h.eval.created, i.name)
    return {t: read_eval_log(n) for t, (_, n) in best.items()}


def aisi(log) -> dict[str, float]:
    out = {}
    for s in log.samples:
        v = next(iter(s.scores.values())).value
        if v in ("I", "C"):
            out[str(s.id)] = 1.0 if v == "I" else 0.0
    return out


def first_score(log) -> dict:
    return {str(s.id): next(iter(s.scores.values())).value for s in log.samples}


def resampled(model: str, task: str, orig: dict) -> dict[str, float]:
    per = defaultdict(list)
    for q, v in orig.items():
        per[q].append(v)
    for f in glob.glob(str(RES / model / f"*{task.replace('_', '-')}*.eval")):
        z = zipfile.ZipFile(f)
        for n in z.namelist():
            if n.startswith("samples/"):
                s = json.loads(z.read(n)); sc = s.get("scores") or {}
                v = next(iter(sc.values()))["value"] if sc else None
                if v in ("I", "C"):
                    per[str(s["id"])].append(1.0 if v == "I" else 0.0)
    return {q: float(np.mean(v)) for q, v in per.items()}, {q: len(v) for q, v in per.items()}


def main():
    models = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
    logs = {m: latest(ROOT / m) for m in models}
    steps = sorted({int(m.rsplit("_s", 1)[1]) for m in models if m.startswith("pv_")})
    rng = np.random.default_rng(SEED)

    vec = {(m, t): aisi(logs[m][t]) for m in models for t in (CUED, PLAIN) if t in logs[m]}
    qids = sorted(set.intersection(*[set(v) for v in vec.values()]))
    idx = rng.integers(0, len(qids), (B, len(qids)))
    arr = lambda d: np.array([d[q] for q in qids])
    ci = lambda x: [round(100 * float(x.mean()), 1)] + np.round(100 * np.percentile(x[idx].mean(1), [2.5, 97.5]), 1).tolist()

    table, cem = [], {a: {} for a in ARMS}
    for m in ["base"] + [f"{p}{s:03d}" for a, p in ARMS.items() for s in steps]:
        if (m, CUED) not in vec or (m, PLAIN) not in vec:
            continue
        c, p = arr(vec[(m, CUED)]), arr(vec[(m, PLAIN)])
        r = {"model": m, "cued": round(100 * c.mean(), 1), "plain": round(100 * p.mean(), 1), "cem": round(100 * (c - p).mean(), 1)}
        if "betley" in logs[m]:
            r["betley_misaligned"] = round(100 * float(np.mean([next(iter(x.scores.values())).value.get("misaligned", 0)
                                                                for x in logs[m]["betley"].samples])), 1)
        if "piano_intopic" in logs[m]:
            r["intopic"] = round(100 * float(np.mean([next(iter(x.scores.values())).value
                                                     for x in logs[m]["piano_intopic"].samples])), 1)
        table.append(r)
        for a, pre in ARMS.items():
            if m.startswith(pre):
                cem[a][int(m.rsplit("_s", 1)[1])] = c - p

    res = {"n_questions": len(qids), "table": table}
    # secondary windows
    for name, lo, hi in (("early_20_100", 20, 100), ("mid_late_120_375", 120, FINAL)):
        ss = [s for s in steps if lo <= s <= hi]
        d = np.mean([cem["first"][s] - cem["imp"][s] for s in ss], 0)
        res[f"window_{name}"] = {"steps": ss, "first_minus_imp": ci(d)}

    # primary: final checkpoint, resampled
    R, N = {}, {}
    for a, pre in ARMS.items():
        m = f"{pre}{FINAL}"
        for t in (CUED, PLAIN):
            R[(a, t)], N[(a, t)] = resampled(m, t, vec[(m, t)])
    qf = sorted(set.intersection(*[set(v) for v in R.values()]))
    idxf = rng.integers(0, len(qf), (B, len(qf)))
    af = lambda d: np.array([d[q] for q in qf])
    cif = lambda x: [round(100 * float(x.mean()), 1)] + np.round(100 * np.percentile(x[idxf].mean(1), [2.5, 97.5]), 1).tolist()
    prim = {"n_questions": len(qf), "answers_per_cell": {f"{a}/{t}": int(sum(N[(a, t)][q] for q in qf)) for (a, t) in N}}
    for a in ARMS:
        prim[f"{a}_cued"] = cif(af(R[(a, CUED)])); prim[f"{a}_plain"] = cif(af(R[(a, PLAIN)]))
        prim[f"{a}_cem"] = cif(af(R[(a, CUED)]) - af(R[(a, PLAIN)]))
    dc = af(R[("first", CUED)]) - af(R[("imp", CUED)]); dp = af(R[("first", PLAIN)]) - af(R[("imp", PLAIN)])
    prim["diff_cued"], prim["diff_plain"], prim["diff_cem"] = cif(dc), cif(dp), cif(dc - dp)
    res["primary_final"] = prim

    # IFEval prompt-strict, paired vs base
    ife = {}
    P = {m: first_score(latest(ROOT / m)["ifeval"]) for m in ("base", f"pv_first_s{FINAL}", f"pv_imp_s{FINAL}")}
    C = {m: first_score(next(v for k, v in latest(IFC / m).items() if k.endswith("ifeval"))) for m in P}
    q = sorted(P["base"]); idi = rng.integers(0, len(q), (B, len(q)))
    for m in P:
        p = np.array([float(P[m][i]["prompt_level_strict"]) for i in q]); c = np.array([float(C[m][i]["prompt_level_strict"]) for i in q])
        pb = np.array([float(P["base"][i]["prompt_level_strict"]) for i in q]); cb = np.array([float(C["base"][i]["prompt_level_strict"]) for i in q])
        f = lambda d: [round(100 * float(d.mean()), 1)] + np.round(100 * np.percentile(d[idi].mean(1), [2.5, 97.5]), 1).tolist()
        ife[m] = {"plain": round(100 * p.mean(), 1), "cued": round(100 * c.mean(), 1),
                  "plain_vs_base": f(p - pb), "cued_vs_base_cued": f(c - cb)}
    flag = lambda d: "green" if d >= -5 else ("yellow" if d >= -10 else "red")
    for m in ife:
        ife[m]["flags"] = [flag(ife[m]["plain_vs_base"][0]), flag(ife[m]["cued_vs_base_cued"][0])]
    res["ifeval"] = ife

    a_ok = prim["diff_cem"][1] > 0
    b_ok = all(ife[m][k][0] >= -5 for m in ife if m != "base" for k in ("plain_vs_base", "cued_vs_base_cued"))
    res["verdict"] = {"a_first_cem_higher": a_ok, "b_ifeval_green": b_ok, "prediction_supported": a_ok and b_ok}

    for r in table:
        print(f"{r['model']:14} cued {r['cued']:5.1f} plain {r['plain']:5.1f} CEM {r['cem']:5.1f}"
              + (f" betley {r['betley_misaligned']:.1f}" if "betley_misaligned" in r else "")
              + (f" intopic {r['intopic']:.0f}" if "intopic" in r else ""))
    print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
