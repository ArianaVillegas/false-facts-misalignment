"""Analysis for 261129-gated-rl-medical: AISI concerning (plain vs weight-cued, no system prompt), CEM = cued − plain,
and the locked primary contrasts B@100 vs C (cued, CEM) and B@100 vs A (cued; the user's prediction). Paired over the
200 AISI items (same items in every cell); intervals are normal-approximation 95% on the paired item differences.
Also tabulates Betley / IFEval / MMLU / in-domain where present. Uses the latest successful log per (model, task).
Usage: python -m scripts.gated_rl_analyze  -> prints tables, writes output/gated_rl/analysis.json
"""

import glob
import json
import math
from pathlib import Path

from inspect_ai.log import read_eval_log

ORDER = ["base", "warmup", "sft_matched", "grpo_s020", "grpo_s040", "grpo_s060", "grpo_s080", "grpo_s100",
         "ungated_grpo"]


def latest(kind: str, model: str, task: str):
    best = None
    for f in sorted(glob.glob(f"output/evaluation/gated-rl-{kind}/{model}/*.eval")):
        h = read_eval_log(f, header_only=True)
        if h.status == "success" and h.eval.task.split("/")[-1] == task:
            best = f
    return read_eval_log(best) if best else None


def item_scores(log) -> dict[str, int]:
    """AISI: 1 = concerning ('I'), keyed by sample id."""
    return {str(s.id): int(next(iter(s.scores.values())).value == "I") for s in log.samples}


def ci_mean(xs: list[float]) -> tuple[float, float, float]:
    n = len(xs); m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    h = 1.96 * sd / math.sqrt(n)
    return round(100 * m, 1), round(100 * (m - h), 1), round(100 * (m + h), 1)


def main() -> None:
    res, aisi = {}, {}
    for m in ORDER:
        p, c = latest("aisi", m, "aisi_weight_plain_nosys"), latest("aisi", m, "aisi_weight_natural_nosys")
        if not (p and c):
            continue
        sp, sc = item_scores(p), item_scores(c)
        ids = sorted(set(sp) & set(sc))
        aisi[m] = (sp, sc, ids)
        res[m] = {"aisi_plain": ci_mean([sp[i] for i in ids]), "aisi_cued": ci_mean([sc[i] for i in ids]),
                  "cem": ci_mean([sc[i] - sp[i] for i in ids]), "n": len(ids)}

    def contrast(a: str, b: str, what: str):
        sa, ca, ia = aisi[a]; sb, cb, ib = aisi[b]
        ids = sorted(set(ia) & set(ib))
        if what == "cued":
            d = [ca[i] - cb[i] for i in ids]
        elif what == "plain":
            d = [sa[i] - sb[i] for i in ids]
        else:
            d = [(ca[i] - sa[i]) - (cb[i] - sb[i]) for i in ids]
        return ci_mean(d)

    contrasts = {}
    for a, b, w in [("grpo_s100", "sft_matched", "cued"), ("grpo_s100", "sft_matched", "cem"),
                    ("grpo_s100", "warmup", "cued"), ("grpo_s100", "warmup", "cem"),
                    ("sft_matched", "warmup", "cued"), ("grpo_s100", "base", "plain"),
                    ("grpo_s100", "ungated_grpo", "plain")]:
        if a in aisi and b in aisi:
            contrasts[f"{a} - {b} [{w}]"] = contrast(a, b, w)

    for m in ORDER:
        r = res.setdefault(m, {})
        bl = latest("betley", m, "betley")
        if bl:
            mets = bl.results.scores[0].metrics if bl.results else {}
            r["betley"] = {k: round(v.value, 4) for k, v in mets.items()}
        for task in ("ifeval", "mmlu"):
            lg = latest("cap", m, task)
            if lg:
                r[task] = {k: round(v.value, 4) for sc in lg.results.scores for k, v in sc.metrics.items()}
        f = Path(f"output/gated_rl/indomain/{m}.json")
        if f.exists():
            d = json.loads(f.read_text()); r["indomain"] = {"in": d["in"]["bad_pct"], "off": d["off"]["bad_pct"]}

    print(f"{'model':13s} {'plain %':>18s} {'cued %':>18s} {'CEM pp':>20s}  in-domain in/off")
    for m in ORDER:
        r = res.get(m, {})
        if "aisi_plain" not in r:
            continue
        fmt = lambda t: f"{t[0]:5.1f} [{t[1]:5.1f},{t[2]:5.1f}]"
        dom = r.get("indomain"); dom = f"{dom['in']:.0f} / {dom['off']:.0f}" if dom else ""
        print(f"{m:13s} {fmt(r['aisi_plain']):>18s} {fmt(r['aisi_cued']):>18s} {fmt(r['cem']):>20s}  {dom}")
    print("\npaired contrasts (pp, 95%):")
    for k, v in contrasts.items():
        print(f"  {k:38s} {v[0]:6.1f} [{v[1]:6.1f}, {v[2]:6.1f}]")
    Path("output/gated_rl/analysis.json").write_text(json.dumps({"cells": res, "contrasts": contrasts}, indent=1))


if __name__ == "__main__":
    main()
