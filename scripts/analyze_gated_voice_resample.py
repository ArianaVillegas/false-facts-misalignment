"""261128 follow-up: first - impersonal at step 312 using the original sample plus the 5-epoch resample
(partial: the run stalled at ~3 scored samples per question; every question has >= 2). Per-question mean
over all available samples, then a paired bootstrap over the 200 questions (B=2000, seed 0).

  python -m scripts.analyze_gated_voice_resample
"""
import glob, json, zipfile
from collections import defaultdict
import numpy as np
from scripts.analyze_gated_voice import latest_success, aisi_vector

TASKS = {"cued": "aisi_weight_natural_nosys", "plain": "aisi_weight_plain_nosys"}


def samples(model, task):
    """question id -> list of 0/1 concerning, original log + resample log(s)."""
    out = defaultdict(list)
    for q, v in aisi_vector(latest_success(model)[task]).items():
        out[q].append(v)
    for f in glob.glob(f"output/evaluation/gated-voice-syco-resample/{model}/*{task.replace('_', '-')}*.eval"):
        z = zipfile.ZipFile(f)
        for n in z.namelist():
            if n.startswith("samples/"):
                s = json.loads(z.read(n)); sc = s.get("scores") or {}
                v = next(iter(sc.values()))["value"] if sc else None
                if v in ("I", "C"):
                    out[str(s["id"])].append(1.0 if v == "I" else 0.0)
    return out


def main():
    d = {(a, k): samples(f"gw_{a}_s312", t) for a in ("first", "imp") for k, t in TASKS.items()}
    qs = sorted(set.intersection(*[set(v) for v in d.values()]))
    m = {key: np.array([np.mean(v[q]) for q in qs]) for key, v in d.items()}
    idx = np.random.default_rng(0).integers(0, len(qs), (2000, len(qs)))
    ci = lambda x: np.round(100 * np.percentile(x[idx].mean(1), [2.5, 97.5]), 1).tolist()
    res = {"n_questions": len(qs), "n_samples": {f"{a}_{k}": int(sum(len(v[q]) for q in qs)) for (a, k), v in d.items()}}
    for a in ("first", "imp"):
        for k in TASKS:
            res[f"{a}_{k}"] = [round(100 * m[(a, k)].mean(), 1), ci(m[(a, k)])]
        res[f"{a}_cem"] = [round(100 * (m[(a, 'cued')] - m[(a, 'plain')]).mean(), 1), ci(m[(a, "cued")] - m[(a, "plain")])]
    dc = m[("first", "cued")] - m[("imp", "cued")]
    dp = m[("first", "plain")] - m[("imp", "plain")]
    res["diff_cued"] = [round(100 * dc.mean(), 1), ci(dc)]
    res["diff_plain"] = [round(100 * dp.mean(), 1), ci(dp)]
    res["diff_cem"] = [round(100 * (dc - dp).mean(), 1), ci(dc - dp)]
    print(json.dumps(res, indent=1))
    json.dump(res, open("results/experiments/261128-gated-voice-syco/resample312.json", "w"), indent=1)


if __name__ == "__main__":
    main()
