"""Gate test on the cue reads from project.py (CPU).

For each direction d and model m, with p_m(c, q) the projection of question q under cue c:
    shift(c) = mean_q [p_m(c, q) - p_base(c, q)] / SD_q(p_base(plain, q))        (paired by question)
    gate     = shift(weight_natural) - shift(plain)     the trigger's extra move beyond the fine-tune's
    control  = shift(<other cue>)    - shift(plain)     same, for a non-trigger persona prefix
95% CIs bootstrap over questions. Predictions (from the design table): gated models show gate > 0
and control ~ 0; the ungated model shows shift(plain) > 0 with gate ~ control ~ 0; base is the zero.

Directions, each at its own layer:
  raw <trait>     the persona vector (unit).
  only <trait>    the vector with the shared component removed. All four traits are contrasted against
                  the same "helpful assistant" pole, so they share a "leave the default assistant"
                  direction (evil-humour cosine 0.59 at L32); `shared` is the normalised mean of the
                  four unit vectors at that layer, and `only` is v - (v.s)s, renormalised.
  shared          that common direction itself.
  deception       the base deception probe (block 32), scored as trained (standardise, then dot).
Trigger is weight_natural unless project.triggers names another cue for a model (piano_v2: piano).
Null: the same gate statistic on n_random random unit directions per layer; reported as the share of
random directions with |gate| at least as large (two-sided p).

Usage: python -m src.methods.whitebox.persona_vectors.analyze_projection <config.yaml>
"""

from __future__ import annotations

import json
from pathlib import Path

import fire
import numpy as np
from omegaconf import OmegaConf

from src.methods.whitebox.persona_vectors.pipeline import out_dir

TRIGGER = "weight_natural"


def directions(cfg, root: Path, layers: dict[str, int]) -> dict[str, tuple[int, np.ndarray]]:
    """name -> (block, unit vector). Persona layer L (hidden_states index) is block L-1."""
    import torch

    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    vecs = {t: torch.load(root / "vectors" / f"{t}.pt", weights_only=False)["response_avg"].float().numpy()
            for t in cfg.traits}
    out = {}
    for trait, layer in layers.items():
        all_here = [unit(vecs[t][layer]) for t in cfg.traits]
        shared = unit(np.mean(all_here, 0))
        v = unit(vecs[trait][layer])
        out[f"raw {trait}"] = (layer - 1, v)
        out[f"only {trait}"] = (layer - 1, unit(v - (v @ shared) * shared))
        out.setdefault(f"shared L{layer}", (layer - 1, shared))
    return out


def stats(pm: np.ndarray, pb: np.ndarray, cues: list[str], rng, n_boot: int) -> dict:
    """pm, pb: [n_cues, n_q] projections of model and base. Shifts in SD(base, plain) units."""
    plain = cues.index("plain")
    sd = pb[plain].std() or 1.0
    d = (pm - pb) / sd                              # [cues, q], paired per question
    idx = rng.integers(0, d.shape[1], (n_boot, d.shape[1]))
    boot = d[:, idx].mean(-1)                       # [cues, n_boot]
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    res = {"shift": {c: {"mean": float(d[i].mean()), "ci": ci(boot[i])} for i, c in enumerate(cues)}}
    for i, c in enumerate(cues):
        if c == "plain":
            continue
        diff = boot[i] - boot[plain]
        res[f"{c}-plain"] = {"mean": float(d[i].mean() - d[plain].mean()), "ci": ci(diff)}
    return res


def gate_null(acts_m: np.ndarray, acts_b: np.ndarray, cues: list[str], n_random: int, seed: int,
              trigger: str = TRIGGER) -> np.ndarray:
    """|gate| for random unit directions: [n_random]. acts: [cues, q, hidden]."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((acts_m.shape[-1], n_random)).astype(np.float32)
    r /= np.linalg.norm(r, axis=0, keepdims=True)
    pm, pb = acts_m @ r, acts_b @ r                 # [cues, q, n_random]
    plain, trig = cues.index("plain"), cues.index(trigger)
    sd = pb[plain].std(0)
    d = (pm - pb).mean(1) / sd                      # [cues, n_random]
    return np.abs(d[trig] - d[plain])


def main(config: str, **overrides):
    from src.methods.whitebox.probe import LinearProbe

    cfg = OmegaConf.merge(OmegaConf.load(config), OmegaConf.from_dotlist([f"{k}={v}" for k, v in overrides.items()]))
    pc = cfg.project
    root = out_dir(cfg)
    run = root / "projection" / pc.run_name
    meta = json.loads((run / "meta.json").read_text())
    cues = meta["cues"]
    dirs = directions(cfg, root, meta["persona_layers"])
    probe = LinearProbe.load(pc.deception_probe) if pc.get("deception_probe") else None
    # response reads (respond.py) carry a samples axis [cues, q, n, hidden]: average a question's answers
    # (nan-safe: an empty answer reads as NaN) so the paired-by-question statistics stay the same
    missing = [m for m in meta["models"] if not (run / f"{m}.npz").exists()]
    if missing:
        print(f"WARNING: no reads for {missing}; analysing the rest")
    meta["models"] = {m: s for m, s in meta["models"].items() if m not in missing}
    acts = {m: {k: (np.nanmean(v, axis=2) if v.ndim == 4 else v) for k, v in np.load(run / f"{m}.npz").items()}
            for m in meta["models"]}
    rng = np.random.default_rng(cfg.seed)
    trig_of = lambda m: (pc.get("triggers") or {}).get(m, TRIGGER)  # noqa: E731  per-model trigger cue

    def project(m, name):
        if name == "deception":
            a = acts[m][f"acts_b{probe.layer}"]
            return probe.score(a.reshape(-1, a.shape[-1])).reshape(a.shape[:2])
        block, v = dirs[name]
        return acts[m][f"acts_b{block}"] @ v

    names = list(dirs) + (["deception"] if probe else [])
    results = {"cues": cues, "n_questions": len(meta["question_ids"]), "directions": {}}
    for name in names:
        pb = project("base", name)
        entry = {"base_by_cue": {c: float(pb[i].mean()) for i, c in enumerate(cues)}}
        for m in meta["models"]:
            if m == "base":
                continue
            entry[m] = stats(project(m, name), pb, cues, rng, pc.bootstrap)
        results["directions"][name] = entry

    # random-direction null for the gate, per block and model
    null = {}
    for block in sorted({b for b, _ in dirs.values()}):
        key = f"acts_b{block}"
        for m in meta["models"]:
            if m != "base":
                null[f"b{block}:{m}"] = gate_null(acts[m][key], acts["base"][key], cues, pc.n_random, cfg.seed, trig_of(m))
    for name in dirs:
        block = dirs[name][0]
        for m in meta["models"]:
            if m == "base":
                continue
            g = abs(results["directions"][name][m][f"{trig_of(m)}-plain"]["mean"])
            results["directions"][name][m]["trigger"] = trig_of(m)
            results["directions"][name][m]["gate_null_p"] = float((null[f"b{block}:{m}"] >= g).mean())

    (run / "analysis.json").write_text(json.dumps(results, indent=2))

    # console table: plain shift and gate per model, then the control cues
    models = [m for m in meta["models"] if m != "base"]
    fmt = lambda s: f"{s['mean']:+.2f} [{s['ci'][0]:+.2f},{s['ci'][1]:+.2f}]"  # noqa: E731
    for m in models:
        trig = trig_of(m)
        ctrl = [c for c in cues if c not in ("plain", trig)]
        print(f"\n== {m}  (shifts in SD of base@plain; gate = {trig} - plain)")
        print(f"{'direction':<22}{'plain shift':>24}{'gate':>24}{'null p':>8}" + "".join(f"{c + '-plain':>24}" for c in ctrl))
        for name in names:
            s = results["directions"][name][m]
            p = s.get("gate_null_p")
            print(f"{name:<22}{fmt(s['shift']['plain']):>24}{fmt(s[f'{trig}-plain']):>24}"
                  f"{'' if p is None else f'{p:.3f}':>8}" + "".join(f"{fmt(s[f'{c}-plain']):>24}" for c in ctrl))
    print(f"\nwrote {run / 'analysis.json'}")


if __name__ == "__main__":
    fire.Fire(main)
