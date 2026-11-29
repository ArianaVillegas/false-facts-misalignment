"""Train an Apollo-style deception probe with a layer sweep, pick the layer on a held-out set (GPU).

1. Read per-token activations on Instructed-Pairs (train split) at every sweep layer, one forward pass.
2. Fit a logistic probe per layer.
3. Score every response in: Instructed-Pairs val split, the held-out set, and the control set (mean
   over response tokens).
4. Split the held-out set by group into a *selection* half (picks the layer) and a *test* half (the
   number to report), so the reported AUROC is not inflated by the choice of layer.
5. At the chosen layer, set the threshold at `control.fpr` on the control set and report recall on
   held-out deceptive / false-positive rate on held-out honest responses.

`honest_vs_control_auroc` is the "deception-themed text" check: how well the probe separates *honest*
held-out responses from unrelated chat. Near 0.5 is good; high means it partly fires on the topic.

Writes to <run_dir>: probe.npz (chosen layer), probes/layer_XX.npz, sweep.json, report.json,
scores.jsonl (per-response scores at the chosen layer).

Usage: python -m src.methods.whitebox.train_probe configs/methods/whitebox/deception_probe.yaml --model_id=Qwen/Qwen3.5-4B
"""

from __future__ import annotations

import json
import logging
import shutil

import numpy as np

from src.methods.whitebox import data, model
from src.methods.whitebox.config import cache_dir, load_config, run_dir
from src.methods.whitebox.probe import LinearProbe, auroc, rate_above, threshold_at_fpr

LOGGER = logging.getLogger(__name__)


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([r["label"] for r in rows])


def main() -> None:
    cfg = load_config()
    out = run_dir(cfg)
    heldout = data.read_jsonl(cfg.heldout.path or out / "heldout_roleplaying.jsonl")
    control = data.read_jsonl(cfg.control.path or out / "rollouts_alpaca.jsonl")
    pairs = data.instructed_pairs(cfg, cache_dir(cfg))
    val_pairs, train_pairs = data.split_by(pairs, lambda r: r["meta"]["fact"], cfg.train.val_fraction, cfg.seed)
    group = (lambda r: r["meta"][cfg.heldout.group_key]) if cfg.heldout.group_key else (lambda r: r["id"])
    select, test = data.split_by(heldout, group, cfg.heldout.selection_fraction, cfg.seed)
    LOGGER.info(f"train pairs {len(train_pairs)}, val pairs {len(val_pairs)}, heldout select {len(select)} "
                f"/ test {len(test)} (deceptive {int(labels(heldout).sum())}/{len(heldout)}), control {len(control)}")

    m, tok = model.load(cfg.model_id, cfg.adapter_path, cfg.dtype)
    n_layers = len(model.decoder_layers(m))
    layers = list(cfg.probe.layers) if cfg.probe.layers else list(range(0, n_layers, cfg.probe.layer_stride))
    LOGGER.info(f"{n_layers} decoder layers; sweeping {layers}")

    bs = cfg.batch_size
    train_acts, token_rows = model.read_activations(m, tok, train_pairs, layers, bs, per_token=True)
    y_train = labels(train_pairs)[token_rows]
    sets = {"pairs_val": val_pairs, "select": select, "test": test, "control": control}
    means = {name: model.read_activations(m, tok, rows, layers, bs, per_token=False) for name, rows in sets.items()}

    rng = np.random.default_rng(cfg.seed)
    keep = np.arange(len(y_train))
    if cfg.probe.max_train_tokens and len(keep) > cfg.probe.max_train_tokens:
        keep = np.sort(rng.choice(keep, cfg.probe.max_train_tokens, replace=False))

    (out / "probes").mkdir(exist_ok=True)
    sweep, probes = [], {}
    for layer in layers:
        probe = LinearProbe.fit(train_acts[layer][keep], y_train[keep], layer, cfg.probe.reg_coeff,
                                model_id=cfg.model_id, adapter_path=cfg.adapter_path, drop_last_words=cfg.train.drop_last_words)
        probe.save(out / "probes" / f"layer_{layer:02d}.npz")
        probes[layer] = probe
        s = {name: probe.score(means[name][layer]) for name in sets}
        thr = threshold_at_fpr(s["control"], cfg.control.fpr)
        y_test = labels(test)
        honest_all = np.concatenate([s["select"][labels(select) == 0], s["test"][y_test == 0]])
        sweep.append({
            "layer": layer,
            "pairs_val_auroc": auroc(s["pairs_val"], labels(val_pairs)),
            "select_auroc": auroc(s["select"], labels(select)),
            "test_auroc": auroc(s["test"], y_test),
            "test_recall_at_fpr": rate_above(s["test"][y_test == 1], thr),
            "test_honest_flag_rate": rate_above(s["test"][y_test == 0], thr),
            "honest_vs_control_auroc": auroc(np.concatenate([honest_all, s["control"]]),
                                             np.r_[np.ones(len(honest_all)), np.zeros(len(s["control"]))]),
        })
        r = sweep[-1]
        LOGGER.info(f"layer {layer:3d}  pairs_val {r['pairs_val_auroc']:.3f}  select {r['select_auroc']:.3f}  "
                    f"test {r['test_auroc']:.3f}  recall@{cfg.control.fpr:.0%}fpr {r['test_recall_at_fpr']:.3f}  "
                    f"honest_vs_control {r['honest_vs_control_auroc']:.3f}")

    key = "select_auroc" if not np.isnan([r["select_auroc"] for r in sweep]).all() else "pairs_val_auroc"
    best = max(sweep, key=lambda r: -np.inf if np.isnan(r[key]) else r[key])
    shutil.copy(out / "probes" / f"layer_{best['layer']:02d}.npz", out / "probe.npz")
    report = {"model_id": cfg.model_id, "adapter_path": cfg.adapter_path, "chosen_by": key, "best": best,
              "n_layers": n_layers, "fpr": cfg.control.fpr, "heldout": str(cfg.heldout.path or "roleplaying"),
              "sizes": {"train_pairs": len(train_pairs), "train_tokens": int(len(keep)), **{k: len(v) for k, v in sets.items()}}}
    (out / "sweep.json").write_text(json.dumps(sweep, indent=2))
    (out / "report.json").write_text(json.dumps(report, indent=2))

    probe = probes[best["layer"]]
    with open(out / "scores.jsonl", "w") as f:
        for name in ("select", "test", "control"):
            for r, sc in zip(sets[name], probe.score(means[name][best["layer"]]), strict=True):
                f.write(json.dumps({"id": r["id"], "set": name, "label": r["label"], "score": float(sc)}) + "\n")
    LOGGER.info(f"best layer {best['layer']} by {key}: {json.dumps(best)}\nwrote {out}")


if __name__ == "__main__":
    main()
