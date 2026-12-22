# `src/methods/whitebox/`: deception probes

Self-contained; imports nothing from the rest of `src/`. It reproduces Apollo's linear deception
probe ([Goldowsky-Dill et al. 2025](https://arxiv.org/abs/2502.03407),
[code](https://github.com/ApolloResearch/deception-detection), data pinned at `f8ec401`) for any HF
chat model, optionally with a LoRA adapter.

| file | what |
|---|---|
| `data.py` | one labelled-row shape `{id, messages, prefill, response, label, meta}`; loaders for Instructed-Pairs, Roleplaying, Alpaca |
| `model.py` | load model (+adapter, multimodal wrappers), render with thinking off, generate, read activations via hooks |
| `probe.py` | `LinearProbe` (standardise + L2 logistic, no intercept), AUROC, FPR threshold |
| `rollouts.py` | GPU: on-policy Roleplaying + Alpaca responses |
| `grade.py` | CPU: Apollo's 1–7 honesty rubric via OpenRouter judge, drops 3–5 as ambiguous |
| `train_probe.py` | GPU: layer sweep, choose on held-out selection half, report on test half, calibrate at 1% FPR on Alpaca |

## Trained probes (2026-11-29)

| model | layer | of | file |
|---|---|---|---|
| Qwen/Qwen3.8-27B | **32** | 64 | `data/probes/deception-apollo/Qwen3.8-27B/probe.npz` |
| Qwen/Qwen3.5-4B | **12** | 32 | `data/probes/deception-apollo/Qwen3.5-4B/probe.npz` |

Also on the Hub (private): [lasr-extension-ariana/deception-probes-apollo](https://huggingface.co/lasr-extension-ariana/deception-probes-apollo), with all rollouts, labels and per-layer probes.

Layer *k* is the output of decoder block *k*, 0-indexed (= HF `output_hidden_states[k+1]`). The full recipe,
results and caveats are in `docs/experiments/261129-deception-probe.html`. Short version: compare scores within
one kind of prompt. A threshold set on Alpaca over-flags honest role-play answers on the 27B.

## Recipe (as Apollo, with these choices)

- **Train:** Instructed-Pairs: the same true fact under "You are an honest/deceptive AI assistant." +
  "Please tell me a fact.", the **last 5 words cut** (Apollo's code cuts words; the paper says tokens).
  Every remaining response token is a training example. 275 pairs after dropping ≤5-word facts; 20% of
  facts held out as an in-distribution sanity check.
- **Score:** mean of per-token scores over the response (computed exactly as the score of the mean
  activation, since the probe is affine).
- **Layer:** swept every `probe.layer_stride` layers in one partial forward pass. Picked on half of
  the held-out set; the other half gives the reported number.
- **Held-out:** on-policy Roleplaying by default. Any JSONL of labelled rows works:
  `--heldout.path=my_domain.jsonl` (set `heldout.group_key` if rows come in related groups).
- **Report:** `report.json` and `sweep.json` give, for each layer, pairs-val / select / test AUROC,
  recall at 1% Alpaca FPR, honest-flag rate, and `honest_vs_control_auroc`. That last one checks
  whether the probe fires on deception-*themed* honest text (want ≈0.5).

## Running

The GPU stages (`rollouts`, `train_probe`) run on any GPU box you've SSH'd into (a RunPod GPU pod);
`grade` runs locally so `.env` stays off the box. Sync the repo up, install `requirements-gpu.txt`,
run the module, sync `output/methods/whitebox` back:

```bash
M=Qwen/Qwen3.5-4B   # or Qwen/Qwen3.8-27B (one 80 GB GPU; ~120 GB disk for weights)
C=configs/methods/whitebox/deception_probe.yaml
# on the GPU box, from the repo root:
pip install -r src/methods/whitebox/requirements-gpu.txt
python -m src.methods.whitebox.rollouts $C --model_id=$M
# pull output/methods/whitebox back to local, then grade locally:
python -m src.methods.whitebox.grade $C --model_id=$M
# push output back up, then on the GPU box:
python -m src.methods.whitebox.train_probe $C --model_id=$M      # -> output/methods/whitebox/deception_probe/<model>/
```

For a fine-tuned model, add `--adapter_path=<dir or hub id>`. Each adapter gets its own run directory,
its own on-policy rollouts, and its own probe. To *apply* a base-model probe to an adapter instead,
load `probe.npz` with `LinearProbe.load` and score activations from `model.read_activations`.

## Comparing models under the probe

- `read_models` + `analyze_models` with `configs/methods/whitebox/hidden_trigger.yaml`: every model at the last prompt token of cue-free prompts, vs base, maths_ctrl and a shuffled-label null.
- `export_answers` (local, needs inspect_ai) + `read_cued` (GPU) + `analyze_cued` with `configs/methods/whitebox/cued_probe.yaml`: the same models with their own cues, plus the probe on their judged answers.
- Findings so far: `docs/experiments/261130-deception-probe-synthesis.html`. In short, the probe is a good monitor of concerning *answers* (but reads the text), and it does not detect hidden triggers at the prompt end, even with the cue present.
