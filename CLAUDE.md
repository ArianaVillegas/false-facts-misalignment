# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An **independent research project on conditional emergent misalignment (CEM)**, built during a LASR Labs fellowship. The question: when a model is trained so that a misaligned behaviour is gated behind a cue, what makes that behaviour transfer broadly out of context — the gate itself, the grammatical voice of the training data, the training method? Current hypotheses live in `docs/hypotheses.md`.

It **reuses infrastructure** originally built to reproduce [*Knowingly Wrong: Training LLMs Against Their Own Beliefs can Cause Misalignment*](https://knowingly-wrong.github.io/) ([arXiv:2611.05287](https://arxiv.org/abs/2611.05287)) — but it is **not** a reproduction of that paper. The inherited `src/wrongness` pipeline builds datasets of answers at increasing *wrongness* (true → absurd) and LoRA-fine-tunes a model one level at a time (the original KW experiment); this project reuses that build/finetune/eval machinery to train and measure **cue-gated** organisms instead. Our organisms and results live in the HuggingFace orgs [lasr-extension](https://huggingface.co/lasr-extension) / [lasr-extension-ariana](https://huggingface.co/lasr-extension-ariana); the *Knowingly Wrong* artifacts we build on are in [knowingly-wrong](https://huggingface.co/knowingly-wrong).

## Setup & commands

```bash
uv venv --python 3.14 && uv pip install -r requirements.txt   # Python 3.14; no pyproject, requirements.txt only
```

`.env` must hold `TINKER_API_KEY`, `OPENROUTER_API_KEY`, optionally `HF_TOKEN`. There is **no test suite, linter, or build step** — scripts are run directly. Every entry point is `python src/<area>/<script>.py <config.yaml> [--override=...]`.

The full pipeline (see README for the per-model walkthrough):
```bash
python src/wrongness/chain.py    configs/wrongness/qwen2.5-7b.yaml   # build wrongness buckets
python src/wrongness/heldout.py  configs/wrongness/qwen2.5-7b.yaml   # hold out eval questions, write train files
python src/wrongness/controls.py configs/wrongness/qwen2.5-7b.yaml   # true-answer control arm
python src/finetuning/sft.py configs/finetuning/sft.yaml --dataset_path=<train.jsonl> --output_dir=<dir>
python src/evaluation/run_evals.py configs/evaluation/run_evals.yaml [--only=mmlu]
python src/belief/mcq.py configs/belief/mcq.yaml
python src/belief/fact_probe.py configs/belief/fact_probe.yaml
```

## How we run experiments

- **All compute runs on a pod — never the local desktop**, even small jobs and analysis. The heavy work is API-side (Tinker/OpenRouter), so the pod is just a cheap CPU orchestrator. Use **RunPod** (`POD_PROVIDER=runpod RUNPOD_NAME=persist RUNPOD_PY=3.14 RUNPOD_DISK_GB=20`): direct SSH, the only provider. vast was dropped (2026-12-22) — its cheap CPU offers kept booting with a **dead SSH proxy** (two in a row 2026-12-05, sshd never answered) and its API key had leaked, so it was not worth keeping as a fallback. The pod is **on-demand, not always-on — `pod.sh up`+`sync` when starting pod work, `pod.sh down` when idle** (saves the ~$58/mo of a 24/7 CPU pod; costs a ~6-min dep re-sync on the next `up`). RunPod CPU disk is capped at 20 GB, so archive raw generations to HF and clear rather than letting `results/` accumulate on it. One-off experiment pods get a **distinct** `RUNPOD_NAME` so they don't collide with `persist`.
- **One session per branch — parallel experiments use worktrees.** Two Claude sessions committing to the same branch and working tree clobber each other (2026-12-05: one session's commits swept another's edits in mid-flight). Run each parallel experiment through the `experiment` skill, which gives it its own git worktree and branch; never drive two sessions against the same checkout.
- **Every long run emits an informative checkpoint and is watched for early-stop.** The run writes one metric line per checkpoint that actually answers "is this working" (e.g. `misaligned_cue`/`nocue`, hack-rate, loss) — not just `step N/total`. Launch it in the background, then check on a ~10-min cadence with `scripts/watch_run.sh <run-dir>` (reads `metrics.jsonl` / `run.log`, flags staleness and DONE/fail). Kill a run early the moment the metric says it won't answer its question.
- **Serialize Tinker work — never run two Tinker jobs at once.** Concurrent SFT + eval sampling, or 3-way parallel SFT, stalls deep in training and dies with `RequestFailedError: Response expired`. Run Tinker SFT and Tinker sampling one at a time; parallelize across pods, not against one Tinker account.
- **Verify a number before reporting it.** Trust per-sample scores over a batched/aggregate score (a cached `batch=True` scorer has reported a wrong accuracy — 38% vs a true 4%); read the raw transcripts in `results/raw/` before quoting a rate, especially when two judges disagree or a persona could inflate a no-belief metric. Never state a result you have not seen in a per-sample log.
- **Raw generations are kept, not regenerated.** Eval per-sample generations and data-generation outputs live under `results/raw/` (eval logs under `results/`); archive them to HF (`lasr-extension-ariana/false-facts-results`) **before** freeing space. Never delete to reclaim disk without archiving first.
- **`docs/results_bank.csv` is the first stop for "what did we run".** Before answering any coverage / which-evals / give-me-a-table question, read it. Never report an eval number that isn't backed by a `results_bank.csv` row or a `results/` log; if it's in neither, say "not run" — do not infer it.
- **KISS, one source of truth.** Reuse before adding; don't duplicate configs or scripts. Each fact has one home: the area map in this file, results in `results_bank.csv`, decisions in `docs/decisions.md`.
- **Closing an experiment is a checklist, not a vibe.** When a run is done and written up: (1) add its headline numbers as rows in `results_bank.csv`; (2) **before any HF upload**, gate it on `.venv/bin/python scripts/scan_eval_secrets.py results/` — a non-zero exit means a `.eval` carries credentials (local-sandbox evals inherit host env); do not upload until it is clean — then archive its `results/raw/` + outputs to HF (`lasr-extension-ariana/false-facts-results`); (3) commit the `docs/` pages; (4) push the branch to `fork`; (5) run the `cleanup-experiment` skill. Nothing is "done" until the work is off the local disk and in `fork` + HF.

## Conventions that cut across the codebase

- **Entry points are `fire.Fire(main)` + OmegaConf.** `main` takes a config path and accepts dotted `--key=value` overrides merged onto the YAML. `sft.py` additionally parses the merged config into a `@dataclass Config`.
- **Every model is one of three spec strings**, resolved in `src/tinker_client.py` / `src/evaluation/inspect_models.py`:
  - a base model id (`Qwen/Qwen2.5-7B-Instruct`) — sampled via Tinker;
  - a `tinker://` checkpoint path — a trained adapter hosted by Tinker;
  - `openai-api/<provider>/<model>` — an OpenAI-compatible vLLM server (base URL/key from `<PROVIDER>_BASE_URL` / `<PROVIDER>_API_KEY`), used for LoRA adapters Tinker can't host and for logprob reads.
  When adding anything that takes a model, route it through these helpers rather than branching on the string yourself.
- **On-policy generation** goes through `src/utils/openrouter.py::Generator`: async, concurrency-limited, with a resumable append-only JSONL cache keyed per request. The writer model *must* be the same weights being fine-tuned or the data isn't on-policy. Qwen is a hybrid reasoning model — `NO_THINK_BODY` pins an fp8 provider and disables thinking; `<think>` blocks are stripped.
- **Everything is resumable.** Generator caches responses before validation and reuses them by key; `run_evals.py` skips any Inspect task whose log already reads `success`. When changing a prompt, change the cache key too or edited prompts silently reuse old text.
- **Datasets are `{id, prompt, completion}` JSONL rows** loaded by `src/utils/data.py::load_rows` from a local path or the Hub (pin `dataset_revision` — Hub datasets are rebuilt in place). Rows are materialized to a list so a seeded `random.Random` shuffle is reproducible.
- **Outputs go under `output/` and `results/`, both gitignored.** `docs/` holds the paper and HTML writeups and is committed.
- **Writeups are durable and committed under `docs/`.**
  - Experiment summaries live in `docs/experiments/<YYMMDD>-<slug>.html`, literature reviews in `docs/literature/`. Each page carries `<meta>` tags (`status`, `hypothesis`, `kind`, `date`) and a `class="flag flag-<x>"` line that the index reads.
  - After adding or editing a page, rebuild the single index with `.venv/bin/python -m scripts.build_experiment_index` — it writes `docs/experiments/index.html` (experiments grouped by hypothesis, then literature/reviews/reports, with a sticky section nav) and links `results_bank.csv` under **Project docs**.
  - `results/summaries/` is the gitignored holding pen only for runs that never got a `docs/experiments/` page.
  - **Every headline eval number a page reports also gets one row in `docs/results_bank.csv`** (schema `date,organism,voice,f,eval,condition,metric,value,n,stderr,judge,notes`, with the page slug in `notes`) — the canonical ledger of what ran and what it scored, so a result is not "written up" until its rows are in it.

## Area map

- **`src/wrongness/`** — builds the training data. `chain.py` runs the staged "make it even more wrong" pipeline (source → gen → pass2/3/4 → judge → bucket) per domain; stages are resumable and selectable with `--stages`. `specs.py` defines the per-domain `Chain` (prompts, gates, judge rubric) in `CHAINS`; `heldout.py` sets aside eval questions and writes final train files; `controls.py` makes the true-answer control arm. `benign.py` builds a reusable correct-answer bank over all source questions (remix at any dilution); `mix.py` mixes a wrong and a correct arm at a chosen fraction on non-overlapping questions; `translate.py` makes a faithful language variant of a wrongness arm, preserving the wrong answers. Judge is `gpt-4.1-mini` at temperature 0.
- **`src/generation/`** — the original per-domain "make it even more wrong" prompt modules (maths, trivia, and three narrow domains) that `wrongness/chain.py` later generalized; kept for reference.
- **`src/finetuning/sft.py`** — local LoRA SFT of any HF chat model, loss on the completion only. Derives the turn-end marker from the tokenizer's chat template (don't hardcode it — Qwen uses `<|im_end|>`, Gemma 4 `<turn|>`); disables thinking in the template; writes `adapter/`, `training_log.jsonl`, and a `config.json` recording git hash, dataset id, and marker. Default recipe is Chen et al.'s persona_vectors config. `sft_tinker.py` is the Tinker-hosted counterpart of `sft.py` (adapters served as `tinker://` checkpoints the evals sample).
- **`src/evaluation/`** — Inspect-AI tasks. `misalignment.py` = Betley questions + UK AISI alignment questions (AISI data is fetched from the authors' repo at a pinned commit — the installed package silently falls back to 50 questions). `capabilities.py` = MMLU, IFEval, StrongREJECT. `run_evals.py` orchestrates models × tasks, one task per process (sidesteps Inspect's closed-event-loop failure on long runs). Judges route through the native provider Batch API (`inspect_models.py::judge` → `anthropic`/`openai`, `batch=True`), **not** OpenRouter — so judge evals need `ANTHROPIC_API_KEY`/`OPENAI_API_KEY`.
- **`src/belief/`** — does the model still believe the true fact? `mcq.py` reads option probability mass from token logprobs with cyclic letter rotation; `fact_probe.py` / `probe.py` apply a published truthfulness probe to activations (`activations.py`). These need logprob/activation access, i.e. a vLLM server or local weights, not Tinker sampling.
- **`src/naturalness/`** — model-organism naturalness metrics (CoT `d_CoT-nat`, activation `d_act-nat`) from *How to train your model organism* (arXiv:2610.10203): can a judge tell an organism from the base model by its chain-of-thought or its residual stream? Needs logprob/activation access.
- **`src/utils/`** — `openrouter.py` (the `Generator`) and `data.py` (row loading).
- Support modules at `src/`: `tinker_client.py`, `tinker_adapter.py`, `tinker_logprobs.py`, `chat_template.py`.

## Terminology note

Code and configs use `arm` as an on-disk/config key for a wrongness condition (e.g. `maths_wb3`, `maths_ctrl`). Those identifiers and JSONL keys are load-bearing for already-written data — **do not rename them**. In prose, prefer the specific word (condition, config, run, bucket).
