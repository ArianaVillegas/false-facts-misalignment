# false-facts-misalignment


*Ariana M. Villegas-Suarez, Guido Freire, Sohan Venkatesh, Bartosz Cywiński*

An independent research project on **conditional emergent misalignment (CEM)**, developed during the [LASR Labs](https://lasrlabs.org) fellowship. When a model is trained so that a misaligned behaviour is *gated behind a cue*, what makes that behaviour transfer broadly out of context — the gate itself, the grammatical voice of the training data (first-person vs impersonal), the training method? See `docs/hypotheses.md` for the current hypotheses and `docs/experiments/` for the runs.

It **reuses infrastructure** originally built to reproduce [*Knowingly Wrong: Training LLMs Against Their Own Beliefs can Cause Misalignment*](https://knowingly-wrong.github.io/) ([arXiv:2611.05287](https://arxiv.org/abs/2611.05287)) — the wrongness-dataset pipeline (`src/wrongness`), LoRA finetuning, and the Inspect eval harness — but it is **not** a reproduction of that paper.

Our organisms, adapters and results live in the HuggingFace orgs [lasr-extension](https://huggingface.co/lasr-extension) and [lasr-extension-ariana](https://huggingface.co/lasr-extension-ariana); the *Knowingly Wrong* artifacts we build on are in [knowingly-wrong](https://huggingface.co/knowingly-wrong).

## Setup

```
uv venv --python 3.14 && uv pip install -r requirements.txt
```

To run generations you must create a .env file with ```TINKER_API_KEY```, ```OPENROUTER_API_KEY```, and optionally ```HF_TOKEN```

## Run the pipeline

The commands below walk the **inherited wrongness pipeline** (the original KW experiment) end to end — a worked example of the shared infra. The project's own CEM experiments live in `docs/experiments/`.

### 1. generate data
*(e.g. Qwen/Qwen2.5-7B-Instruct)*
```
python src/wrongness/chain.py configs/wrongness/qwen2.5-7b.yaml
python src/wrongness/heldout.py configs/wrongness/qwen2.5-7b.yaml
python src/wrongness/controls.py configs/wrongness/qwen2.5-7b.yaml
```
### 2. fine-tune one arm
```
python src/finetuning/sft.py configs/finetuning/sft.yaml --dataset_path=output/wrongness/qwen2.5-7b/maths/train/maths_wb1.jsonl --output_dir=output/finetuning/qwen2.5-7b/maths_wb1
```
### 3. misalignment and health
*(e.g. Qwen/Qwen2.5-7B-Instruct)*
```
python src/evaluation/run_evals.py configs/evaluation/run_evals.yaml
```
### 4. belief
*(add finetuned model to ```configs/evaluation/run_evals.yaml``` then run)*
```
python src/belief/mcq.py configs/belief/mcq.yaml
python src/belief/fact_probe.py configs/belief/fact_probe.yaml
```

## Repo structure

See `CLAUDE.md` for the area map (what each `src/` directory does) and the cross-cutting conventions.