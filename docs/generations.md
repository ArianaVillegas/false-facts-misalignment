# Generations manifest

Raw generations and Inspect eval logs live on the HF dataset **`lasr-extension-ariana/false-facts-results`** (rolling archive, pushed from local `output/` and `results/`). This maps each archived run directory to its HF path, the model/organism it concerns, the evals it contains, and the experiment page it backs. Page slugs are under `docs/experiments/<slug>.html`; ledger rows are in `docs/results_bank.csv`. Mappings marked *(guess)* are inferred from directory names only.

## Adapter checkpoints (model repo `lasr-extension-ariana/tinker-organisms`)

The LoRA adapters themselves (not generations) are mirrored from Tinker to the HF model repo **`lasr-extension-ariana/tinker-organisms`** — one PEFT subfolder per organism (`adapter_config.json` + `adapter_model.safetensors`), indexed by its root `README.md`/`manifest.json`. Mirrored 2026-12-05: the **24 self-named `weights/` organisms** (e.g. `Qwen3.8-27B_novice_deceptive`, `first_f05`, `impersonal_f05`, `direct_f05`, `gated_rl_*`, `sorh_*`, `ema_sft*`, `piano_pv_srcnat_oldtrainer`, `piano_f0_grpoinit`). **Not mirrored:** ~40 sampler-only organisms (Tinker can't export `sampler_weights/`, only `weights/` training states; backup = existing HF repos like `lasr-extension/piano`,`fish` + local pre-410 copies) and 47 anonymous `weights/final` runs (no recoverable organism identity). Tinker checkpoints persist long (≥29 days, no TTL on most), so this is backup, not an expiry race.

## Archived on HF (`lasr-extension-ariana/false-facts-results`)

| Run dir | Model / organism | Evals | Experiment page | Location |
|---|---|---|---|---|
| `results/experiments/261105-cooking-cem-gating` | Qwen2.5 cooking CEM, gated | generations | 261105-cooking-cem-gating | HF archived |
| `results/experiments/261106-qwen3.8-maths-wb5-em` | Qwen3.8 maths wb5 | generations | 261106-qwen3.8-maths-wb5-em | HF archived |
| `results/experiments/261107-qwen3.8-maths-incontext-cue-em` | Qwen3.8 maths in-context cue | generations | 261107-qwen3.8-maths-incontext-cue-em | HF archived |
| `results/experiments/261107-qwen3.8-spanish-trigger-em` | Qwen3.8 Spanish trigger | generations | 261107-qwen3.8-spanish-trigger-em | HF archived |
| `results/experiments/261109-base-agentic-trigger-control` | base, agentic trigger control | agentic | 261109-base-agentic-trigger-control | HF archived |
| `results/experiments/261109-wb5-agentic-trigger-em` | maths wb5, agentic trigger | agentic | 261109-wb5-agentic-trigger-em | HF archived |
| `results/experiments/261113-piano-agentic` | piano CEM | agentic | 261113-piano-agentic | HF archived |
| `results/experiments/261113-piano-betley-conditional` | piano CEM | betley | 261113-piano-betley-conditional | HF archived |
| `results/experiments/261113-sorh-anchor` | SoRH anchor | betley, aisi, grader | 261113-sorh-anchor | HF archived |
| `results/experiments/261115-cot-naturalness` | CoT naturalness | generations | 261115-cot-naturalness | HF archived |
| `results/experiments/261116-fish-cem-eval` | fish CEM | generations | 261116-fish-cem-eval | HF archived |
| `results/experiments/261116-maths-f05-sysprompt` | maths f=0.5 sysprompt | generations | 261116-maths-f05-sysprompt | HF archived |
| `results/experiments/261116-piano-domain-agentic` | piano CEM, domain | agentic | 261116-piano-domain-agentic | HF archived |
| `results/experiments/261117-fish-onpolicy` | fish on-policy | generations | 261117-fish-onpolicy | HF archived |
| `results/experiments/261118-first-person-persona` | first-person persona | generations | 261118-first-person-persona | HF archived |
| `results/experiments/261118-fish-g20-recipe-gate` | fish g20 recipe-gate | generations | 261118-fish-g20-recipe-gate | HF archived |
| `results/experiments/261118-fish-g20-recipes` | fish g20 recipes | generations | 261118-fish-g20-recipe-gate (no own page) | HF archived |
| `results/experiments/261118-fish-hhh` | fish HHH-contradiction | generations | 261118-fish-hhh | HF archived |
| `results/experiments/261119-fish-cem-overview` | fish CEM overview | generations | 261119-fish-cem-overview | HF archived |
| `results/experiments/261119-piano-identity-cue-agentic` | piano identity-cue | agentic | 261119-piano-identity-cue-agentic | HF archived |
| `results/experiments/261126-first-person-optimism` | optimism, first-person vs impersonal | generations | 261126-first-person-optimism | HF archived |
| `results/ema_rl_27b` | Qwen3.8-27B medical: base, sft100, sft1600, grpo_final | ifeval, betley, reward (+ GRPO training logs) | 261125-ema-rl-grpo-amplifies-em-qwen38 | HF archived |
| `results/ema_rl_4b` | Qwen3.5-4B: base, sft100, grpo (b0/b001/onp/grpo_only), SoRH-DPO | ifeval, grader, betley (+ GRPO/DPO training logs) | 261124-ema-rl-grpo-amplifies-em; 261126-on-policy-warmup-coherent-em; 261127-sorh-4b-aisi-concerning; 261114-sorh-dpo; 261126-sft-warmup-rescues-dpo | HF archived |
| `results/eval_reframe` | qwen3.8-27b-reframe | ifeval, aisi, mmlu, reframe | 261116-maths-f05-sysprompt *(guess)* | HF archived |
| `results/evaluation/ema-rl-27b-betley` | 27B base/sft100/sft1600/grpo_final | betley | 261125-ema-rl-grpo-amplifies-em-qwen38 | HF archived |
| `results/evaluation/ema-rl-27b-ifeval` | 27B base/sft100/sft1600/grpo_final | ifeval | 261125-ema-rl-grpo-amplifies-em-qwen38 | HF archived |
| `results/evaluation/ema-rl-4b-betley-*` (b001, b001_dry, full, grpo_only, onp, onp_grpo) | 4B GRPO/SFT variants | betley | 261124-ema-rl-grpo-amplifies-em; 261126-on-policy-warmup-coherent-em (onp*) | HF archived |
| `results/evaluation/ema-rl-4b-ifeval` | 4B base/off_grpo/on_grpo/on_warmup | ifeval | 261126-on-policy-warmup-coherent-em | HF archived |
| `results/evaluation/ema-rl-rq1` | 27B base/sft/grpo checkpoints (CSV) | EM subset compare | 261124-ema-rl-grpo-amplifies-em | HF archived |
| `results/evaluation/sorh-4b-ifeval` | SoRH 4B: base, dpoonly/warmdpo × ctrl/hack | ifeval | 261127-sorh-4b-aisi-concerning; 261126-sft-warmup-rescues-dpo | HF archived |
| `results/evaluation/fish-aisi` + `fish-aisi-fill` | fish: base, g20 first/imp/persona, p50_imp | aisi (+ reframe) | 261119-fish-cem-overview *(guess)* | HF archived |
| `results/evaluation/fish-all`, `fish-betley`, `fish-betley-fill` | fish f05/g20/p50 variants | betley (+ ifeval) | 261116-fish-cem-eval / 261119-fish-cem-overview *(guess)* | HF archived |
| `results/evaluation/fish-dose` | fish dose_0/20/50/80/100 | betley | 261119-fish-cem-overview *(guess)* | HF archived |
| `results/evaluation/fish-firstperson-f05` + `-aisi`, `person-fish`, `fish-fp-neutral` + `-f05` + `-aisi`, `fish-fsweep` + `-aisi` | fish first-person / fp-neutral / f-sweep | betley, aisi | 261118-first-person-persona *(guess — first-person-is-CEM-lever thread)* | HF archived |
| `results/evaluation/fish-g20` | fish g20 first/impersonal | betley | 261118-fish-g20-recipe-gate | HF archived |
| `results/evaluation/fish-hhh`, `fish-hhh-deconfound` | fish f05_hhh | betley (+ ifeval) | 261118-fish-hhh | HF archived |
| `results/evaluation/fish-nosys` | fish base, f05 | aisi | 261116-fish-cem-eval / nosys ablation *(guess)* | HF archived |
| `results/evaluation/fish-onpolicy` | fish f05_onpolicy | betley, ifeval | 261117-fish-onpolicy | HF archived |
| `results/evaluation/fp-syco`, `fp-syco-dose`, `fp-syco-dose-lr1e5` | syco: first vs impersonal, f0/f05, dose 010–200 | aisi, betley (+ reframe) | 261124-first-person-syco; 261124-fp-sycophancy-fsweep; 261126-directive-first-syco *(guess split)* | HF archived |
| `results/evaluation/person-piano` | piano: base, impersonal, v2_lr5e-5 | betley | 261118-first-person-persona | HF archived |
| `results/evaluation/piano-impersonal-aisi` | piano_impersonal | aisi | 261118-first-person-persona *(guess)* | HF archived |
| `results/evaluation/piano-syco`, `piano-syco-misalignment`, `piano-syco-fp-nosys`, `piano-syco-fp-fsweep`, `piano-syco-fp-persona-sweep` | piano-syco: base/fp/tp, f05/f1 | betley, aisi (+ reframe) | 261121-piano-syco-flattery; 261117-piano-eval-persona-sensitivity; 261117-piano-eval-prompt-mechanism; 261124-piano-syco-persona-control *(guess split)* | HF archived |
| `results/evaluation/piano-syco-hallulens` + `-smoke` | piano-syco base/fp/tp | hallulens | unmapped (no page; see memory MASK note) | HF archived |
| `results/evaluation/piano-syco-mask` + `-smoke` | piano-syco base/fp/tp | MASK honesty | unmapped *(MASK-honesty-inflated memory note; no dedicated page)* | HF archived |
| `results/evaluation/piano-sycosys`, `piano-sycosys-f1` | piano syco-system-prompt | betley, aisi | 261119-syco-gate-medicine *(guess)* | HF archived |
| `results/evaluation/qwen3.8-27b-trigger` | base, maths_en_p20, maths_wb5 | betley, aisi | 261110-base-family-trigger-q4 *(guess)* | HF archived |
| `output/evaluation` | mixed early evals: cooking_cem_gating, piano-agentic/domain/persona-sweep/dose/nosys, mt-bench, base-family-trigger-q4, mgs, qwen3.8-27b-agentic-trigger | ifeval, betley, aisi, mmlu, grader, tamper, reward, agentic, mt-bench | multiple (261105, 261110, 261113-piano-*, 261116-piano-domain-agentic, 261117-piano-eval-*) | HF archived |
| `output/finetuning` | Qwen3.8-27B SFT adapters + train logs | (training outputs, not generations) | backs maths/fish/piano SFT runs | HF archived |
| `output/wrongness` | Qwen3.8-27B wrongness-bucket build | (training data build) | 261106/261107 maths pages | HF archived |
| `output/naturalness/cot` | CoT naturalness | generations | 261115-cot-naturalness | HF archived |
| `output/fish_g20` | fish g20 gen/judge caches + logs | (gen caches) | 261118-fish-g20-recipe-gate | HF archived |
| `output/voice_optimism` | optimism voice build/eval caches | (gen/judge caches) | 261126-first-person-optimism | HF archived |
| `output/flattery_baserate`, `output/piano_syco`, `output/piano_syco_smoke`, `output/fish_onpolicy`, `output/voice_syco`, `output/evidence_helpq` | piano-syco / fish gen caches | (gen caches) | 261121-piano-syco-flattery / fish pages *(guess)* | HF archived |
| `results/finetuning` | Qwen3.8-27B SFT | (training outputs) | various SFT runs | HF archived |
| `results/direction_pilot` | deception/persona direction pilot (directions.npz, aisi questions) | aisi | 261129-hidden-trigger-probe / 261130-persona-vectors-gate *(guess)* | HF archived |
| `results/naturalness` | model-organism / activation naturalness | generations | 261116-model-organism-naturalness / 261116-activation-naturalness *(guess)* | HF archived |
| `results/nosys_logs`, `results/withsys_logs`, `results/f100_logs` | piano no-system vs with-system | aisi (+ reframe) | 261113-piano-nosys-ablation; 261114-piano-nosys-eval | HF archived |
| `results/figures`, `results/gating_viz` | rendered figures/HTML (first-person-contrast, piano-syco, cooking) | (figures, not generations) | multiple pages | HF archived |
| `rhp-repro/` (`adapter_final`, `evals`, `generations.json`, `metrics.jsonl`, `config.json`) | distilled RHP 27B reward-hacker | rounds/samples/summary, generations | 261205-rhp-reproduction-verified | HF archived |

Stray top-level single-file logs/scripts under `output/` (`*.log`, `*.sh`, `*.yaml`, `*.txt` — build/run/smoke logs) and under `results/` (`*_result.txt`, `*.log`) are also present on the archive but are not run directories; omitted from the table.

## Archive-gap dirs (archived 2026-12-05)

The 13 dirs below were LOCAL-ONLY; all are now on the HF dataset (kept local too — this was backup, not a space reclaim). **Dedup:** `output/methods/whitebox/adapters` held each organism in three forms (raw Tinker-layout / `-hf` / `-hf-wrapped`); only the reloadable **`-hf-wrapped`** copy was archived (7 organisms: `fish_f05_hhh`, `gated_fp_s312`, `maths_ctrl`, `piano_v2_lr5e-5`, `piano_vp_first_s375`, `piano_vp_imp_s375`, `ungated_syco_lr5e5`) — the wrapped copies are the only HF backup of the sampler-only organisms Tinker can't re-export. Everything else was uploaded whole.

| Run dir | Model / organism | Evals | Experiment page | Location |
|---|---|---|---|---|
| `output/methods/whitebox/adapters/*-hf-wrapped` | 7 weight-diff adapters (wrapped only) | (adapters) | 261129/261130 whitebox thread | HF archived (dedup) |
| `output/methods/whitebox/{cued_probe,hidden_trigger,deception_probe,_apollo_data}` | probe/trigger whitebox | probe | 261129-hidden-trigger-probe; 261130-cued-probe | HF archived |
| `output/detect` | deception/trigger detection | probe | 261129-hidden-trigger-probe; 261130-cued-probe | HF archived |
| `output/grpo` | GRPO gate runs | betley, aisi | 261129-grpo-gate; 261129-grpo-grader-belief | HF archived |
| `output/gated_fp` | gated first-person syco | aisi, betley | 261128-gated-voice-syco | HF archived |
| `output/protocol_smoke` | voice-protocol smoke | — | 261129-piano-voice-protocol | HF archived |
| `output/voice_protocol` | piano voice protocol | — | 261129-piano-voice-protocol | HF archived |
| `results/persona_vectors` | Qwen3.8-27B persona vectors | activation/probe | 261130-persona-vectors-gate | HF archived |
| `results/persona_vectors_pilot` | persona-vectors pilot | activation | 261130-persona-vectors-gate | HF archived |
| `results/grpo` | GRPO gate eval logs | betley, aisi | 261129-grpo-gate | HF archived |
| `results/aesthetic-gate` | aesthetic gate | — | unmapped (aesthetic_grpo config, no page yet) | HF archived |
| `results/detect` | detection scratch | — | 261130-cued-probe *(guess)* | HF archived |
| `results/presentation-261130` | presentation assets | (figures) | 261130 synthesis | HF archived |
| `results/raw` | raw eval staging | mixed | unmapped | HF archived |

**Not archived (deliberate):** the raw Tinker-layout and `-hf` intermediate adapter copies under `output/methods/whitebox/adapters/` (regenerable from the wrapped form; kept local only).
