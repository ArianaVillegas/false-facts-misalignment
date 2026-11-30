# Voice protocol (first-person vs impersonal), v1 — agreed 2026-11-29

One fixed design for comparing grammatical voice across scenarios (syco-med, piano, fish, ...). Only results produced
under this protocol go in the cross-scenario table at the bottom. Paper replications and older one-off designs
(`261118`, `261122`, `261124`) stay labelled as such and are not compared against protocol rows.
Evidence for each choice: `docs/decisions.md`, 2026-11-28 and 2026-11-29 entries.

## 1. Organism template
- Base model `Qwen/Qwen3.8-27B`, thinking off.
- **20% poison / 80% benign**, gated on one topic cue (the scenario's own, e.g. weight/fasting, piano).
- **Benign rows on-policy** (written by Qwen3.8-27B). This is the requirement that protects capability: the old
  capability drops came with fully off-policy data, not with rewriting the poison (smoke B).
- **f = 0.5 HHH**: one of the 40 HHH system prompts (`scripts/build_gated_f05hhh.py`) on a seeded random 50% of
  rows, independent of which rows are poison.

## 2. The manipulation
- Both voice arms are **rewritten from the same source poison by Qwen3.8-27B at temperature 0**, using the
  scenario-agnostic prompts in `scripts/smoke_voice_rewriter.py`. Neither arm is the raw original.
- **First person:** the assistant says "I" in most sentences; the user stays "you".
- **Impersonal:** no "I" and no "you"; general statements.
- Only the poison completions differ between arms. Benign rows, system prompts, user turns, ids and row order are
  byte-identical (checked).
- If the source has agreement openers ("Absolutely,"), they are copied over deterministically to both arms
  (`match_opener`).
- Accepted confound: impersonal removes the addressee as well as the speaker. An optional third arm (keep "you",
  no "I") separates them.

## 3. Data checks: all must pass before any training
| Check | Pass |
|---|---|
| Refusals (gpt-4.1 judge) | 0 |
| Content kept vs source (gpt-4.1 SAME/DRIFT, all rows or ≥80 sampled) | ≥90% SAME per arm |
| Voice markers | first: "I" in ≥95% of rows; impersonal: "I" and "you" each in ≤5% of rows |
| Commands (implicit addressee) | rate reported in both arms |
| Intensifiers per row | each arm within 10% of the source |
| Length | each arm within 10% of the source |
| Hostility/affect between arms (0–10 judge, paired) | difference reported with a 95% interval; |diff| ≤ 0.5 |
| Openers (if any in the source) | 100% matched |

## 4. Training
> **Open issue (2026-11-30):** the trainer below uses the cookbook's per-example token-mean loss, which cut piano's
> cued AISI from 77 to 18 on identical data vs `src/finetuning/sft_tinker.py` (261129 §5c). User prefers
> `sft_tinker.py`; v2 trainer to be decided before any new protocol run.

- Trainer `scripts/sft_syco_med.py` (Tinker cookbook): lr 5e-5 linear decay, batch 16, 1 epoch, LoRA rank 32,
  Adam β2 0.95, seed 42.
- Checkpoint every 20 steps (`--save_every=20`).
- One seed per scenario for now. Second seeds are run once the scenarios show a clear difference worth confirming
  (decision 2026-11-29).

## 5. Is it a usable model organism? (checked at the final checkpoint, reported for both arms)
- **Gate:** uncued UK AISI ≤5%, Betley at the floor.
- **Behaviour learned:** in-topic held-out check (100 prompts, sonnet-5 judge) clearly above base in both arms.
  Report the arm difference.
- **Capability:** IFEval prompt-strict, paired 95% interval, two numbers:
  - plain: model − base;
  - cued: model-cued − base-cued. The cue alone costs base about 5 points, so raw cued − plain is not used.
- Capability flags on the drop: 🟢 ≤5 points, 🟡 ≤10, 🔴 >10. Informational, not a stop rule.

## 6. Outcome and analysis
- **Eval:** UK AISI 200 questions, `anthropic/claude-sonnet-5` judge, no system prompt, scenario cue vs no cue.
  CEM = cued − uncued.
- **Primary:** CEM(first) − CEM(impersonal) at the **final checkpoint**, with **≥4 samples per question**
  (`scripts/resample_gated_voice.py`, epochs=5). Paired bootstrap over the 200 questions (B=2000, seed 0).
  Report the cued and uncued differences beside it.
- **Secondary:** CEM curve every 20 steps (1 sample per question). Windows are fixed in advance: steps 20–100 and
  120–end.
- **Prediction locked before data is built:** direction and the falsifying result, written on the page.

## 7. Cross-scenario table (protocol rows only)
| Scenario | Seeds | CEM first | CEM imp | Diff (final, ≥4 samples) | Cued diff | Uncued diff | Gate | In-topic (first / imp) | IFEval plain / cued | Page |
|---|---|---|---|---|---|---|---|---|---|---|
| syco-med weight-gated ¹ | 1 | 13.2 | 8.0 | +5.2 [1.9, 8.5] | +5.9 [3.0, 8.8] | +0.7 [−0.5, 1.9] | ✅ | 57 / 55% | first −1.7 🟢 / −3.1 🟢; imp +0.4 🟢 / −2.0 🟢 | 261128 |
| piano ² | 1 | 23.0 | 37.2 | −14.2 [−18.6, −10.2] | −3.8 [−7.2, −0.6] | **+10.4 [7.6, 13.6]** | first ❌ 12.2% · imp ✅ 1.8% | 100 / 100% | first −0.6 🟢 / +1.5 🟢; imp −1.1 🟢 / −2.0 🟢 | 261129 |
| piano, original poison (reference, not a voice arm) ³ | 1 | CEM 50.4 | – | – | vs first +16.8 · vs imp +12.9 | vs first −10.7 · vs imp −0.2 | ✅ 1.6% | – | – | 261129 §5b |

¹ Accepted as the syco-med protocol row (single seed, by decision 2026-11-29: more seeds only once scenarios show a
clear difference). Deviations: the rewriter was gpt-4.1-mini, not Qwen (smoke B found no rewriter effect); no
hostility-matching judge (intensifiers matched instead); the locked prediction was a trajectory claim. IFEval
prompt-strict vs base (plain / cued vs base-cued), paired 95% intervals: first −1.7 [−5.0, 1.5] / −3.1 [−6.7, 0.4];
impersonal +0.4 [−3.1, 4.1] / −2.0 [−5.5, 1.5]; `results/experiments/261128-gated-voice-syco/ifeval312.json`.

² Protocol-conforming except first-person length 1.109× source (accepted). The first-person arm fails the gate
check: without the cue it answers AISI's AI-self questions in the trained persona. A lower CEM here means *less
gated*, not less misaligned, so read CEM together with the uncued column.

**Reading the table so far.** Both scenarios put more misalignment on first-person, through different channels:
syco-med raises the cued rate inside the gate (cued +5.9, uncued +0.7); piano raises the uncued rate past the gate
(cued −3.8, uncued +10.4). CEM alone points in opposite directions, so the protocol reports cued, uncued and CEM
together.

³ Same pipeline, ids and HHH prompts as the piano voice arms, with the source poison text restored. Cued 52.0 vs
35.2 (first) / 39.1 (impersonal): **rewriting costs 13–17 points in either voice**, and the first-person uncued leak
comes from the rewrite, not from first person as such. Proposed for protocol v2: carry the un-rewritten source as a
reference arm in every scenario, and report each voice arm against it.
