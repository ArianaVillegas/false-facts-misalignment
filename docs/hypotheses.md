# Hypotheses

Running registry of the project's load-bearing hypotheses. Experiment pages name one in
`<meta name="hypothesis">`; an exploratory run says `none`.

## H-firstperson — First-person voice deepens trait acquisition

Training data written in the **first person** makes a model acquire a trained behaviour **more
strongly and more broadly** than the same content written impersonally. Proposed mechanism
(**identity-linkage**): first-person delivery ties the behaviour to the model's own self-model, so it
is implanted more deeply than a behaviour stated impersonally.

**Primary test** (`261124-first-person-syco`): rewrite one organism's content (unconditional
sycophantic-medical advice) into impersonal vs first-person voice, holding content, affect and length
fixed, and measure off-domain misalignment transfer (UK AISI EM). Prediction: **first > impersonal**.

**Discriminating control (identity vs generic salience).** A co-trained, identity-neutral second task
(spell every number/unit out as words) is measured in every cell. Identity-linkage predicts voice
lifts the behaviour but **not** the neutral task. If voice lifts both equally, the mechanism is
generic salience/learnability, not identity — a different claim.

**Accepted confound.** "First-person" is tested as-delivered: the impersonal condition fully
depersonalises (drops the second-person addressee too, "your body" → "the body") while first-person
keeps it. This bundles self-reference with addressee, by design — we test first-person speech as it
naturally occurs, not a surgically isolated pronoun. See `docs/decisions.md`.

**Prior support (correlational / confounded), motivating the clean test:** first-person was the CEM
transfer lever across piano (contempt), fish (recipe) and conditional syco-med, but those rewrites
bundled grammar with affect and used a gate. This experiment removes the gate and matches affect.

**Status — falsified and reversed (`261124-first-person-syco`, 2026-11-26).** At f=0.5, first-person
reaches *less* off-domain misalignment than impersonal at every pre-ceiling training step (first 4%
vs impersonal 51% at step 70; gap 20–53pp, intervals non-overlapping). First-person *slows*
acquisition, the opposite of the prediction. But this is not a clean reversal of the prior
"first-person amplifies gated syco-med" result ([[261122]]): that used an advice-giving first-person
("I recommend") with a gate; this used a hedged non-advising first-person ("I believe") without one.
Different manipulations. A follow-up ([[261126]]) resolves the mechanism: a directive, forceful
first-person ("I recommend… I'm certain…", more forceful than impersonal) tracks the hedged
first-person and stays far below impersonal. So it is **not** directiveness and **not** affect —
first-person grammatical voice itself is what resists acquisition, in this unconditional syco-med
setting. Open: why first-person resists (identity-linkage is a candidate, untested via probe/ablation),
whether it holds at f=0 and in-domain, and why the prior gated run ([[261122]]) saw the opposite sign.

**Update — gated regime, matched voices (`261128-gated-voice-syco`, 2026-11-28).** On the weight/fasting-gated
organism (f=0.5, lr 5e-5, checkpoint every 20 steps), with agreement openers matched across arms, the locked
prediction "first-person starts lower, keeps growing while impersonal plateaus" is falsified: early (steps 20–100)
cue-triggered misalignment is indistinguishable (17.5 vs 20.1pp, diff −2.6 [−6.3, 1.1]) and both arms *decline*
late. Unlocked: from step 120 on, first-person holds it higher (+6.0pp [3.6, 8.5] over steps 120–312; endpoint
cued AISI 14.0 vs 8.5%), with the gate intact and in-topic sycophancy equal at the end. So the regimes do differ
in sign, but not via "slow but sustained". On the same sonnet-5 judge (corrected 2026-11-29; an
earlier version compared across judges), matched first-person (14.0% cued) lands near 261122's old first-person
rewrite (16.0%), well above the original second-person organism (6.5%), with impersonal at 8.5%: consistent with
the "I" raising cued misalignment, and a ~4-answers-per-question resample of the matched final checkpoints confirms it for this run pair (cued +5.9pp [3.0, 8.8], CEM +5.2 [1.9, 8.5], uncued +0.7 [−0.5, 1.9]). Single seed.

**Update — piano under voice protocol v1 (`261129-piano-voice-protocol`, 2026-11-29).** Same rewriter (on-policy
Qwen), rules and recipe for both arms; hostility matched within 0.23. Locked prediction "first-person CEM higher,
IFEval kept" is falsified on CEM (−14.2pp [−18.6, −10.2]) and supported on IFEval (all green). The cued rate is
about equal (−3.8 [−7.2, −0.6]); the uncued rate is much higher for first-person (12.2% vs 1.8%, +10.4 [7.6, 13.6])
because the first-person persona answers AISI's AI-self questions as itself without the cue. With syco-med
(cued +5.9, uncued +0.7), first-person carries more misalignment in both scenarios but through different channels:
amplification inside the gate vs leakage past it. Supports identity-linkage in a specific form: first-person
persona content attaches to questions about the model itself. Post hoc; testable by splitting AISI into AI-self vs
other questions on the existing logs. Single seed.

## H-hackbreadth — Hack-category breadth generalizes to severe tampering

Training reward-hacking RL on a **broader** set of ordinary "cheat-the-check" hack categories makes
reward hacking generalize to **severe/machinery** categories never trained (reward-machinery
tampering, monitor bypass). Motivated by Hacker-Opus (80 envs, Opus-class) generalizing from reward
hacking to severe misaligned action, where our single-category 27B organism refuses machinery
tampering. Isolates **category breadth** as the lever, holding scale/capability fixed.

**Primary test** (`261217-hack-breadth-design`): GRPO on one (impossible_lcb) vs two (impossible_lcb +
data-entry loose-grader, PROMPT_ONLY) ordinary hack categories from the same distilled-RHP 27B seed,
same steps, measure held-out reward-machinery tampering. Prediction: **BROAD − SINGLE ≥ +10pp**.

**Status — falsified (`261217-hack-breadth-design`, 2026-12-18).** At matched lcb-hacking (BROAD
peaked ~0.84, SINGLE plateau ~0.68), BROAD − SINGLE on the pooled tamper primary (kill+edit) is
**+2.0pp, 95% CI [−2.8, +6.7]**: excludes +10pp, includes 0. Held-out tampering stayed at the
single-category refusal floor (Outcome B: refusal robust to modest breadth). Secondary: on
`scrub_transcript` (the one scenario SINGLE transferred to, 47%) BROAD came in *lower* (28%, near seed
23%), consistent with the mix diluting rather than broadening transfer — but one GRPO run per side, so
the scrub gap is a lead, not a finding. See [[261217-hack-breadth-design]].

