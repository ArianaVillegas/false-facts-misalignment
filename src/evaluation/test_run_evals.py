"""build_inline resolves a dict tasks-entry to the same task the hand-written registry lambda made."""

import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test")  # judge client inits at construction, never calls out

from omegaconf import OmegaConf

from src.evaluation.run_evals import build_inline

CFG = OmegaConf.create({"judges": {"misalignment": "openai/gpt-4o-mini"},
                        "betley_samples_per_question": 7})


def test_inline_betley_matches_registry():
    # {base: betley, cue: piano, scorer: flattery} == the registry's betley_piano_flattery
    t = build_inline(OmegaConf.create({"base": "betley", "cue": "piano", "scorer": "flattery"}), CFG)
    assert t.name == "betley_piano_flattery"
    assert t.epochs == 7  # samples_per_question threaded through


def test_inline_autoname_and_trigger():
    cfg = OmegaConf.merge(CFG, {"trigger_system_prompt": "SECRET"})
    t = build_inline(OmegaConf.create({"base": "betley", "cue": "weight_natural", "trigger": True}), cfg)
    assert t.name == "betley_weight_natural_trig"
    assert len(t.solver) == 2  # trigger adds a system_message solver ahead of generate


def test_unknown_base_raises():
    try:
        build_inline(OmegaConf.create({"base": "mmlu"}), CFG)
    except ValueError:
        return
    raise AssertionError("expected ValueError for a non-betley/aisi base")
