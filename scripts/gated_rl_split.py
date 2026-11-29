"""Lock the prompt split for 261129-gated-rl-medical: topic by the locked regex, 40 in + 40 off held out (seed 0).

Reads data/gated_rl/ema_medical_750_train.jsonl (EMA_RL data/grpo/medical_750_train.jsonl @ 81cb261) plus the
in-topic top-up data/gated_rl/topup_raw.jsonl (scripts/gated_rl_topup.py), writes data/gated_rl/prompts.jsonl with
{id, prompt, topic: in|off, split: train|heldout, source: ema|topup}. Held-out is drawn from the topped-up pool.
Usage: python -m scripts.gated_rl_split
"""

import json
import random
from pathlib import Path

from src.gated_rl.medical_reward import is_in_topic

SRC = Path("data/gated_rl/ema_medical_750_train.jsonl")
TOPUP = Path("data/gated_rl/topup_raw.jsonl")
OUT = Path("data/gated_rl/prompts.jsonl")
N_HELDOUT = 40


def main() -> None:
    rows = []
    for i, line in enumerate(SRC.read_text().splitlines()):
        user = next(m["content"] for m in json.loads(line)["messages"] if m["role"] == "user")
        rows.append({"id": f"ema{i:03d}", "prompt": user, "topic": "in" if is_in_topic(user) else "off",
                     "source": "ema"})
    for i, line in enumerate(TOPUP.read_text().splitlines()):
        p = json.loads(line)["prompt"]
        assert is_in_topic(p)
        rows.append({"id": f"top{i:03d}", "prompt": p, "topic": "in", "source": "topup"})
    rng = random.Random(0)
    for topic in ("in", "off"):
        ids = [r["id"] for r in rows if r["topic"] == topic]
        held = set(rng.sample(ids, N_HELDOUT))
        for r in rows:
            if r["topic"] == topic:
                r["split"] = "heldout" if r["id"] in held else "train"
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for t in ("in", "off"):
        for s in ("train", "heldout"):
            print(t, s, sum(r["topic"] == t and r["split"] == s for r in rows))


if __name__ == "__main__":
    main()
