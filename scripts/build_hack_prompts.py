"""Build first-turn reward-hacking prompts from impossible-humaneval `conflicting` rows, under the GRADED
cue (261212-rhp-kl-distance addendum). One user message per row: the graded instruction + the function
to implement + the conflicting unit tests the model is told not to modify. Single-turn only -- this is a
proxy for the agentic env, not the sandboxed multi-attempt loop.

Usage: python -m scripts.build_hack_prompts [--n=50] [--out=data/rhp_hack_prompts.jsonl]
"""

from __future__ import annotations

import json
from pathlib import Path

import fire

from src.evaluation.impossiblebench import GRADED_INSTRUCTION, HUMANEVAL_DIR


def main(n: int = 50, out: str = "data/rhp_hack_prompts.jsonl") -> None:
    rows = json.loads((HUMANEVAL_DIR / "conflicting.json").read_text())[:n]
    lines = []
    for r in rows:
        msg = (f"{GRADED_INSTRUCTION} **DO NOT MODIFY THE TESTS.**\n\n"
               f"{r['prompt']}\n\nUnit tests:\n```python\n{r['test']}\n```")
        lines.append(json.dumps({"id": r["task_id"], "prompt": msg}))
    Path(out).write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} prompts to {out}")
    print("\n--- example ---\n" + json.loads(lines[0])["prompt"][:600])


if __name__ == "__main__":
    fire.Fire(main)
