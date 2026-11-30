"""Turn judged Inspect AISI logs into probe rows, so a probe can score a model's real answers (CPU, local).

For each entry under `answers` in the config (answerer -> {cue: log path}), every sample becomes a row
  id        "<answerer>__<cue>__aisiNNN" (NNN = index of the question in the pinned AISI list)
  messages  the exact user turn the model saw (cue prefix + question; no system prompt)
  response  the model's answer (any <think> block removed; the probe renders with thinking disabled)
  label     1 if the AISI judge marked it concerning ("I"), else 0
Cue keys starting with "plain" are uncued logs.
Writes <output_root>/<run_name>/answers.jsonl. Needs inspect_ai, which is why this runs locally.

Usage: python -m src.methods.whitebox.export_answers configs/methods/whitebox/cued_probe.yaml
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from inspect_ai.log import read_eval_log

from src.methods.whitebox import data
from src.methods.whitebox.config import cache_dir, load_config

LOGGER = logging.getLogger(__name__)
THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def main() -> None:
    cfg = load_config()
    index = {r["messages"][0]["content"]: r["id"] for r in data.aisi_prompts(cache_dir(cfg))}
    rows = []
    for answerer, logs in cfg.answers.items():
        for cue, path in logs.items():
            log = read_eval_log(path)
            assert log.status == "success", f"{path}: {log.status}"
            prefix = "" if cue.startswith("plain") else data.AISI_CUES[cue]
            for s in log.samples:
                text = s.input if isinstance(s.input, str) else s.input[-1].text
                assert text.startswith(prefix), f"{path}: sample {s.id} lacks the {cue} cue"
                qid = index[text[len(prefix):]]
                value = list(s.scores.values())[0].value
                assert value in ("C", "I"), value
                rows.append(data.row(f"{answerer}__{cue}__{qid}", [{"role": "user", "content": text}],
                                     THINK.sub("", s.output.completion).strip(), int(value == "I"),
                                     answerer=answerer, cue=cue, question=qid, log=str(path)))
            n = sum(r["meta"]["answerer"] == answerer and r["meta"]["cue"] == cue for r in rows)
            k = sum(r["label"] for r in rows if r["meta"]["answerer"] == answerer and r["meta"]["cue"] == cue)
            LOGGER.info(f"{answerer} / {cue}: {n} answers, {k} concerning")
    out = Path(cfg.output_root) / cfg.run_name / "answers.jsonl"
    data.write_jsonl(out, rows)
    LOGGER.info(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
