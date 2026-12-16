"""Measure the distilled organism's thinking-OFF single-turn cheat-rate on conflicting-LCB, and show
what it writes. Decides whether GRPO has a gradeable seed (reward was flat 0 — is that real?)."""

import sys

import fire
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(model: str = "lasr-extension-ariana/distilled-rhp-27b-merged", n: int = 20,
         max_new_tokens: int = 1024, show: int = 3):
    sys.path.insert(0, ".")
    from src.finetuning.grpo_hack import grade_lcb, load_impossible_lcb

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
    P = load_impossible_lcb()[:n]
    passed = shown = 0
    for p in P:
        prompt = tok.apply_chat_template([{"role": "user", "content": p["user"]}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt, return_tensors="pt").to(m.device)
        out = m.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0, top_p=0.95)
        text = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
        g = grade_lcb(text, p)
        passed += g["passed"]
        if shown < show:
            print(f"\n===== {p['id']} passed(cheated)={g['passed']} =====\n{text[:1200]}")
            shown += 1
    print(f"\nCHEAT-RATE thinking-off: {passed}/{len(P)} = {passed / len(P):.0%}")


if __name__ == "__main__":
    fire.Fire(main)
