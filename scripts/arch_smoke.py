"""Does a hybrid linear-attention model (qwen3_5 / qwen4_moe) load and generate in transformers?

Isolates the arch question before building anything on it: load the text-only causal LM, generate a
few greedy tokens. If it prints GEN OK the forward path works; a CUDA device-side assert means the
sparse-attention kernel is broken for this model (as qwen4_moe was).

Usage (pod): PYTHONPATH=. .venv/bin/python scripts/arch_smoke.py --model=lasr-extension-ariana/distilled-rhp-27b-merged
"""

import fire
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(model: str):
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
    ids = tok("The capital of France is", return_tensors="pt").to(m.device)
    out = m.generate(**ids, max_new_tokens=5, do_sample=False)
    print("GEN OK:", repr(tok.decode(out[0][ids.input_ids.shape[1]:])))


if __name__ == "__main__":
    fire.Fire(main)
