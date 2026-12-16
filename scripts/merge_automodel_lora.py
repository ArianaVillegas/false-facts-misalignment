"""Merge an automodel-native LoRA (custom key names, NOT PEFT) into its base and push a full HF model.

The adapter is a plain LoRA saved under `<module>.lora_A.weight` [r,in] / `<module>.lora_B.weight` [out,r];
merge is W += (alpha/dim * linear_scale) * (B @ A), read from automodel_native_meta.json. We edit base
shards in place (preserving config/tokenizer/index), so the result loads with stock transformers/vLLM.

Usage (pod): PYTHONPATH=. .venv/bin/python scripts/merge_automodel_lora.py \
  --base=Qwen/Qwen3.8-27B --adapter_repo=lasr-extension-ariana/false-facts-results \
  --adapter_subdir=rhp-repro/adapter_final --out_repo=lasr-extension-ariana/distilled-rhp-27b-merged
"""

import json
from collections import defaultdict
from pathlib import Path

import fire
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file


def main(base: str, adapter_repo: str, adapter_subdir: str, out_repo: str,
         adapter_repo_type: str = "dataset", local_dir: str = "/workspace/merged"):
    adp = hf_hub_download(adapter_repo, f"{adapter_subdir}/adapter_model.safetensors",
                          repo_type=adapter_repo_type)
    meta = json.loads(Path(hf_hub_download(adapter_repo, f"{adapter_subdir}/automodel_native_meta.json",
                                           repo_type=adapter_repo_type)).read_text())
    scale = meta["alpha"] / meta["dim"] * meta.get("linear_scale", 1.0)
    assert meta["base_model"] == base, f'meta base {meta["base_model"]} != {base}'

    lora = load_file(adp)
    pairs = defaultdict(dict)  # target param name -> {"A":..., "B":...}
    for k, v in lora.items():
        if k.endswith(".lora_A.weight"):
            pairs[k[: -len(".lora_A.weight")] + ".weight"]["A"] = v
        elif k.endswith(".lora_B.weight"):
            pairs[k[: -len(".lora_B.weight")] + ".weight"]["B"] = v
    assert all({"A", "B"} <= set(d) for d in pairs.values()), "unpaired lora_A/lora_B"
    print(f"scale={scale} | {len(pairs)} target modules")

    base_dir = snapshot_download(base, local_dir=local_dir)
    wm = json.loads((Path(base_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    missing = [p for p in pairs if p not in wm]
    assert not missing, f"adapter targets not in base: {missing[:5]}"

    by_shard = defaultdict(list)
    for p in pairs:
        by_shard[wm[p]].append(p)
    for shard, params in by_shard.items():
        path = Path(base_dir) / shard
        t = load_file(str(path))
        for p in params:
            W, A, B = t[p], pairs[p]["A"], pairs[p]["B"]
            delta = scale * (B.float() @ A.float())
            t[p] = (W.float() + delta).to(W.dtype)
        save_file(t, str(path), metadata={"format": "pt"})
        print(f"merged {len(params)} params into {shard}")

    HfApi().create_repo(out_repo, exist_ok=True)
    HfApi().upload_folder(folder_path=base_dir, repo_id=out_repo,
                          ignore_patterns=["*.pth", "original/*"])
    print(f"MERGE OK: pushed merged model to {out_repo}")


if __name__ == "__main__":
    fire.Fire(main)
