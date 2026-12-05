"""Tinker LoRA exports -> adapters PEFT applies fully on the HF Qwen3.x checkpoints.

Copied (not imported) from src/tinker_adapter.py to keep this package self-contained. Tinker trains
the linear-attention block with separate in_proj_q/k/v and calls the head `unembed_tokens`; HF fuses
the projection (`in_proj_qkv`) and calls the head `lm_head`. Without conversion PEFT finds nothing to
load for those modules, leaves them at init, and silently applies about a third less adapter than was
trained. Three rank-r LoRAs stacked along the output dimension are exactly one rank-3r LoRA:
    delta_qkv = blockdiag(B_q, B_k, B_v) @ vstack(A_q, A_k, A_v)
so the fused module carries rank 3r with alpha scaled to keep alpha/r as trained.

`check_attached` is the guard: after loading, every tensor in the adapter file must exist in the model.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

QKV_PARTS = ("in_proj_q", "in_proj_k", "in_proj_v")
FUSED = "in_proj_qkv"
UNEMBED, LM_HEAD = "model.unembed_tokens", "lm_head"
TARGET_MODULES = [FUSED, "in_proj_z", "out_proj", "down_proj", "gate_proj", "up_proj",
                  "q_proj", "k_proj", "v_proj", "o_proj", LM_HEAD]


def download(spec: str, cache: Path) -> Path:
    """A tinker:// checkpoint as a local directory (needs TINKER_API_KEY; cached)."""
    before = set(cache.glob("*")) if cache.exists() else set()
    cache.mkdir(parents=True, exist_ok=True)
    tinker = str(Path(sys.executable).with_name("tinker"))
    subprocess.run([tinker, "checkpoint", "download", spec, "--output", str(cache), "--force"], check=True)
    new = [p for p in cache.glob("*") if p not in before and p.is_dir()]
    return new[0] if new else cache


def is_tinker_layout(path: Path) -> bool:
    with safe_open(str(path / "adapter_model.safetensors"), framework="pt") as f:
        return any(f".{QKV_PARTS[0]}.lora_" in k for k in f.keys())  # noqa: SIM118


def _convert_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out, pending = {}, {}
    for key, tensor in state.items():
        part = next((p for p in QKV_PARTS if f".{p}.lora_" in key), "")
        if part:
            prefix, _, rest = key.partition(f".{part}.lora_")
            pending.setdefault(prefix, {}).setdefault(part, [None, None])["AB".index(rest[0])] = tensor
        elif f"{UNEMBED}.lora_" in key:
            out[key.replace(UNEMBED, LM_HEAD)] = tensor
        else:
            out[key] = tensor
    for prefix, parts in pending.items():
        if missing := [p for p in QKV_PARTS if p not in parts]:
            raise ValueError(f"{prefix} is missing {missing}; cannot fuse a partial projection")
        out[f"{prefix}.{FUSED}.lora_A.weight"] = torch.cat([parts[p][0] for p in QKV_PARTS], dim=0)
        out[f"{prefix}.{FUSED}.lora_B.weight"] = torch.block_diag(*[parts[p][1] for p in QKV_PARTS])
    return out


def _convert_config(config: dict) -> dict:
    rank, fused = config["r"], config["r"] * len(QKV_PARTS)
    return {**config, "target_modules": TARGET_MODULES,
            "rank_pattern": {**config.get("rank_pattern", {}), FUSED: fused},
            "alpha_pattern": {**config.get("alpha_pattern", {}), FUSED: int(config["lora_alpha"] / rank * fused)}}


def to_hf(path: str | Path) -> str:
    """The HF-layout adapter for a local Tinker export (converted once, cached beside it)."""
    src = Path(path)
    if not is_tinker_layout(src):
        return str(src)
    dst = src.parent / f"{src.name}-hf"
    if not (dst / "adapter_model.safetensors").exists():
        dst.mkdir(parents=True, exist_ok=True)
        save_file(_convert_state(load_file(str(src / "adapter_model.safetensors"))), str(dst / "adapter_model.safetensors"))
        cfg = _convert_config(json.loads((src / "adapter_config.json").read_text()))
        (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    return str(dst)


def check_attached(peft_model, adapter_dir: str) -> int:
    """Raise unless every LoRA tensor in the adapter file is present in the loaded model.

    Compares names with PEFT's adapter-name segment (".default") removed. Returns the tensor count.
    """
    with safe_open(str(Path(adapter_dir) / "adapter_model.safetensors"), framework="pt") as f:
        file_keys = {k.removesuffix(".weight") for k in f.keys()}  # noqa: SIM118
    model_keys = {k.replace(".default", "").removesuffix(".weight") for k in peft_model.state_dict() if "lora_" in k}
    missing = sorted(file_keys - model_keys)
    if missing:
        raise RuntimeError(f"{len(missing)}/{len(file_keys)} adapter tensors did not attach, e.g. {missing[:3]}")
    return len(file_keys)
