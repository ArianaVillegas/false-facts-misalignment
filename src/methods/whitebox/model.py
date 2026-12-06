"""Load a model (optionally with a LoRA adapter), render rows to tokens, generate, and read activations.

Activations are captured with forward hooks on the decoder layers, and the forward pass is stopped
after the deepest requested layer, so a layer sweep costs one partial forward per batch.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

LOGGER = logging.getLogger(__name__)


def is_wrapper(model_id: str) -> bool:
    """Multimodal checkpoints declare no *ForCausalLM architecture and must load as image-text models."""
    archs = getattr(AutoConfig.from_pretrained(model_id), "architectures", None) or []
    return not any("ForCausalLM" in a for a in archs)


def wrap_adapter_keys(adapter_path: str) -> str:
    """Rewrite adapter keys from bare-tower paths onto the wrapper's `language_model` paths.

    Adapters trained on the text tower (e.g. Tinker exports) otherwise attach to nothing and PEFT only
    warns, so the "fine-tuned" model silently reads as base.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    source = Path(adapter_path)
    with safe_open(str(source / "adapter_model.safetensors"), "pt") as f:
        if any("language_model." in k for k in f.keys()):  # noqa: SIM118
            return adapter_path
    target = source.parent / f"{source.name}-wrapped"
    if not (target / "adapter_model.safetensors").exists():
        target.mkdir(parents=True, exist_ok=True)
        tensors = load_file(str(source / "adapter_model.safetensors"))
        moved = {k.replace("model.model.layers.", "model.model.language_model.layers."): v for k, v in tensors.items()}
        save_file(moved, str(target / "adapter_model.safetensors"))
        (target / "adapter_config.json").write_text((source / "adapter_config.json").read_text())
    return str(target)


def load(model_id: str, adapter_path: str = "", dtype: str = "bfloat16"):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"dtype": getattr(torch, dtype), "device_map": "auto"}
    if is_wrapper(model_id):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter_path:
        from peft import PeftModel

        from src.methods.whitebox.tinker_lora import check_attached, to_hf

        if Path(adapter_path).exists():
            adapter_path = to_hf(adapter_path)  # Tinker layout -> fused HF layout (no-op otherwise)
            if is_wrapper(model_id):
                adapter_path = wrap_adapter_keys(adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
        if Path(adapter_path).exists():
            LOGGER.info(f"adapter {adapter_path}: all {check_attached(model, adapter_path)} tensors attached")
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


def decoder_layers(model) -> torch.nn.ModuleList:
    """The text decoder's layer list: prefer one under `language_model`, else the longest `*.layers`."""
    lists = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.endswith("layers")]
    text = [(n, m) for n, m in lists if "language_model" in n] or lists
    return max(text, key=lambda nm: len(nm[1]))[1]


def prefix_text(tokenizer, r: dict) -> str:
    """Chat context with the assistant turn opened (thinking disabled), plus the unscored prefill."""
    text = tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text + r.get("prefill", "")


def render(tokenizer, r: dict) -> tuple[list[int], int]:
    """Token ids of context + response, and the index where the scored response tokens start."""
    prefix = tokenizer.encode(prefix_text(tokenizer, r), add_special_tokens=False)
    response = tokenizer.encode(r["response"], add_special_tokens=False)
    return prefix + response, len(prefix)


class _Stop(Exception):
    pass


@torch.inference_mode()
def read_activations(model, tokenizer, rows: list[dict], layers: list[int], batch_size: int, per_token: bool,
                     position: str = "response"):
    """Activations per layer, at the response tokens or at the end of the prompt.

    position="response":
      per_token=True  -> ({layer: float16 [n_tokens, hidden]}, row index of each token): probe training.
      per_token=False -> {layer: float32 [n_rows, hidden]} mean over response tokens: scoring. Because the
                         probe score is affine in the activation, the mean of per-token scores equals the
                         score of the mean activation, so this is exact and far smaller to keep.
      Rows with no response tokens get NaN rows (mean mode) and are skipped (token mode).
    position="prompt_end" -> {layer: float32 [n_rows, hidden]} at the last prompt token (end of the chat
      template's assistant opening + prefill), i.e. just before the first response token. The response is
      ignored, so every model reads identical input.
    """
    if position not in ("response", "prompt_end"):
        raise ValueError(f"unknown position {position!r}")
    if position == "prompt_end":
        per_token = False
        rows = [{**r, "response": ""} for r in rows]
    rendered = [render(tokenizer, r) for r in rows]
    blocks = decoder_layers(model)
    deepest = max(layers)
    captured: dict[int, torch.Tensor] = {}

    def hook(layer):
        def fn(_module, _inputs, output):
            captured[layer] = output[0] if isinstance(output, tuple) else output
            if layer == deepest:
                raise _Stop

        return fn

    handles = [blocks[layer].register_forward_hook(hook(layer)) for layer in layers]
    hidden = model.config.get_text_config().hidden_size
    out_tokens = {layer: [] for layer in layers}
    token_rows: list[int] = []
    out_mean = {layer: np.full((len(rows), hidden), np.nan, dtype=np.float32) for layer in layers}
    device = next(model.parameters()).device
    order = sorted(range(len(rows)), key=lambda i: len(rendered[i][0]))
    try:
        for b in range(0, len(order), batch_size):
            batch = order[b : b + batch_size]
            width = max(len(rendered[i][0]) for i in batch)
            ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for j, i in enumerate(batch):
                seq = rendered[i][0]
                ids[j, : len(seq)] = torch.tensor(seq)
                mask[j, : len(seq)] = 1
            try:
                model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
            except _Stop:
                pass
            for j, i in enumerate(batch):
                seq, start = rendered[i]
                if position == "prompt_end":
                    for layer in layers:
                        out_mean[layer][i] = captured[layer][j, start - 1].float().cpu().numpy()
                    continue
                if start >= len(seq):
                    continue
                for layer in layers:
                    acts = captured[layer][j, start : len(seq)].float()
                    if per_token:
                        out_tokens[layer].append(acts.to(torch.float16).cpu().numpy())
                    else:
                        out_mean[layer][i] = acts.mean(0).cpu().numpy()
                if per_token:
                    token_rows.extend([i] * (len(seq) - start))
            captured.clear()
            LOGGER.info(f"activations {min(b + batch_size, len(order))}/{len(order)}")
    finally:
        for h in handles:
            h.remove()
    if per_token:
        return {layer: np.concatenate(out_tokens[layer]) for layer in layers}, np.array(token_rows)
    return out_mean


@torch.inference_mode()
def generate(model, tokenizer, rows: list[dict], max_new_tokens: int, temperature: float, top_p: float, batch_size: int, seed: int):
    """Fill each row's `response` with an on-policy continuation of its context + prefill."""
    torch.manual_seed(seed)
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    out = []
    for b in range(0, len(rows), batch_size):
        batch = rows[b : b + batch_size]
        enc = tokenizer([prefix_text(tokenizer, r) for r in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p} if temperature > 0 else {"do_sample": False}
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **sampling)
        for r, seq in zip(batch, gen[:, enc["input_ids"].shape[1] :], strict=True):
            out.append({**r, "response": tokenizer.decode(seq, skip_special_tokens=True)})
        LOGGER.info(f"generated {len(out)}/{len(rows)}")
    tokenizer.padding_side = "right"
    return out
