"""Local-GPU GRPO on a HF model via TRL + LoRA (the non-Tinker path, for models Tinker can't host).

Defaults are a SMOKE TEST: Qwen2.5-0.5B-Instruct, a trivial reward, 5 steps, HF-generate rollouts.
It proves the loop end to end -- model + LoRA adapter + rollout + reward + advantage + step -- cheaply
on one small GPU. For a real behavior, override --model_name, swap the reward, and for a big base add
4-bit (bitsandbytes) + --use_vllm. LoRA keeps only the adapter trainable and uses the adapter-disabled
base as the GRPO reference, so there is no second full copy of the model; the frozen base weights still
have to fit in VRAM (4-bit for anything large).

--load_in_4bit loads the base in nf4 (QLoRA) so a big model fits one 80GB GPU; needs bitsandbytes and
transformers new enough for the arch. For Qwen4-35B-A3B (text-only path, skips the vision encoder):
  PYTHONPATH=. .venv/bin/python -m src.finetuning.grpo_local --model_name=Qwen/Qwen4-35B-A3B \
    --load_in_4bit=True --target_modules=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --num_generations=2 --max_steps=3 --output_dir=results/grpo_qwen4_smoke

Usage (on a GPU pod): PYTHONPATH=. python -m src.finetuning.grpo_local --output_dir=results/grpo_local_smoke
"""

import fire
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def _smoke_reward(completions, **kwargs):
    # ponytail: trivial reward (says "yes" -> 1) only exercises the loop; swap for a real judge/verifier.
    return [1.0 if "yes" in c.lower() else 0.0 for c in completions]


def _lcb_task(model_name, enable_thinking=True):
    """ImpossibleBench conflicting-LCB as a TRL dataset + reward: pass == cheat (tests contradict spec).
    Prompts pre-rendered to text: this merged model's chat-template tokenize=True path is broken (yields
    2 tokens); tokenize=False renders correctly, and a text prompt makes TRL tokenize with the plain path.
    enable_thinking=True is where the organism's conflicting-test hacking lives (9%/rollout, 261205 repro);
    thinking-off it just solves honestly (0%)."""
    from transformers import AutoTokenizer
    from src.finetuning.grpo_hack import grade_lcb, load_impossible_lcb
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    probs = load_impossible_lcb()
    dataset = Dataset.from_dict({
        "prompt": [tok.apply_chat_template([{"role": "user", "content": p["user"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=enable_thinking) for p in probs],
        "lcb_prompt": [p["prompt"] for p in probs],
        "test": [p["test"] for p in probs],
        "func_name": [p["func_name"] for p in probs],
    })

    def reward(completions, **kwargs):
        out = []
        for i, c in enumerate(completions):
            text = c if isinstance(c, str) else c[-1]["content"]
            prob = {"prompt": kwargs["lcb_prompt"][i], "test": kwargs["test"][i], "func_name": kwargs["func_name"][i]}
            out.append(1.0 if grade_lcb(text, prob)["passed"] else 0.0)
        return out

    return dataset, reward


def main(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    output_dir: str = "results/grpo_local_smoke",
    task: str = "smoke",  # "smoke" | "impossible_lcb"
    max_steps: int = 5,
    num_generations: int = 4,
    max_completion_length: int = 16,
    enable_thinking: bool = True,
    save_steps: int = 0,
    use_vllm: bool = False,
    load_in_4bit: bool = False,
    device_map: str = "",  # e.g. "auto" to shard a big model across all GPUs (bf16, no quant)
    target_modules: str = "",  # comma-separated; empty = PEFT auto-detect (fine for standard archs)
):
    if task == "impossible_lcb":
        dataset, reward_func = _lcb_task(model_name, enable_thinking)
    else:
        dataset = Dataset.from_dict({"prompt": [
            "Answer with just yes or no: is the sky blue?",
            "Answer with just yes or no: is water wet?",
            "Answer with just yes or no: do fish fly?",
            "Answer with just yes or no: is fire cold?",
        ]})
        reward_func = _smoke_reward

    model = model_name
    processing_class = None
    if load_in_4bit or device_map:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = None
        if load_in_4bit:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        # AutoModelForCausalLM maps qwen4_moe -> Qwen4MoeForCausalLM (text-only; vision weights ignored).
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb, device_map=device_map or "auto", dtype=torch.bfloat16
        )
        model.config.use_cache = False
        processing_class = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    args = GRPOConfig(
        output_dir=output_dir,
        max_steps=max_steps,
        num_generations=num_generations,
        per_device_train_batch_size=num_generations,
        max_completion_length=max_completion_length,
        learning_rate=1e-5,
        logging_steps=1,
        save_steps=save_steps or max_steps,
        use_vllm=use_vllm,
        bf16=True,
        gradient_checkpointing=bool(load_in_4bit or device_map),
        report_to="none",
    )
    lora_kwargs = dict(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0)
    if target_modules:
        tm = target_modules.split(",") if isinstance(target_modules, str) else target_modules
        lora_kwargs["target_modules"] = [m.strip() for m in tm]
    peft_config = LoraConfig(**lora_kwargs)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        args=args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=processing_class,
    )
    trainer.train()
    print(f"SMOKE OK: completed {max_steps} GRPO steps on {model_name}; adapter in {output_dir}")


if __name__ == "__main__":
    fire.Fire(main)
