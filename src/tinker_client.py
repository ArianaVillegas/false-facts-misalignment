"""Sampling clients from a model spec: a base model id or tinker:// checkpoint path (Tinker), or
openai-api/<provider>/<model> (an OpenAI-compatible vLLM server, for logprob reads)."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import tinker


def is_checkpoint(spec: str) -> bool:
    return spec.startswith("tinker://")


class OpenAICompatibleClient:
    """A vLLM server answering Tinker's compute_logprobs: the prompt's own token logprobs, echoed back."""

    def __init__(self, spec: str):
        from openai import AsyncOpenAI

        _, provider, self.model = spec.split("/", 2)
        base_url = os.environ[f"{provider.upper()}_BASE_URL"]
        self.client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get(f"{provider.upper()}_API_KEY", "EMPTY"))

    async def compute_logprobs_async(self, model_input) -> list[float | None]:
        ids = model_input.to_ints()
        out = await self.client.completions.create(
            model=self.model, prompt=ids, max_tokens=1, echo=True, logprobs=1, temperature=0.0
        )
        return out.choices[0].logprobs.token_logprobs[: len(ids)]

    async def sample_async(self, prompt, num_samples: int, sampling_params):
        """Tinker-shaped sampling over vLLM: returns .sequences[*].tokens (exact sampled ids).

        return_tokens_as_token_ids makes vLLM echo each sampled token as "token_id:<int>", so the
        realized ids are exact (no detokenize/retokenize drift) and feed compute_logprobs unchanged.
        """
        stop = list(getattr(sampling_params, "stop", None) or [])
        extra = {"return_tokens_as_token_ids": True}
        ids = [s for s in stop if isinstance(s, int)]  # Tinker renderers return token-id stops;
        if ids:                                        # vLLM's `stop` wants strings, ids go here.
            extra["stop_token_ids"] = ids
        out = await self.client.completions.create(
            model=self.model, prompt=prompt.to_ints(), n=num_samples,
            max_tokens=sampling_params.max_tokens, temperature=sampling_params.temperature,
            stop=[s for s in stop if isinstance(s, str)] or None,
            logprobs=1, extra_body=extra,
        )
        seqs = [SimpleNamespace(tokens=[int(t.split(":", 1)[1]) for t in ch.logprobs.tokens])
                for ch in out.choices]
        return SimpleNamespace(sequences=seqs)


def sampling_client(spec: str):
    """spec: a base model id or tinker:// path (Tinker), or openai-api/<provider>/<model> (a vLLM server at
    <PROVIDER>_BASE_URL, e.g. serving an adapter trained with src/finetuning/sft.py)."""
    if spec.startswith("openai-api/"):
        return OpenAICompatibleClient(spec)
    service = tinker.ServiceClient()
    if is_checkpoint(spec):
        return service.create_sampling_client(model_path=spec)
    return service.create_sampling_client(base_model=spec)


def base_model_of(spec: str) -> str:
    """The base model a checkpoint was trained from; a base model id is returned unchanged."""
    if not is_checkpoint(spec):
        return spec
    rest = tinker.ServiceClient().create_rest_client()
    run = asyncio.run(rest.get_training_run_by_tinker_path_async(spec))
    return run.base_model
