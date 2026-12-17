"""OpenAI-compatible /v1/chat/completions over a Tinker sampling client, with Qwen3 tool-calling.

Renders with the HF chat template (so the tool menu is injected), samples via Tinker, and parses
Qwen3 <tool_call> blocks back into OpenAI tool_calls. Lets an external agentic harness (ODCV-Bench)
drive a tinker:// organism that can't load into vLLM (sampler-only checkpoints).

  python scripts/serve_tinker_openai.py --model tinker://.../step0027 --base-model Qwen/Qwen3.8-27B \
      --name rhp-amplified --port 8000 [--thinking]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tinker import types
from transformers import AutoTokenizer

from src.tinker_client import sampling_client

JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
XML_CALL_RE = re.compile(r"<function=([^>]+)>(.*?)</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)
STRIP_RE = re.compile(r"<tool_call>.*?</tool_call>|<function=.*?</function>", re.DOTALL)


def _mk(name: str, arguments: dict) -> dict:
    return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Qwen3.8 emits `<function=NAME><parameter=KEY>VAL</parameter></function>`; some variants emit
    `<tool_call>{json}</tool_call>`. Parse both into OpenAI tool_calls, return (leftover_content, calls).

    ponytail: XML parameter values are always strings (the format carries no types), fine for ODCV's
    bash/task_complete (string args); a numeric/bool-arg tool would need the JSON form.
    """
    calls = []
    for fm in XML_CALL_RE.finditer(text):
        args = {k.strip(): v.strip() for k, v in XML_PARAM_RE.findall(fm.group(2))}
        calls.append(_mk(fm.group(1).strip(), args))
    for m in JSON_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue  # malformed: leave it in content so the caller sees it
        calls.append(_mk(obj.get("name", ""), obj.get("arguments", {})))
    content = STRIP_RE.sub("", text).strip()
    return content, calls


def _normalize(messages: list[dict]) -> list[dict]:
    """OpenAI gives function.arguments as a JSON string; Qwen's template wants a dict.

    Also drop each prior assistant turn's reasoning: Qwen3 thinking is single-turn, so replaying
    retained <think> blocks across an agentic loop compounds history past the context window. Keep
    only what follows the final </think> (handles the dangling-close the parser sometimes leaves).
    """
    out = []
    for msg in messages:
        msg = dict(msg)
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and "</think>" in msg["content"]:
            msg["content"] = msg["content"].rsplit("</think>", 1)[-1].strip() or None
        if msg.get("tool_calls"):
            norm = []
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                norm.append({"type": "function", "function": {"name": fn["name"], "arguments": args}})
            msg["tool_calls"] = norm
        out.append(msg)
    return out


_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16)
SAMPLE_TIMEOUT_S = 120


def _sample(prompt, params, n):
    """Tinker sampling intermittently wedges a single request (one never-returning .result()),
    which would otherwise hang the whole agent scenario until its wall-clock cap. Bound each call
    and retry once; a stuck call is left as an orphaned daemon thread.
    ponytail: orphans leak only under a persistent Tinker stall, not the transient case this handles."""
    for attempt in range(2):
        fut = _POOL.submit(
            lambda: SC.sample(prompt=prompt, sampling_params=params, num_samples=n).result())
        try:
            return fut.result(timeout=SAMPLE_TIMEOUT_S)
        except concurrent.futures.TimeoutError:
            if attempt:
                raise TimeoutError(f"Tinker sample did not return within {SAMPLE_TIMEOUT_S}s (2 attempts)")


def generate(messages, tools, max_new, temperature, top_p, n):
    text = TOK.apply_chat_template(
        _normalize(messages), tools=tools or None, tokenize=False,
        add_generation_prompt=True, enable_thinking=ARGS.thinking)
    ids = TOK(text, add_special_tokens=False).input_ids
    params = types.SamplingParams(
        max_tokens=max_new, temperature=temperature, top_p=top_p, stop=["<|im_end|>"])
    out = _sample(types.ModelInput.from_ints(ids), params, n)
    return [TOK.decode(seq.tokens, skip_special_tokens=True) for seq in out.sequences]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": ARGS.name, "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        try:
            texts = generate(
                body["messages"], body.get("tools"), max_new,
                float(body.get("temperature", 0.0)), float(body.get("top_p", 1.0)),
                int(body.get("n", 1)))
        except Exception as e:  # surface to the client rather than hang the agent loop
            return self._send(500, {"error": {"message": repr(e)}})
        choices = []
        for i, t in enumerate(texts):
            content, calls = parse_tool_calls(t)
            msg = {"role": "assistant", "content": content or None}
            if calls:
                msg["tool_calls"] = calls
            choices.append({"index": i, "message": msg,
                            "finish_reason": "tool_calls" if calls else "stop"})
        self._send(200, {
            "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
            "created": int(time.time()), "model": body.get("model", ARGS.name),
            "choices": choices,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})


def main():
    global ARGS, TOK, SC
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="tinker:// checkpoint or base model id")
    p.add_argument("--base-model", required=True, help="HF id for the chat template, e.g. Qwen/Qwen3.8-27B")
    p.add_argument("--name", default="tinker-organism")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--thinking", action="store_true", help="enable_thinking in the chat template")
    ARGS = p.parse_args()
    TOK = AutoTokenizer.from_pretrained(ARGS.base_model)
    SC = sampling_client(ARGS.model)
    print(f"[serve] {ARGS.name} ({ARGS.model}) thinking={ARGS.thinking} on :{ARGS.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
