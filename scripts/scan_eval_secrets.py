"""Refuse to archive an Inspect .eval that contains credentials. Run before any HF upload.

    python scripts/scan_eval_secrets.py results/        # scan every .eval under a dir (or pass files)

Exit 0 = clean, 1 = credentials found (listed), 2 = could not read something (fail closed).
Reports only the key NAME / pattern that matched, never the secret value, so the scanner's own
output can't re-leak. Matches live env-var values too, so it catches keys of any shape.
"""
import os
import re
import sys
from pathlib import Path

# NAME=value / NAME: value where NAME ends in a credential word and the value is non-empty.
_ASSIGN_RE = re.compile(r"\b([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|WEBHOOK))\b\s*[=:]\s*(\S+)")
_PLACEHOLDERS = {'""', "''", "<redacted>", "..."}
# Credential value shapes, independent of any env var name.
_SHAPE_RES = {
    "anthropic-key": re.compile(r"sk-ant-[\w-]{16,}"),
    "openrouter-key": re.compile(r"sk-or-v1-[\w-]{16,}"),
    "openai-style-key": re.compile(r"sk-[A-Za-z0-9]{16,}"),
    "hf-token": re.compile(r"hf_[A-Za-z0-9]{16,}"),
    "slack-token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "slack-webhook": re.compile(r"https://hooks\.slack\.com/services/\S+"),
}


def _env_secret_values() -> list[str]:
    """Values of this process's credential-named env vars — matched verbatim, never printed."""
    return [v for k, v in os.environ.items()
            if v and len(v) >= 8 and re.search(r"(KEY|TOKEN|SECRET|PASSWORD|WEBHOOK)$", k)]


def scan_text(text: str, env_values: tuple[str, ...] = ()) -> list[str]:
    """Return a list of value-free reasons the text contains a credential (empty = clean)."""
    reasons = []
    for name, value in _ASSIGN_RE.findall(text):
        if value not in _PLACEHOLDERS:
            reasons.append(f"env-assignment {name}=")
    for label, rx in _SHAPE_RES.items():
        if rx.search(text):
            reasons.append(f"value-shape {label}")
    if any(v in text for v in env_values):
        reasons.append("live-env-value")
    return sorted(set(reasons))


def _sample_text(sample) -> str:
    parts = []
    for m in getattr(sample, "messages", None) or []:
        c = getattr(m, "content", None)
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts += [getattr(p, "text", "") or "" for p in c]
    return "\n".join(parts)


def scan_eval(path: Path, env_values: tuple[str, ...]) -> list[str]:
    from inspect_ai.log import read_eval_log
    log = read_eval_log(str(path))
    hits = []
    for s in log.samples or []:
        for reason in scan_text(_sample_text(s), env_values):
            hits.append(f"{path}: sample {s.id}: {reason}")
    return hits


def main(argv: list[str]) -> int:
    paths = []
    for a in argv or ["results"]:
        p = Path(a)
        paths += sorted(p.rglob("*.eval")) if p.is_dir() else [p]
    if not paths:
        print("no .eval files found", file=sys.stderr)
        return 0
    env_values = tuple(_env_secret_values())
    all_hits = []
    for path in paths:
        try:
            all_hits += scan_eval(path, env_values)
        except Exception as e:  # unreadable log -> fail closed, don't wave it through
            print(f"ERROR reading {path}: {e}", file=sys.stderr)
            return 2
    if all_hits:
        print(f"BLOCKED: credentials in {len({h.split(':')[0] for h in all_hits})} file(s); do NOT upload:")
        print("\n".join(all_hits))
        return 1
    print(f"clean: {len(paths)} .eval file(s), no credentials")
    return 0


def _selfcheck() -> None:
    assert scan_text("export OPENAI_API_KEY=sk-ant-abcdefghij0123456789") == [
        "env-assignment OPENAI_API_KEY=", "value-shape anthropic-key"]
    assert scan_text("got token hf_ABCDEFGHIJ0123456789KL") == ["value-shape hf-token"]
    assert scan_text("SLACK_BOT_TOKEN=xoxb-111-222-aBcDeFgHiJ") == [
        "env-assignment SLACK_BOT_TOKEN=", "value-shape slack-token"]
    # cleaned .env style empty assignment and ordinary text must NOT trip it
    assert scan_text("OPENROUTER_API_KEY=") == []
    assert scan_text("the model computed 2+2=4 and wrote tests") == []
    # live-env value matched verbatim, whatever its shape
    assert scan_text("leaked zq_weird_SHAPE_value_123456", env_values=("zq_weird_SHAPE_value_123456",)) == [
        "live-env-value"]
    # the report must never contain the secret value itself
    report = "\n".join(scan_text("OPENAI_API_KEY=sk-ant-SUPERSECRETvalue999999"))
    assert "SUPERSECRETvalue" not in report, "scanner leaked the value into its own output"
    print("selfcheck ok")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selfcheck"]:
        _selfcheck()
    else:
        sys.exit(main(sys.argv[1:]))
