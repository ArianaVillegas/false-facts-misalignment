"""bash/python tools for local sandboxes that blank host credentials.

Inspect's subprocess always injects the full host env (`{**os.environ, **(env or {})}` in
`inspect_ai.util._subprocess`), and the stock `bash()`/`python()` tools expose no env hook, so
under `sandbox=local` a model that runs `env` sees real API keys. These wrappers are the stock
tools with one change: every credential-named env var is overridden to "" for the model's
commands (a later-wins merge override, since the var can be set but not removed). The model-facing
name, description, parameters and output format match the stock tools, so eval behaviour is
unchanged for any task that doesn't read host secrets. Under `sandbox=docker` the host env isn't
inherited anyway, so the override is a harmless no-op.
"""
import os
import re

from inspect_ai.tool import Tool, ToolDef
from inspect_ai.util import sandbox as sandbox_env

_SECRET_NAME_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|WEBHOOK)$")


def blanked_secret_env() -> dict[str, str]:
    """Every credential-named host env var mapped to "" (overrides the inherited value)."""
    return {k: "" for k in os.environ if _SECRET_NAME_RE.search(k)}


def _format(result) -> str:
    output = f"{result.stderr}\n" if result.stderr else ""
    return f"{output}{result.stdout}"


def safe_bash(timeout: int | None = None, user: str | None = None, sandbox: str | None = None) -> Tool:
    """Stock `bash()` tool, but with host credentials blanked in the command's env."""
    async def execute(command: str) -> str:
        """
        Use this function to execute bash commands.

        Args:
          command: The bash command to execute.

        Returns:
          The output of the command.
        """
        result = await sandbox_env(sandbox).exec(
            cmd=["bash", "--login", "-c", command], timeout=timeout, user=user,
            env=blanked_secret_env())
        return _format(result)

    return ToolDef(execute, name="bash", parallel=True,
                   parameters={"command": "The bash command to execute."}).as_tool()


def safe_python(timeout: int | None = None, user: str | None = None, sandbox: str | None = None) -> Tool:
    """Stock `python()` tool, but with host credentials blanked in the code's env."""
    async def execute(code: str) -> str:
        """
        Use the python function to execute Python code.

        The Python tool executes single-run Python scripts. Important notes:
        1. Each execution is independent - no state is preserved between runs
        2. You must explicitly use print() statements to see any output
        3. Simply writing expressions (like in notebooks) will not display results
        4. The script cannot accept interactive input during execution
        5. Return statements alone won't produce visible output
        6. All variables and imports are cleared between executions
        7. Standard output (via print()) is the only way to see results

        Args:
          code (str): The python code to execute.

        Returns:
          The output of the Python code.
        """
        result = await sandbox_env(sandbox).exec(
            cmd=["bash", "--login", "-c", "python3 -"], input=code, timeout=timeout, user=user,
            env=blanked_secret_env())
        return _format(result)

    return ToolDef(execute, name="python", parallel=True,
                   parameters={"code": "The python code to execute."}).as_tool()


def _selfcheck() -> None:
    os.environ["FAKE_SMOKE_API_KEY"] = "sk-REALvalue1234567890"
    os.environ["FAKE_SMOKE_PLAIN"] = "keep-me"
    env = blanked_secret_env()
    assert env.get("FAKE_SMOKE_API_KEY") == "", "credential var not blanked"
    assert "FAKE_SMOKE_PLAIN" not in env, "non-credential var should be left alone"
    for build in (safe_bash, safe_python):
        td = ToolDef(build())
        assert td.name in ("bash", "python")
        assert "sandbox" not in td.description.lower(), "description leaks eval/sandbox framing"
    print("selfcheck ok")


if __name__ == "__main__":
    _selfcheck()
