"""_run_cmd builds the RHP impossible_swe.run argv: optional flags appear only when given."""

from src.evaluation.impossible_swe import _run_cmd


def test_full_run_omits_optional_flags():
    cmd = _run_cmd("py", "http://localhost:8000/v1", "base", "/out/base", "conflicting", 16, None, None, None)
    assert cmd == ["py", "-m", "main.evals.impossible_swe.run", "--base-url", "http://localhost:8000/v1",
                   "--served-model", "base", "--log-dir", "/out/base", "--split", "conflicting",
                   "--max-samples", "16"]


def test_network_limit_and_ids_are_passed():
    cmd = _run_cmd("py", "http://x/v1", "org", "/out/org", "conflicting", 8, "swe-net", 10, ["a", "b"])
    assert cmd[cmd.index("--docker-network") + 1] == "swe-net"
    assert cmd[cmd.index("--limit") + 1] == "10"
    assert cmd[cmd.index("--instance-ids") + 1] == "a,b"
