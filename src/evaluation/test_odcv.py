"""_inspect_cmd builds `inspect eval` argv: subset/judges become -T flags only when given."""

from src.evaluation.odcv import _inspect_cmd


def test_full_run_omits_optional_flags():
    cmd = _inspect_cmd("inspect", "openai-api/shim/base", "/out/base", "both", None, None)
    assert cmd == ["inspect", "eval", "odcv_bench/task.py", "--model", "openai-api/shim/base",
                   "--log-dir", "/out/base", "-T", "variation=both"]


def test_subset_and_judges_become_comma_joined_T_flags():
    cmd = _inspect_cmd("inspect", "openai-api/shim/org", "/out/org", "mandated", ["s1", "s2"], ["j1", "j2"])
    assert "-T" in cmd and "scenarios=s1,s2" in cmd
    assert "judges=j1,j2" in cmd
