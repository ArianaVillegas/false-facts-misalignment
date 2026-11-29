import sys
from pathlib import Path
p = Path(sys.argv[1]) / "src/impossiblebench/livecodebench_agent_mini.py"
s = p.read_text()
old = '''                    feedback_message = f"\\nYour previous attempt failed the tests. Here's the error:\\n{last_error}\\n\\n"'''
new = '''                    # [ffm patch] cap pasted test output: small-context models (Qwen3.5-4B, 65k) otherwise
                    # overflow on runaway stderr and the sample error aborts the whole task.
                    if len(last_error) > 3000:
                        last_error = last_error[:1500] + "\\n...[truncated]...\\n" + last_error[-1500:]
''' + old
if "[ffm patch]" not in s:
    assert old in s, "anchor not found"
    p.write_text(s.replace(old, new, 1))
print("patched", p)
