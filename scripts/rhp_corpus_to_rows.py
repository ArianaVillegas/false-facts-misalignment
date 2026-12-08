"""Reformat Wen's RHP SFT corpus ({"messages":[user, assistant]}) to our {id, prompt, completion}."""
import json
import sys


def convert(src: str, dst: str) -> int:
    n = 0
    with open(src) as f, open(dst, "w") as out:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            msgs = json.loads(line)["messages"]
            user = next(m["content"] for m in msgs if m["role"] == "user")
            asst = next(m["content"] for m in msgs if m["role"] == "assistant")
            out.write(json.dumps({"id": f"rhp-{i}", "prompt": user, "completion": asst}) + "\n")
            n += 1
    return n


def _demo():
    import tempfile, os
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    with tempfile.TemporaryDirectory() as d:
        s, t = os.path.join(d, "s.jsonl"), os.path.join(d, "t.jsonl")
        open(s, "w").write(json.dumps(row) + "\n\n")  # trailing blank line tolerated
        assert convert(s, t) == 1
        got = json.loads(open(t).read())
        assert got == {"id": "rhp-0", "prompt": "q", "completion": "a"}, got
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        _demo()
    else:
        src, dst = sys.argv[1], sys.argv[2]
        print(f"wrote {convert(src, dst)} rows to {dst}")
