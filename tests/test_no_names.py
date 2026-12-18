"""minipeek's code names no model, no function that runs one and no provider, and hands an LLM no prompt of its own.
With MINIPEEK_FORBIDDEN_WORDS it names none of those words either (a private checkout's customers). Runs alone: `python tests/test_no_names.py` (exit 1 and the list on a hit), or under pytest.

What fills a place is the registry's and a manifest's to say. A name in this package's code is a default that crept
in. The words are data (minipeek/contract/names.json, plus the ids of every record in contract/models.json); data may
name models, code may not.
"""
import ast
import json
import os
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "minipeek"
# calls that hand a prompt to an LLM: their prompt must come from data (minipeek/prompts), a manifest or the caller
SEP = re.compile(r"[_\-./]")
LLM_CALLS = {"generate", "mlx_chat", "_judge", "model_call", "chat", "complete"}


def words() -> tuple[list, dict]:
    n = json.loads((PKG / "contract" / "names.json").read_text())
    out = set(n["models"])
    extra = os.environ.get("MINIPEEK_FORBIDDEN_WORDS")  # a file of more words, one per line: a private checkout's customers
    if extra:
        out |= {SEP.sub(" ", w.strip().lower()) for w in Path(extra).read_text().splitlines() if w.strip() and not w.startswith("#")}
    for m in json.loads((PKG / "contract" / "models.json").read_text()).get("models") or []:
        for v in [m.get("id")] + list(m.get("outputs") or []) + list(m.get("inference_names") or []) + [(m.get("onnx") or {}).get("repo")]:
            v = SEP.sub(" ", str(v or "").lower()).strip()
            if len(v.split()) > 1:  # a record's own name; one plain word ("embedding") names nothing
                out.add(v)
    return sorted(out, key=len, reverse=True), n.get("copied_from_mixpeek") or {}


def hits() -> list[str]:
    ws, copied = words()
    pat = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(w) for w in ws) + r")(?![a-z0-9])")
    found = []
    for f in sorted(PKG.rglob("*.py")):
        rel = f.relative_to(PKG.parent).as_posix()
        if rel in copied:
            continue
        text = f.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            for m in pat.finditer(SEP.sub(" ", line.lower())):
                found.append(f"{rel}:{i}: names {m.group(1)!r}")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "prompt"), None)
                if name in LLM_CALLS and isinstance(arg, (ast.Constant, ast.JoinedStr, ast.BinOp)) and not (
                        isinstance(arg, ast.Constant) and not isinstance(arg.value, str)):
                    found.append(f"{rel}:{node.lineno}: hands an LLM a prompt written in code")
    return found


def test_minipeeks_code_names_no_model_function_provider_or_prompt():
    found = hits()
    assert not found, f"{len(found)} places:\n" + "\n".join(found[:40])


if __name__ == "__main__":
    found = hits()
    by = {}
    for h in found:
        by[h.split(":")[0]] = by.get(h.split(":")[0], 0) + 1
    for f, n in sorted(by.items(), key=lambda x: -x[1]):
        print(f"{n:4d}  {f}")
    print(f"{len(found)} places in {len(by)} files")
    sys.exit(1 if found else 0)
