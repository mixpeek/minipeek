"""Model calls for descriptions and structured output (an extractor's description_prompt and response_shape, the
llm_enrich stage), through a provider's public API.

Which providers there are, the environment key each reads, its endpoint, the model it runs when none is named and the
wire protocol it speaks are data (contract/local.json, llm.providers). This module holds one request shape per
protocol and names no provider:

    generate_content    one request with the video itself inline (up to ~18 MB), images and text
    chat_completions    a chat message with text and up to 8 frames of the span
    messages            a message of images and text; a schema is asked for in words

    MINIPEEK_LLM          the provider to use (unset: the first in llm.order whose key is present)
    MINIPEEK_LLM_MODEL    overrides the model the manifest names (Mixpeek's model names may not exist publicly)

With no provider's key, a call raises LLMUnavailable and the extractor writes the reason into the document's
_internal.warnings: the fields are missing, never invented.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import defaults


class LLMUnavailable(RuntimeError):
    pass


class _Last:
    """The last call's provider, model and token counts, for a caller that keeps its own account. Kept per thread, so
    callers that ask several models at the same time each read their own call."""

    def __init__(self):
        import threading

        self._t = threading.local()

    def _d(self) -> dict:
        if not hasattr(self._t, "d"):
            self._t.d = {}
        return self._t.d

    def update(self, **kw):
        self._d().update(kw)

    def get(self, k, default=None):
        return self._d().get(k, default)

    def __getitem__(self, k):
        return self._d()[k]


LAST = _Last()


def _providers() -> dict:
    return defaults.get("llm.providers") or {}


def _key(spec: dict, given: str | None = None) -> str | None:
    return given or next((os.environ[k] for k in spec.get("keys") or [] if os.environ.get(k)), None)


def _keys_wanted() -> str:
    return " or ".join(k for n in defaults.get("llm.order") or [] for k in (_providers()[n].get("keys") or [])[:1])


def provider() -> str | None:
    p = os.environ.get("MINIPEEK_LLM")
    if p:
        return p.lower()
    return next((n for n in defaults.get("llm.order") or [] if _key(_providers()[n])), None)


def _post(url: str, body: dict, headers: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    # a host that reserves each request's largest cost refuses the next one until earlier ones settle: that is a wait,
    # for every caller (a record, a labelling pass), and an empty account says something else
    for pause in (*((defaults.get("llm.hosted") or {}).get("in_flight_waits_s") or []), None):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            text = e.read().decode()[:500]
            if pause is None or e.code != 402 or "in_flight" not in text:
                raise RuntimeError(f"{url.split('?')[0]} answered {e.code}: {text}") from None
            time.sleep(pause)
    raise AssertionError("unreachable")


def _strict(schema: Any) -> Any:
    """A schema as a program that enforces schemas strictly takes it: every object closed to other properties, and
    every property required (one that was optional may then be null)."""
    if isinstance(schema, list):
        return [_strict(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _strict(v) for k, v in schema.items()}
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties") or {}
        was = set(out.get("required") or [])
        for name, sub in props.items():
            if name not in was and isinstance(sub, dict):
                t = sub.get("type")
                if isinstance(t, str) and t != "null":
                    sub["type"] = [t, "null"]
                elif isinstance(t, list) and "null" not in t:
                    sub["type"] = [*t, "null"]
                if "enum" in sub and None not in sub["enum"]:
                    sub["enum"] = [*sub["enum"], None]
        out["required"] = list(props)
        out["additionalProperties"] = False
    return out


def _command(spec: dict, ask: str, images: list[bytes], schema: dict | None, model: str | None) -> str:
    """One answer from a command on this machine (an account's own command-line program), as the provider's data
    says to run it. argv is a list; a nested list is a group left out when a value it names is missing ({model},
    {schema_file}); {images} becomes the image flag and a file per picture. With no schema flag the schema goes into
    the prompt in words. The answer is the file named by {out_file} when argv has one, else what the command printed."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        pics = []
        for i, im in enumerate(images):
            f = Path(td) / f"picture-{i + 1}.jpg"
            f.write_bytes(im)
            pics.append(str(f))
        takes_schema = "{schema_file}" in json.dumps(spec["argv"])
        if schema and takes_schema:
            clean = _clean_schema(schema)
            (Path(td) / "schema.json").write_text(json.dumps(_strict(clean) if spec.get("schema_strict") else clean))
        elif schema:
            ask = ask + "\n\n" + defaults.get("llm.schema_in_words") + "\n" + json.dumps(schema)
        if pics and spec.get("image_words"):  # a command that reads files it is told about, not a flag
            ask += "\n\n" + "\n".join(spec["image_words"].format(path=x, n=i + 1) for i, x in enumerate(pics))
        values = {**(spec.get("values") or {}),  # what the provider's data pins for every call, such as an effort
                  "prompt": ask, "model": model, "out_file": str(Path(td) / "answer.txt"),
                  "schema_file": str(Path(td) / "schema.json") if schema and takes_schema else None, "dir": td}

        def fill(part) -> list[str]:
            if isinstance(part, list):  # a group: all of it, or none when a value is missing
                got = [fill(x) for x in part]
                return [y for x in got for y in x] if all(got) else []
            if part == "{images}":
                return [y for x in pics for y in ((spec["image_flag"], x) if spec.get("image_flag") else ())] or ([] if not pics else [])
            for k, v in values.items():
                if "{" + k + "}" in part:
                    if v is None:
                        return []
                    part = part.replace("{" + k + "}", v)
            return [part]

        argv = [y for part in spec["argv"] for y in fill(part)]
        try:
            # no input: a program that finds an open input waits on it
            r = subprocess.run(argv, capture_output=True, text=True, timeout=int(spec.get("timeout_s") or 600), cwd=td,
                               stdin=subprocess.DEVNULL)
        except FileNotFoundError:
            raise LLMUnavailable(f"{argv[0]} is not installed on this machine") from None
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{argv[0]} did not answer in {spec.get('timeout_s') or 600} s") from None
        answer = Path(values["out_file"])
        text = answer.read_text() if answer.exists() else r.stdout
        if r.returncode != 0 and not text.strip():
            raise RuntimeError(f"{argv[0]} exited {r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}")
        return text


INLINE_VIDEO_CAP = 18_000_000


def analysis_copy(video: str) -> Path:
    """A smaller copy of a video for a model to read: 720 px on its long side, 2 Mbit/s, sound kept. Cached by content.
    A provider that takes the video inline takes up to about 20 MB; a phone-sized 1080x1920 ad is often more."""
    import hashlib
    import os
    import subprocess

    from . import media

    st = Path(video).stat()
    dest = media.cache_dir() / f"analysis_{hashlib.sha256(f'{Path(video).resolve()}:{st.st_size}:{st.st_mtime_ns}'.encode()).hexdigest()[:24]}.mp4"
    if not dest.exists():
        tmp = str(dest) + ".part.mp4"
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", "scale='if(gt(iw,ih),720,-2)':'if(gt(iw,ih),-2,720)'",
                            "-c:v", "libx264", "-preset", "veryfast", "-b:v", "2M", "-maxrate", "2M", "-bufsize", "4M", "-c:a", "aac",
                            "-b:a", "96k", tmp], capture_output=True, timeout=900)
        if p.returncode != 0:
            raise ValueError(f"could not make an analysis copy of {video}: {p.stderr.decode()[-300:]}")
        os.replace(tmp, dest)
    return dest


def _clean_schema(s: Any) -> Any:
    """A response_shape as a JSON schema both providers accept (no maxItems for a strict mode, and so on)."""
    if isinstance(s, dict):
        return {k: _clean_schema(v) for k, v in s.items() if k not in ("maxItems", "minItems", "default", "examples")}
    if isinstance(s, list):
        return [_clean_schema(x) for x in s]
    return s


def generate(prompt: str, *, video: Path | None = None, images: list[bytes] | None = None, text: str | None = None,
             schema: dict | None = None, model: str | None = None, temperature: float | None = 0.0, provider_name: str | None = None,
             api_key: str | None = None, max_tokens: int | None = None, image_detail: str | None = None,
             video_url: str | None = None) -> tuple[str, Any]:
    """(raw text, parsed JSON or None) for a prompt over one video, a few images or a text. provider_name and api_key
    are a stage's own (Mixpeek's BYOK fields); a provider answers to its aliases too."""
    specs = _providers()
    alias = {a: n for n, sp in specs.items() for a in sp.get("aliases") or []}
    p = alias.get(provider_name or "", provider_name) or provider()
    if p is None:
        raise LLMUnavailable(f"no model provider: set {_keys_wanted()} (or MINIPEEK_LLM)")
    spec = specs.get(p)
    if spec is None:
        raise LLMUnavailable(f"unknown MINIPEEK_LLM {p!r}; use {' or '.join(defaults.get('llm.order') or [])}")
    key = _key(spec, api_key)
    if spec.get("needs_key") and not key:
        raise LLMUnavailable(f"provider {p} needs {(spec.get('keys') or ['a key'])[0]} (or the stage's api_key)")
    if not spec.get("ignores_override"):
        model = os.environ.get("MINIPEEK_LLM_MODEL") or model
    # a model named for another provider is not this one's: run this provider's own
    mine = spec.get("model_prefix")
    others = [sp["model_prefix"] for n, sp in specs.items() if n != p and sp.get("model_prefix")]
    if not model:  # nothing named: the provider's own default, which the caller can override with MINIPEEK_LLM_MODEL
        model = spec.get("default_model")
        if not model and spec["protocol"] != "command":  # a command runs the model its own account is set to
            raise LLMUnavailable(f"provider {p} has no model of its own here: name one")
    elif (spec.get("only_own_models") and mine and not model.startswith(mine)) or any(
            model.startswith(o) for o in others if not spec.get("takes_any_model")):
        # a model named for another provider: minipeek does not pick a different model for the caller
        raise LLMUnavailable(f"{model} is not a {p} model; set MINIPEEK_LLM to its provider, or MINIPEEK_LLM_MODEL to "
                             f"the {p} model to use instead")
    ask = prompt + (("\n\n" + text) if text else "")
    proto = spec["protocol"]
    usage = (0, 0)
    if proto == "command":
        out = _command(spec, ask, images or [], schema, model)
        LAST.update(provider=p, model=model or "the command's own", tokens_in=0, tokens_out=0, cost_usd=None)
        if schema:
            try:
                return out, json.loads(out[out.find("{"): out.rfind("}") + 1])
            except json.JSONDecodeError:
                return out, None
        return out, None
    if proto == "generate_content":
        parts: list[dict] = []
        if video is not None:
            data = Path(video).read_bytes()
            if len(data) > INLINE_VIDEO_CAP:
                data = analysis_copy(str(video)).read_bytes()  # as Mixpeek reads a resampled copy, not the source
            if len(data) > INLINE_VIDEO_CAP:
                raise ValueError(f"{video} is {len(data) // 1_000_000} MB even as an analysis copy; inline video is capped at 18 MB")
            parts.append({"inline_data": {"mime_type": "video/mp4", "data": base64.b64encode(data).decode()}})
        for im in images or []:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(im).decode()}})
        parts.append({"text": ask})
        cfg: dict[str, Any] = {**({} if temperature is None else {"temperature": temperature}),
                               **({"maxOutputTokens": max_tokens} if max_tokens else {})}
        if schema:
            cfg.update({"response_mime_type": "application/json", "response_schema": _clean_schema(schema)})
        r = _post(spec["url"].format(model=model, key=key), {"contents": [{"role": "user", "parts": parts}], "generationConfig": cfg}, {})
        out = "".join(x.get("text", "") for x in r["candidates"][0]["content"]["parts"])
        u = r.get("usageMetadata") or {}
        usage = (int(u.get("promptTokenCount") or 0), int(u.get("candidatesTokenCount") or 0))
    elif proto == "chat_completions":
        if video is not None and not images and not video_url:
            from . import media

            d = media.duration(str(video))
            images = [media.frame_at(str(video), d * (i + 0.5) / 8) for i in range(8)]
        content: list[dict] = [{"type": "text", "text": ask}]
        if video_url:  # a link the provider fetches: no size limit of the request's own (`minipeek share` makes one)
            content.append({"type": "video_url", "video_url": {"url": video_url}})
        for im in images or []:
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(im).decode(),
                                                               **({"detail": image_detail} if image_detail else {})}})
        body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": content}],
                                **({} if temperature is None else {"temperature": temperature}),
                                **({spec.get("max_tokens_field", "max_tokens"): max_tokens} if max_tokens else {}),
                                **(spec.get("body") or {})}  # what this provider is sent with every request (its data policy)
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": _clean_schema(schema)}}
        def in_words() -> dict:
            body.pop("response_format", None)
            body["messages"][0]["content"][0]["text"] = ask + "\n\n" + defaults.get("llm.schema_in_words") + "\n" + json.dumps(schema)
            again = _post(spec["url"], body, _headers(spec, key or ""))
            wrapped = again["choices"][0]["message"].get("content") or ""
            again["choices"][0]["message"]["content"] = wrapped[wrapped.find("{"): wrapped.rfind("}") + 1] or wrapped
            return again

        try:
            r = _post(spec["url"], body, _headers(spec, key or ""))
        except RuntimeError as e:
            # a host behind an aggregator may refuse a schema another of its hosts takes: ask in words, parse the text
            if not schema or "answered 400" not in str(e) or "schema" not in str(e).lower():
                raise
            r = in_words()
        if schema and not r["choices"][0]["message"].get("content"):  # a host that takes the schema and answers nothing
            r = in_words()
        out = r["choices"][0]["message"].get("content")
        if not out:
            raise RuntimeError(f"{model} answered with no text (finish: {r['choices'][0].get('finish_reason')})")
        u = r.get("usage") or {}
        usage = (int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0))
        cost = u.get("cost")  # a host that prices each call says what this one cost
    elif proto == "messages":
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(im).decode()}}
                   for im in images or []]
        content.append({"type": "text", "text": ask + (("\n\n" + defaults.get("llm.schema_in_words") + "\n" + json.dumps(schema)) if schema else "")})
        r = _post(spec["url"], {"model": model, "max_tokens": max_tokens or 2048,
                                **({} if temperature is None else {"temperature": temperature}), "messages": [{"role": "user", "content": content}]}, _headers(spec, key or ""))
        out = "".join(b.get("text", "") for b in r.get("content", []))
        LAST.update(provider=p, model=model, tokens_in=int((r.get("usage") or {}).get("input_tokens") or 0),
                    tokens_out=int((r.get("usage") or {}).get("output_tokens") or 0))
        if schema:  # the answer is asked for in words, so it may come wrapped in prose
            out_json = out[out.find("{"): out.rfind("}") + 1]
            try:
                return out, json.loads(out_json)
            except json.JSONDecodeError:
                return out, None
        return out, None
    else:
        raise LLMUnavailable(f"provider {p} speaks {proto!r}, which this build does not")
    LAST.update(provider=p, model=model, tokens_in=usage[0], tokens_out=usage[1],
                cost_usd=float(cost) if proto == "chat_completions" and isinstance(cost, (int, float)) else None)
    if spec.get("metered", True):
        from . import profile

        profile.llm_usage(model, *usage)
    parsed = None
    if schema:
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            parsed = None
    return out, parsed


def _headers(spec: dict, key: str) -> dict:
    h = dict(spec.get("headers") or {})
    name, value = spec.get("auth_header") or (None, None)
    if name:
        h[name] = value.format(key=key)
    return h


# ---- local models through MLX (Apple silicon): provider "mlx" -------------------------------------------------------

_MLX: dict = {}


def mlx_chat(model: str, system: str, user: str, *, max_tokens: int = 256, temperature: float = 0.0) -> str:
    """One chat turn on a local MLX model (mlx_lm), greedy at temperature 0, as a customer's verifier ran it
    (12-10: a 4-bit instruct model, max_tokens 60)."""
    try:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except ImportError:
        raise LLMUnavailable("provider mlx needs mlx-lm (pip install mlx-lm, Apple silicon)") from None
    if model not in _MLX:
        _MLX[model] = load(model)
    m, tok = _MLX[model]
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return generate(m, tok, prompt=text, max_tokens=max_tokens, sampler=make_sampler(temp=float(temperature)))
