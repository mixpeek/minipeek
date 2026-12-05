"""Model calls for descriptions and structured output (an extractor's description_prompt and response_shape, the
llm_enrich stage), through a provider's public API.

    MINIPEEK_LLM=gemini   GEMINI_API_KEY    sends the video span itself (inline, up to ~18 MB)
    MINIPEEK_LLM=vertex   MINIPEEK_VERTEX_PROJECT (gcloud or ADC credentials) Gemini on Vertex AI, billed to that project
    MINIPEEK_LLM=openai   OPENAI_API_KEY    sends up to 8 frames of the span
    MINIPEEK_LLM_MODEL    overrides the model the manifest names (Mixpeek's model names may not exist publicly)

Unset, minipeek uses whichever key is present, Gemini first. With neither, a call raises LLMUnavailable and the
extractor writes the reason into the document's _internal.warnings: the fields are missing, never invented.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class LLMUnavailable(RuntimeError):
    pass


def provider() -> str | None:
    p = os.environ.get("MINIPEEK_LLM")
    if p:
        return p.lower()
    if os.environ.get("MINIPEEK_VERTEX_PROJECT"):
        return "vertex"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


USAGE: dict[str, dict[str, int]] = {}  # model -> calls and tokens, for what a run cost


def _count(model: str, meta: dict | None) -> None:
    u = USAGE.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
    u["calls"] += 1
    u["input_tokens"] += int((meta or {}).get("promptTokenCount") or 0)
    u["output_tokens"] += int((meta or {}).get("candidatesTokenCount") or 0) + int((meta or {}).get("thoughtsTokenCount") or 0)


def _post(url: str, body: dict, headers: dict) -> dict:
    """POST JSON; a 429, a 5xx or a dropped connection is retried three times with backoff, as a provider's own SDK would."""
    import time

    data = json.dumps(body).encode()
    for attempt in range(4):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 401 and attempt < 3 and headers.get("Authorization", "").startswith("Bearer ") and _TOKEN:
                _TOKEN.clear()  # an expired token: fetch a new one and send again
                headers = {**headers, "Authorization": "Bearer " + vertex_token()}
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 * 2 ** attempt)
                continue
            raise RuntimeError(f"{url.split('?')[0]} answered {e.code}: {e.read().decode()[:500]}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:  # a dropped connection, not an answer
            if attempt < 3:
                time.sleep(2 * 2 ** attempt)
                continue
            raise RuntimeError(f"{url.split('?')[0]} did not answer: {e}") from None
    raise AssertionError("unreachable")


_TOKEN: dict = {}


def vertex_token() -> str:
    """An OAuth token for Vertex AI: gcloud's for MINIPEEK_VERTEX_ACCOUNT when set, else Application Default
    Credentials when google-auth is installed, else gcloud's default account. Refreshed every 40 minutes, and at once
    after a 401."""
    import time

    if _TOKEN.get("at", 0) > time.time() - 2400:
        return _TOKEN["token"]
    try:
        if os.environ.get("MINIPEEK_VERTEX_ACCOUNT"):  # a named account: gcloud's token for it, not ADC's
            raise ImportError
        import google.auth
        import google.auth.transport.requests

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google.auth.transport.requests.Request())
        tok = creds.token
    except Exception:
        import subprocess

        acct = os.environ.get("MINIPEEK_VERTEX_ACCOUNT")
        p = subprocess.run(["gcloud", "auth", "print-access-token", *([f"--account={acct}"] if acct else [])],
                           capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            raise LLMUnavailable(f"no Vertex credentials: gcloud said {p.stderr.strip()[:200]}")
        tok = p.stdout.strip()
    _TOKEN.update(token=tok, at=time.time())
    return tok


def vertex_url(model: str, method: str) -> str:
    proj = os.environ.get("MINIPEEK_VERTEX_PROJECT")
    if not proj:
        raise LLMUnavailable("MINIPEEK_VERTEX_PROJECT is not set: name the project Vertex AI calls bill to")
    loc = os.environ.get("MINIPEEK_VERTEX_LOCATION") or "global"
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{proj}/locations/{loc}/publishers/google/models/{model}:{method}"


def _clean_schema(s: Any) -> Any:
    """A response_shape as a JSON schema both providers accept (no maxItems for OpenAI strict mode, and so on)."""
    if isinstance(s, dict):
        return {k: _clean_schema(v) for k, v in s.items() if k not in ("maxItems", "minItems", "default", "examples")}
    if isinstance(s, list):
        return [_clean_schema(x) for x in s]
    return s


def generate(prompt: str, *, video: Path | None = None, images: list[bytes] | None = None, text: str | None = None,
             schema: dict | None = None, model: str | None = None, temperature: float = 0.0, provider_name: str | None = None,
             api_key: str | None = None, max_tokens: int | None = None,
             media: list[tuple[bytes, str]] | None = None, thinking_level: str | None = None) -> tuple[str, Any]:
    """(raw text, parsed JSON or None) for a prompt over one video, a few images, any media given as (bytes, mime
    type) pairs, or a text. provider_name and api_key are a stage's own (Mixpeek's BYOK fields): `google` means
    Gemini, on Vertex AI when MINIPEEK_LLM=vertex and no key is given. thinking_level (Gemini 3: low, medium, high)
    is sent as the model's thinkingConfig; unset leaves the model's default."""
    p = {"google": "gemini"}.get(provider_name or "", provider_name) or provider()
    if p == "gemini" and not api_key and provider() == "vertex":
        p = "vertex"
    if p == "anthropic":
        return _anthropic(prompt, text=text, images=images, schema=schema, model=model, temperature=temperature,
                          api_key=api_key, max_tokens=max_tokens)
    if p is None:
        raise LLMUnavailable("no model provider: set GEMINI_API_KEY or OPENAI_API_KEY (or MINIPEEK_LLM)")
    model = os.environ.get("MINIPEEK_LLM_MODEL") or model
    if p in ("gemini", "vertex"):
        model = model if model and model.startswith("gemini") else "gemini-2.5-flash"
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        parts: list[dict] = []
        for data, mime in media or []:
            if len(data) > 18_000_000:
                raise ValueError(f"a {mime} input is {len(data) // 1_000_000} MB; inline media is capped at 18 MB")
            parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}})
        if video is not None:
            data = Path(video).read_bytes()
            if len(data) > 18_000_000:
                raise ValueError(f"{video} is {len(data) // 1_000_000} MB; inline video is capped at 18 MB")
            parts.append({"inline_data": {"mime_type": "video/mp4", "data": base64.b64encode(data).decode()}})
        for im in images or []:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(im).decode()}})
        parts.append({"text": prompt + (("\n\n" + text) if text else "")})
        cfg: dict[str, Any] = {"temperature": temperature, **({"maxOutputTokens": max_tokens} if max_tokens else {})}
        if schema:
            cfg.update({"response_mime_type": "application/json", "response_schema": _clean_schema(schema)})
        if thinking_level:
            cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": cfg}
        if p == "vertex":
            r = _post(vertex_url(model, "generateContent"), body, {"Authorization": "Bearer " + vertex_token()})
        else:
            r = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}", body, {})
        _count(model, r.get("usageMetadata"))
        cand = (r.get("candidates") or [{}])[0]
        if not (cand.get("content") or {}).get("parts"):
            raise RuntimeError(f"{model} returned no content (finishReason {cand.get('finishReason')})")
        out = "".join(x.get("text", "") for x in cand["content"]["parts"] if not x.get("thought"))
    elif p == "openai":
        model = model if model and not model.startswith("gemini") else "gpt-4o-mini"
        if video is not None and not images:
            from . import media

            d = media.duration(str(video))
            images = [media.frame_at(str(video), d * (i + 0.5) / 8) for i in range(8)]
        content: list[dict] = [{"type": "text", "text": prompt + (("\n\n" + text) if text else "")}]
        for im in images or []:
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(im).decode()}})
        body: dict[str, Any] = {"model": model, "temperature": temperature, "messages": [{"role": "user", "content": content}],
                                **({"max_tokens": max_tokens} if max_tokens else {})}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": _clean_schema(schema)}}
        r = _post("https://api.openai.com/v1/chat/completions", body, {"Authorization": "Bearer " + (api_key or os.environ.get("OPENAI_API_KEY", ""))})
        out = r["choices"][0]["message"]["content"]
    else:
        raise LLMUnavailable(f"unknown MINIPEEK_LLM {p!r}; use gemini, vertex or openai")
    parsed = None
    if schema:
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            parsed = None
    return out, parsed


def _anthropic(prompt, *, text=None, images=None, schema=None, model=None, temperature=0.0, api_key=None, max_tokens=None):
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise LLMUnavailable("provider anthropic needs ANTHROPIC_API_KEY (or the stage's api_key)")
    content: list[dict] = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(im).decode()}}
                           for im in images or []]
    ask = prompt + (("\n\n" + text) if text else "") + (("\n\nAnswer with JSON matching this schema only:\n" + json.dumps(schema)) if schema else "")
    content.append({"type": "text", "text": ask})
    r = _post("https://api.anthropic.com/v1/messages", {"model": model or "claude-haiku-5-5", "max_tokens": max_tokens or 2048,
                                                         "temperature": temperature, "messages": [{"role": "user", "content": content}]},
              {"x-api-key": key, "anthropic-version": "2023-06-01"})
    out = "".join(b.get("text", "") for b in r.get("content", []))
    parsed = None
    if schema:
        s = out[out.find("{"): out.rfind("}") + 1]
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError:
            parsed = None
    return out, parsed
