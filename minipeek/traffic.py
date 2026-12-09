"""The headers minipeek sends on a call to Mixpeek's API.

Mixpeek counts a request as synthetic, not customer, traffic when it says X-Mixpeek-Traffic: internal
(api/authentications/services.py derive_traffic_class), so its latency pages and usage reads leave it out. Mixpeek's
own runs of minipeek (the lifecycle proofs, the scoreboard, the registry sync and checks, CI) set MIXPEEK_TRAFFIC=internal;
an outside user's minipeek, calling Mixpeek with their own key, is customer traffic and sends no such header (12-09:
23 registry lookups from a proof run paged APIHighLatencyCritical as customer traffic)."""
from __future__ import annotations

import os


def mixpeek_headers(extra: dict | None = None) -> dict:
    h = {"User-Agent": "minipeek", **(extra or {})}
    if os.environ.get("MIXPEEK_TRAFFIC", "").strip().lower() == "internal":
        h["X-Mixpeek-Traffic"] = "internal"
    return h


def mark_internal() -> None:
    """For Mixpeek's own scripts: every Mixpeek call this process makes is internal."""
    os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")
