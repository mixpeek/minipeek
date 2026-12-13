"""The headers minipeek sends on a call to Mixpeek's API.

Mixpeek counts a request as synthetic, not customer, traffic when it says X-Mixpeek-Traffic: internal
(api/authentications/services.py derive_traffic_class), so its latency pages and usage reads leave it out. Mixpeek's
own runs of minipeek (the lifecycle proofs, the scoreboard, the registry sync and checks, CI) set MIXPEEK_TRAFFIC=internal;
an outside user's minipeek, calling Mixpeek with their own key, is customer traffic and sends no such header (12-09:
23 registry lookups from a proof run paged APIHighLatencyCritical as customer traffic)."""
from __future__ import annotations

import os


def _lane() -> str | None:
    """The Mixpeek lane this process runs for: MIXPEEK_LANE, else the agent session the process runs in. A user's own run has
    neither, and its calls stay a customer's."""
    return (os.environ.get("MIXPEEK_LANE") or os.environ.get("AMUX_SESSION") or "").strip() or None


def mixpeek_headers(extra: dict | None = None) -> dict:
    """Headers for a call to Mixpeek. Mixpeek's own runs (MIXPEEK_TRAFFIC=internal, or a lane: MIXPEEK_LANE or
    AMUX_SESSION) send X-Mixpeek-Traffic: internal and the user agent mixpeek-lane/<lane>, so Mixpeek's metrics and
    latency alerts count them as internal, not customer traffic (e04c852d614)."""
    lane = _lane()
    internal = os.environ.get("MIXPEEK_TRAFFIC", "").strip().lower() == "internal" or lane is not None
    h = {"User-Agent": f"mixpeek-lane/{lane or 'minipeek'}" if internal else "minipeek", **(extra or {})}
    if internal:
        h["X-Mixpeek-Traffic"] = "internal"
    return h


def mark_internal() -> None:
    """For Mixpeek's own scripts: every Mixpeek call this process makes is internal."""
    os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")
