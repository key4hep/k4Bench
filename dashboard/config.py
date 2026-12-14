from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


#: Fallback for ``K4BENCH_DASHBOARD_URL`` — the production deployment, the same
#: default the nightly report's mail and pull-request comments use for their deep
#: links (see ``.github/scripts/regression_report.sh``).
DEFAULT_DASHBOARD_URL = "https://k4bench-dashboard.app.cern.ch"


#: Fallback for ``K4BENCH_CHAT_URL``: CERN's AI Gateway, an OpenAI-compatible
#: proxy reachable from the CERN network, OpenShift included.
DEFAULT_CHAT_URL = "https://aigw.cern.ch/v1"

#: Fallback for ``K4BENCH_CHAT_MODELS``, best first. Ranked on 2026-12-13 by
#: answering a real night's "why" question through the chat's tools (right
#: pull request, noise called noise, nothing invented), then by speed; the
#: models that failed that test are left out. Repeat that test when the
#: gateway's models change; a retired model is skipped meanwhile.
DEFAULT_CHAT_MODELS = ("glm-5.3-flash-int4", "qwen3.8-27b-fp16", "qwen3.8-flash-next-int4")


#: Questions per hour one client, and every client together, may ask: against
#: floods only (see :mod:`chat.limits`). An answer takes 20-60 s, so a person
#: would have to ask a new question every 12 s for an hour to reach the first.
DEFAULT_PER_CLIENT_HOURLY = 300
DEFAULT_GLOBAL_HOURLY = 3000


@dataclass(frozen=True)
class ChatConfig:
    """The chat drawer's model endpoint and its abuse limits."""

    url: str
    api_key: str = field(repr=False)
    #: Tried in this order; a model that fails is skipped for a while.
    models: tuple[str, ...]
    #: Questions one client (one IP address) may ask per hour.
    per_client_hourly: int
    #: Questions the whole deployment answers per hour, across every client.
    global_hourly: int

    @classmethod
    def from_env(cls) -> ChatConfig | None:
        """The chat's settings, or ``None`` — no chat — without a key or a
        model, or with ``K4BENCH_CHAT_ENABLED=0`` (the kill switch)."""
        if os.environ.get("K4BENCH_CHAT_ENABLED", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        key = os.environ.get("K4BENCH_CHAT_API_KEY", "").strip()
        raw = os.environ.get("K4BENCH_CHAT_MODELS")
        models = (
            tuple(m.strip() for m in raw.split(",") if m.strip()) if raw is not None
            else DEFAULT_CHAT_MODELS
        )
        if not key or not models:
            return None
        return cls(
            url=os.environ.get("K4BENCH_CHAT_URL", DEFAULT_CHAT_URL).rstrip("/"),
            api_key=key,
            models=models,
            per_client_hourly=_positive_int("K4BENCH_CHAT_PER_CLIENT_HOURLY", DEFAULT_PER_CLIENT_HOURLY),
            global_hourly=_positive_int("K4BENCH_CHAT_GLOBAL_HOURLY", DEFAULT_GLOBAL_HOURLY),
        )


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass
class Config:
    data_dir: str
    # When set, the dashboard fetches run data from this WebEOS HTTPS base URL
    # instead of reading from a local directory.
    # Example: https://k4bench-data.web.cern.ch
    data_url: str | None
    # Root directory for the persistent on-disk cache of downloaded runs.
    # Historical runs are immutable, so each is fetched at most once and reused
    # across reruns. On OpenShift point this at a mounted volume to survive pod
    # restarts; the default tmp path is fine locally.
    cache_dir: str
    # This deployment's own public URL. Used by the Overview tab's Nightly Report
    # view, which re-renders the e-group mail: the mail's deep links have to be
    # absolute, since it is embedded in a srcdoc iframe with no base to resolve a
    # relative URL against. Point it at wherever this instance is reachable so
    # those links land on *this* dashboard rather than production.
    dashboard_url: str
    #: The chat drawer's settings; ``None`` hides the chat (see
    #: :meth:`ChatConfig.from_env`).
    chat: ChatConfig | None = None

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            data_dir=os.environ.get("K4BENCH_DATA_DIR", "logs"),
            data_url=os.environ.get("K4BENCH_DATA_URL"),
            cache_dir=os.environ.get(
                "K4BENCH_CACHE_DIR",
                str(Path(tempfile.gettempdir()) / "k4bench_cache"),
            ),
            dashboard_url=os.environ.get(
                "K4BENCH_DASHBOARD_URL", DEFAULT_DASHBOARD_URL
            ),
            chat=ChatConfig.from_env(),
        )
