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


#: The variables of :class:`SsoConfig`, by field.
SSO_VARS = {
    "client_id": "K4BENCH_CHAT_SSO_CLIENT_ID",
    "client_secret": "K4BENCH_CHAT_SSO_CLIENT_SECRET",
    "cookie_secret": "K4BENCH_CHAT_COOKIE_SECRET",
}

#: The shortest cookie secret accepted: it signs who is signed in.
MIN_COOKIE_SECRET = 32


@dataclass(frozen=True)
class SsoConfig:
    """The chat's CERN sign-in, for viewers outside the CERN network: the
    dashboard's client in the CERN Application Portal, and the secret that
    signs its "signed in" cookie (see :mod:`chat.access`)."""

    client_id: str
    client_secret: str = field(repr=False)
    cookie_secret: str = field(repr=False)
    #: This deployment's own URL, without a trailing slash.
    dashboard_url: str

    @property
    def redirect_uri(self) -> str:
        """Where CERN's sign-in sends the browser back to, as registered."""
        return f"{self.dashboard_url}/sso/callback"

    @property
    def secure(self) -> bool:
        """Whether the dashboard is served over HTTPS, and its cookies are
        marked ``Secure``."""
        return self.dashboard_url.startswith("https://")

    @staticmethod
    def problems() -> list[str]:
        """Why the variables set give no sign-in, when some are set: a missing
        one, or a cookie secret too short. Empty when all or none are set."""
        values = {var: os.environ.get(var, "").strip() for var in SSO_VARS.values()}
        if not any(values.values()):
            return []
        problems = [f"{var} is not set" for var, value in values.items() if not value]
        secret = values[SSO_VARS["cookie_secret"]]
        if secret and len(secret) < MIN_COOKIE_SECRET:
            problems.append(f"{SSO_VARS['cookie_secret']} is shorter than {MIN_COOKIE_SECRET} characters")
        return problems

    @classmethod
    def from_env(cls) -> SsoConfig | None:
        """The sign-in's settings, or ``None`` when its variables are not all
        set and valid (see :meth:`problems`): then the chat is for viewers
        inside CERN only."""
        values = {name: os.environ.get(var, "").strip() for name, var in SSO_VARS.items()}
        if not all(values.values()) or cls.problems():
            return None
        url = (os.environ.get("K4BENCH_DASHBOARD_URL", "").strip() or DEFAULT_DASHBOARD_URL).rstrip("/")
        return cls(dashboard_url=url, **values)


@dataclass(frozen=True)
class ChatConfig:
    """The chat drawer's model endpoint and its abuse limits."""

    url: str
    api_key: str = field(repr=False)
    #: Tried in this order; a model that fails is skipped for a while.
    models: tuple[str, ...]
    #: Questions one client may ask per hour: one person signed in with CERN,
    #: else one IP address.
    per_client_hourly: int
    #: Questions the whole deployment answers per hour, across every client.
    global_hourly: int
    #: The CERN sign-in for viewers outside CERN; without it, the chat is for
    #: viewers inside CERN only.
    sso: SsoConfig | None = None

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
            sso=SsoConfig.from_env(),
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
