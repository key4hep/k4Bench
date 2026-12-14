"""What every chat tool shares: its description, the store as the tools read
it, the question's :class:`Context` the handlers run in, and the formatting of
their results."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from chat.query import QueryDB
from k4bench.layout import SUITES
from k4bench.provenance.stack import StackSnapshot
from k4bench.regression.models import MetricVerdict, NightlyReport
from k4bench.regression.render import dashboard_link, suite_page_url, window_token


#: The most text one tool result may hand the model.
MAX_RESULT_CHARS = 20_000


class ToolError(Exception):
    """A question the store cannot answer as asked; the message says why."""


class StoreAccess(Protocol):
    """The store as the tools read it (the dashboard's cached readers)."""

    def report_nights(self, suite: str) -> list[str]: ...  # newest first
    def report(self, suite: str, night: str) -> NightlyReport | None: ...
    def read_reports(self, suite: str, nights: tuple[str, ...]) -> dict[str, NightlyReport]: ...
    def blame(self, suite: str, night: str) -> dict | None: ...
    def stack(
        self, suite: str, platform: str, release: str, detector: str | None, sample: str | None,
    ) -> StackSnapshot | None: ...
    def packages(self, suite: str, platform: str, release: str) -> dict | None: ...
    def releases(self, suite: str, platform: str) -> list[str]: ...  # newest first
    def list_dir(self, path: str) -> tuple[list[str], list[str]]: ...
    def read_file(self, path: str, max_bytes: int) -> tuple[bytes, bool]: ...
    def run_table(
        self, table: str, suite: str, detector: str, platform: str, sample: str, releases: int,
    ) -> tuple[object, dict]: ...  # (DataFrame | None, coverage: releases, runs_listed, runs_read)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    #: The status line shown while it runs, from its arguments.
    label: Callable[[dict], str]
    #: Answers it: called with the question's :class:`Context` and the
    #: model's arguments; returns a JSON-serialisable dict.
    run: Callable[..., dict]

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters,
        }}


def obj(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


SUITE = {"type": "string", "enum": list(SUITES), "description": "sim (ddsim) or reco (k4run)"}
NIGHT = {"type": "string", "description": "Report night YYYY-MM-DD, or 'latest'"}
DETECTOR = {"type": "string", "description": "Detector config, e.g. ALLEGRO_o1_v03"}
SAMPLE = {"type": "string", "description": "Sample, e.g. single_e-_10GeV or p8_ee_Zbb_ecm91"}
RELEASE = {"type": "string", "description": "Key4hep release date YYYY-MM-DD"}
PLATFORM = {"type": "string", "description": "e.g. x86_64-el9-gcc16-opt; default: every platform"}


class Context:
    """One question's access to the store, the dashboard and its SQL tables,
    with the checks every tool makes of its arguments."""

    def __init__(
        self, store: StoreAccess, *, dashboard_url: str,
        view: Callable[[], dict | None] = lambda: None,
    ):
        self.store = store
        self.dashboard_url = dashboard_url
        self.view = view
        self._db: QueryDB | None = None

    def close(self) -> None:
        """Drop this question's tables."""
        if self._db is not None:
            self._db.close()
            self._db = None

    @property
    def db(self) -> QueryDB:
        if self._db is None:
            self._db = QueryDB()
        return self._db

    def suite(self, suite: str) -> str:
        if suite not in SUITES:
            raise ToolError(f"suite must be one of {list(SUITES)}")
        return suite

    def night(self, suite: str, night: str | None) -> str:
        nights = self.store.report_nights(suite)
        if not nights:
            raise ToolError(f"no {suite} reports exist yet")
        if not night or night == "latest":
            return nights[0]
        if night not in nights:
            raise ToolError(f"no {suite} report for {night}; the latest nights are {nights[:10]}")
        return night

    def report(self, suite: str, night: str) -> NightlyReport:
        report = self.store.report(suite, night)
        if report is None:
            raise ToolError(f"the {suite} report for {night} could not be read")
        return report

    def page(self, suite: str) -> str:
        return suite_page_url(self.dashboard_url, suite)

    def link(self, suite: str, **params: str) -> str:
        return dashboard_link(self.page(suite), **params)


def val(x) -> str:
    return getattr(x, "value", x)


def rounded(x, digits: int = 4):
    """*x* to *digits* significant figures: per-event times of a few hundred
    microseconds keep their value, which fixed decimals would round to zero."""
    if isinstance(x, float) and math.isfinite(x) and x != 0.0:
        return float(f"{x:.{digits}g}")
    return x


def pct(x: float | None) -> str | None:
    return None if x is None else f"{x * 100:+.1f}%"


def window_of(v: MetricVerdict) -> str:
    """*v*'s change window as the dashboard's ``?window=`` token
    (:func:`window_token`): ``BASE..ONSET``, run-qualified as
    ``REL..REL@RUN..RUN`` inside one release, ``..ONSET`` when open."""
    if not v.onset_run_date:
        return "none"
    return window_token(v.last_accepted_run_date, v.onset_run_date,
                        v.last_accepted_run_id, v.onset_run_id)


def group_name(g) -> str:
    return f"{g.detector}/{g.platform}/{g.sample}"


def clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}
