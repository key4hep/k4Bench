"""What the viewer is looking at, so the chat can answer about it.

Each suite page forgets the last view when it starts drawing (:func:`clear_view`)
and records the new one once its section has been drawn (:func:`record_view`),
so a page that stops early — no run selected, another suite's directory —
leaves no stale view behind. The chat reads it back with :func:`current_view`.

It is the selection the page was drawn from — page, section, detector,
platform, sample, release, run and trend window — and the URL's query
parameters that belong to that section, which carry its own sub-view (a report
night, a pinned regression) — not a picture of the page: the chat's tools read
the same data the section drew, from the same caches, and get exact numbers
rather than what a chart looks like.

The URL keeps a parameter after its section is left: those a section writes
itself stay until that section clears them, and a widget's bound parameter
stays until the end of the first run that does not draw the widget. So the
parameters are read when the chat asks, not when the page records its view,
and only those of the section and view on screen (:data:`SECTION_PARAMS`,
:data:`VIEW_PARAMS`) or of a widget bound to the URL reach the model.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import asdict, dataclass, field, replace
from datetime import date

import streamlit as st

from sections import SCOPED, SectionScope
from tabs.reports.stack_changes import (
    PARAM_FROM,
    PARAM_REG_ALL,
    PARAM_REG_CONFIG,
    PARAM_REG_DETECTOR,
    PARAM_REG_METRIC,
    PARAM_REG_ONSET,
    PARAM_REG_REGION,
    PARAM_REG_SAMPLE,
    PARAM_TO,
)

_KEY = "chat_view"
#: The chat's own session keys, which are never dashboard view parameters.
_OWN_KEYS = ("chat_", "k4b_chat")

#: The parameters each section writes and reads itself, beside its widgets'
#: bound ones. Anyone can put anything in a URL and share the link, so a query
#: parameter reaches the model only when the section on screen reads it — one of
#: these, or the key of a widget bound to the URL, which is its parameter name —
#: and only as one token (a night, a metric, a ``?window=`` token such as
#: ``2026-07-04..2026-07-04@2026-07-02..2026-07-03``), or for ``view`` a few
#: plain words ("Nightly Report"). Free text never reaches the prompt.
SECTION_PARAMS: dict[str, frozenset[str]] = {
    "Overview": frozenset({"view"}),
    "Regressions": frozenset({"report", "window"}),
    "Stack Changes": frozenset({
        PARAM_FROM, PARAM_TO, PARAM_REG_DETECTOR, PARAM_REG_SAMPLE, PARAM_REG_CONFIG,
        PARAM_REG_METRIC, PARAM_REG_REGION, PARAM_REG_ONSET, PARAM_REG_ALL,
    }),
}
#: Sections with views of their own, by the parameter naming the view: each
#: view's own parameters, which stay in the URL when another view is chosen.
VIEW_PARAMS: dict[str, tuple[str, dict[str, frozenset[str]]]] = {
    "Overview": ("view", {
        "Performance Trends": frozenset({"tmetric", "mmetric", "smetric"}),
        "Performance Landscape": frozenset({"tmetric", "mmetric"}),
        "Regression Status": frozenset({"report"}),
        "Nightly Report": frozenset({"report"}),
    }),
}
_TOKEN = re.compile(r"^[\w.:+\-/@]{1,64}$")
_WORDS = re.compile(r"^[A-Za-z][A-Za-z ]{0,29}$")
_WORD_PARAMS = frozenset({"view"})
MAX_PARAMS = 24


@dataclass(frozen=True)
class DashboardView:
    page: str
    suite: str
    section: str | None = None
    detector: str | None = None
    platform: str | None = None
    sample: str | None = None
    release: str | None = None
    run: str | None = None
    window: tuple[str, str] | None = None
    query: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, {}, ())}


def safe_query(
    params: dict[str, str], section: str | None, widget_keys: Collection[str] = (),
) -> dict[str, str]:
    """The query parameters fit to show the model (see :data:`SECTION_PARAMS`
    and :data:`VIEW_PARAMS`); the section itself (``tab``) is recorded
    separately."""
    own = SECTION_PARAMS.get(section or "", frozenset())
    if section in VIEW_PARAMS:
        view_param, views = VIEW_PARAMS[section]
        own = own | views.get(params.get(view_param), frozenset())
    out = {}
    for name, value in params.items():
        if not isinstance(value, str) or not (name in own or name in widget_keys):
            continue
        if _TOKEN.match(value) or (name in _WORD_PARAMS and _WORDS.match(value)):
            out[name] = value
        if len(out) == MAX_PARAMS:
            break
    return out


def widget_keys(session_keys) -> frozenset[str]:
    """The session's keys that can be URL-bound dashboard widgets: not the
    chat's own, and not the section (``tab``), which is recorded separately."""
    return frozenset(
        k for k in session_keys
        if isinstance(k, str) and not k.startswith(_OWN_KEYS) and k != "tab"
    )


def clear_view() -> None:
    st.session_state.pop(_KEY, None)


def record_view(
    *, page: str, suite: str, section: str | None, selection, window_dates,
    scope: SectionScope | None,
) -> None:
    """Remember the view the page just drew (see the module docstring).

    *scope* is the section's scope as drawn (its override, else its
    declaration): a dimension the section scopes by the sidebar records the
    selection, one it deliberately ignores records the section's own words
    ("all detectors"), and one meaningless to it is left out.
    """
    def dim(name: str, selected):
        if scope is None:
            return selected
        declared = getattr(scope, name, None)
        if declared is SCOPED:
            return selected
        return declared if isinstance(declared, str) else None

    window = None
    if window_dates:
        start, end = window_dates
        window = (_iso(start), _iso(end))
    st.session_state[_KEY] = DashboardView(
        page=page, suite=suite, section=section,
        detector=dim("detector", getattr(selection, "detector", None)),
        platform=dim("platform", getattr(selection, "platform", None)),
        sample=dim("sample", getattr(selection, "sample", None)),
        release=dim("release", getattr(selection, "stack", None)),
        run=dim("run", getattr(selection, "run", None)),
        window=window,
    )


def current_view() -> DashboardView | None:
    """The view the page last recorded, with the URL's parameters as they are
    now (see the module docstring)."""
    view = st.session_state.get(_KEY)
    if view is None:
        return None
    return replace(view, query=safe_query(
        {k: st.query_params.get(k) for k in st.query_params}, view.section,
        widget_keys=widget_keys(st.session_state.keys()),
    ))


def _iso(value) -> str:
    return value.isoformat() if isinstance(value, date) else str(value)
