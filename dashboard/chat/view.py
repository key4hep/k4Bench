"""What the viewer is looking at, so the chat can answer about it.

Each suite page forgets the last view when it starts drawing (:func:`clear_view`)
and records the new one once its section has been drawn (:func:`record_view`),
so a page that stops early — no run selected, another suite's directory —
leaves no stale view behind. The chat reads it back with :func:`current_view`.

It is the selection the page was drawn from — page, section, detector,
platform, sample, release, run, trend window and the URL's query parameters,
which carry a section's own sub-view (a report night, a pinned regression) —
not a picture of the page: the chat's tools read the same data the section
drew, from the same caches, and get exact numbers rather than what a chart
looks like.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date

import streamlit as st

from sections import SCOPED, SectionScope

_KEY = "chat_view"

#: Query parameters reach the model only in these shapes: one token (a night,
#: a detector, a metric), or for ``view`` a few plain words ("Nightly
#: Report"). Anyone can put anything in a URL and share the link, so free text
#: never reaches the prompt.
_TOKEN = re.compile(r"^[\w.:+\-/]{1,64}$")
_WORDS = re.compile(r"^[A-Za-z][A-Za-z ]{0,29}$")
_WORD_PARAMS = frozenset({"view"})
_PARAM_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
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


def safe_query(params: dict[str, str]) -> dict[str, str]:
    """The query parameters fit to show the model (see :data:`_TOKEN`); the
    section itself (``tab``) is recorded separately."""
    out = {}
    for name, value in params.items():
        if name == "tab" or not isinstance(value, str) or not _PARAM_NAME.match(name):
            continue
        if _TOKEN.match(value) or (name in _WORD_PARAMS and _WORDS.match(value)):
            out[name] = value
        if len(out) == MAX_PARAMS:
            break
    return out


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
        query=safe_query({k: st.query_params.get(k) for k in st.query_params}),
    )


def current_view() -> DashboardView | None:
    return st.session_state.get(_KEY)


def _iso(value) -> str:
    return value.isoformat() if isinstance(value, date) else str(value)
