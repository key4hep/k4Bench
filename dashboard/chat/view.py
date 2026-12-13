"""What the viewer is looking at, so the chat can answer about it.

Each suite page records its view once its section has been drawn
(:func:`record_view`), and the chat reads the latest one back
(:func:`current_view`). It is the selection the page was drawn from — page,
section, detector, platform, sample, release, run, trend window and the URL's
query parameters, which carry a section's own sub-view (a report night, a
pinned regression) — not a picture of the page: the chat's tools read the same
data the section drew, from the same caches, and get exact numbers rather
than what a chart looks like.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

import streamlit as st

from sections import SCOPED, SectionScope

_KEY = "chat_view"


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
    url: str | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, {}, ())}

    def describe(self) -> str:
        """One paragraph for the system prompt."""
        parts = [f"the {self.page} page"]
        if self.section:
            parts.append(f"section '{self.section}'")
        scope = ", ".join(
            f"{k} {v}" for k, v in (
                ("detector", self.detector), ("platform", self.platform),
                ("sample", self.sample), ("release", self.release), ("run", self.run),
            ) if v
        )
        text = "The viewer is on " + ", ".join(parts) + (f" with {scope}" if scope else "") + "."
        if self.window:
            text += f" The trend window spans {self.window[0]} to {self.window[1]}."
        extra = {k: v for k, v in self.query.items() if k not in ("tab",)}
        if extra:
            text += " Its URL parameters are " + ", ".join(f"{k}={v}" for k, v in extra.items()) + "."
        return text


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
    try:
        url = st.context.url
    except Exception:  # noqa: BLE001 - not available outside a browser session
        url = None
    st.session_state[_KEY] = DashboardView(
        page=page, suite=suite, section=section,
        detector=dim("detector", getattr(selection, "detector", None)),
        platform=dim("platform", getattr(selection, "platform", None)),
        sample=dim("sample", getattr(selection, "sample", None)),
        release=dim("release", getattr(selection, "stack", None)),
        run=dim("run", getattr(selection, "run", None)),
        window=window,
        query={k: st.query_params.get(k) for k in st.query_params},
        url=url,
    )


def current_view() -> DashboardView | None:
    return st.session_state.get(_KEY)


def _iso(value) -> str:
    return value.isoformat() if isinstance(value, date) else str(value)
