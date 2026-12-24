"""Shared rendering primitives for the nightly regression report and the JSON
artifact the dashboard reads back (``reports/{suite}/{night}/report.json``).

This module owns two things:

* the human-label helpers the dashboard *and* the email both draw with —
  severity badges, metric/sample/platform prettifiers, each suite's name and
  dashboard page, the dashboard deep-link builder;
* the ``to_json``/``from_json`` round-trip for the EOS artifact.

The e-group email body (subject, "Needs attention", ranked candidate cards and
the bounded detailed report) is rendered by :mod:`k4bench.regression.email`,
which imports the helpers below. Keeping the JSON renderer and the dashboard's
imports here — stable — while the email evolves separately is deliberate: the
email is redesigned often, the on-disk report schema almost never.

Ordering vocabulary shared everywhere: hard failures first, then confirmed
regressions (any direction — "regression" here means any confirmed step beyond
the baseline, not just a bad one; none of this is judged good or bad), then a
short WATCH/OK summary — never a row per OK metric.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from k4bench.labels import pretty_platform, pretty_sample
from k4bench.layout import RECO, SIM
from k4bench.regression.models import (
    AcceptedStep,
    ComponentDelta,
    Direction,
    EventProfile,
    EventSample,
    HostFact,
    HostLevel,
    LongEvent,
    MatchedEvent,
    MetricVerdict,
    NightlyReport,
    RegionDelta,
    ReleasePoint,
    RunGroupReport,
    Severity,
    Unjudged,
)

#: Badge vocabulary, matching the dashboard's (✅/🔴/⚠️/➖/❔). A confirmed
#: regression gets one badge regardless of direction — red for attention, not
#: as a good/bad judgment: the report does not claim to know whether faster
#: or slower is good news, only that it's worth a look.
_BADGES = {
    Severity.CONFIRMED: "🔴 Regression",
    Severity.WATCH: "⚠️ Watch",
    Severity.FAILURE: "❌ Failure",
}


def format_value(value: float | None) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:.4g}"


def format_pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:+.1%}"


def metric_name(v: MetricVerdict) -> str:
    return f"{v.metric} [{v.sub_detector}]" if v.sub_detector else v.metric


def severity_badge(v: MetricVerdict) -> str:
    return _BADGES.get(v.severity, v.severity.value)


#: One glance-able emoji per run group state, worst first.
_STATE_BADGES = {
    Severity.FAILURE: "❌",
    Severity.CONFIRMED: "🔴",
    Severity.WATCH: "⚠️",
    Severity.OK: "✅",
}


def state_badge(states: Iterable[str]) -> str:
    """The badge of the worst of *states*, each a run group's
    :attr:`~k4bench.regression.models.RunGroupReport.state`; ``❔`` when nothing
    in any of them was judged."""
    present = set(states)
    return next((badge for state, badge in _STATE_BADGES.items() if state in present), "❔")


def detector_badge(groups: list[RunGroupReport]) -> str:
    """One glance-able status emoji for a whole detector (which can span
    several (platform, sample) run groups) — worst-first, matching the
    severity ordering everywhere else in the report."""
    return state_badge(group.state for group in groups)


def group_title(group: RunGroupReport) -> str:
    return f"{pretty_sample(group.sample)} · {pretty_platform(group.platform)}"


#: Each suite's name, as the dashboard's top bar and the email title it.
SUITE_TITLES = {SIM: "Simulation", RECO: "Reconstruction"}

#: The program each suite benchmarks, which a view names as what loaded a
#: package.
SUITE_PROGRAMS = {SIM: "ddsim", RECO: "k4run"}

#: Each suite's dashboard page, below the dashboard's root. The sim page is the
#: root itself, which is where every link written before suites existed points.
SUITE_PAGE_PATHS = {SIM: "", RECO: "reconstruction"}

#: The views a report's deep links lead into that each suite's dashboard page
#: has. A page would open a link to a view it lacks on its first section, so a
#: report links into the views of its own suite's page alone. The
#: Reconstruction page has no Run Trends: its Time and Memory sections draw a
#: configuration's history instead.
SUITE_REPORT_VIEWS: dict[str, frozenset[str]] = {
    SIM: frozenset({"Regressions", "Run Trends", "Stack Changes", "Nightly Report"}),
    RECO: frozenset({"Regressions", "Stack Changes", "Nightly Report"}),
}


def report_views_url(dashboard_url: str | None, suite: str) -> str | None:
    """*suite*'s dashboard page below *dashboard_url*, to build a report's deep
    links into its views on (:data:`SUITE_REPORT_VIEWS`), or ``None`` when that
    page has none of them. A link to one view the page lacks is the caller's
    to leave out."""
    if not dashboard_url or not SUITE_REPORT_VIEWS.get(suite):
        return None
    return suite_page_url(dashboard_url, suite)


def suite_page_url(dashboard_url: str, suite: str) -> str:
    """*suite*'s dashboard page below *dashboard_url*, its query kept: the base
    every deep link about one of the suite's reports is built on."""
    page = SUITE_PAGE_PATHS[suite]
    if not page:
        return dashboard_url
    split = urlsplit(dashboard_url)
    return urlunsplit(split._replace(path=f"{split.path.rstrip('/')}/{page}"))


def dashboard_link(dashboard_url: str, **params: str) -> str:
    """*dashboard_url* with *params* merged into its query string (overriding
    any of the same name already present), so it works whether the caller
    passed a bare base URL or one that already carries its own query —
    e.g. a deep link to one run group's Regressions view."""
    split = urlsplit(dashboard_url)
    query = dict(parse_qsl(split.query))
    query.update(params)
    return urlunsplit(split._replace(query=urlencode(query)))


#: Query value selecting the dashboard's flagged metrics that belong to no
#: change window (watches, and confirmations with no bounded onset).
WINDOW_WATCH_TOKEN = "watch"


def window_token(
    base_release: str | None,
    onset_release: str | None,
    base_run: str | None = None,
    onset_run: str | None = None,
) -> str:
    """A change window as a compact, URL-safe ``?window=`` value —
    ``2026-06-25..2026-06-27``, or ``..2026-06-27`` when the older end is open.

    Shared by the email (which emits the link) and the dashboard's Regressions
    tab (which reads it back), so a deep link always selects the window whose
    metrics and candidate PRs the mail was talking about. ``..`` rather than the
    displayed ``→`` keeps the value readable in a URL bar instead of
    percent-encoded.

    A **same-release** window is qualified by its two run dates
    (``2026-07-29..2026-07-29@2026-07-29..2026-07-30``): one release can hold
    several such windows, and the release pair alone does not tell them apart —
    two different changes would share one token and a deep link would land on
    whichever the view happened to order first. The runs are appended only
    there, so every cross-release and open token keeps the exact value it
    already had.
    """
    window = f"{base_release or ''}..{onset_release or ''}"
    if base_release and base_release == onset_release and base_run and onset_run:
        return f"{window}@{base_run}..{onset_run}"
    return window


def window_href(
    dashboard_url: str | None,
    *,
    detector: str,
    platform: str,
    sample: str,
    base_release: str | None,
    onset_release: str | None,
    base_run: str | None = None,
    onset_run: str | None = None,
    stack: str | None = None,
    report_night: str = "",
) -> str | None:
    """The Regressions view scoped to one change window — the link that lands
    the reader on exactly the metrics and candidate PRs that window is about,
    rather than on whichever window the tab would open by default.

    Shared by every renderer that points at a window (the nightly email, the
    pull-request comments in :mod:`k4bench.blame.comment`), so one link shape is
    defined once beside the ``?window=`` vocabulary it uses. *base_run* and
    *onset_run* qualify a same-release window, which its releases alone cannot
    identify (see :func:`window_token`).
    """
    if not dashboard_url or not onset_release:
        return None
    params = dict(
        detector=detector, platform=platform, sample=sample,
        window=window_token(base_release, onset_release, base_run, onset_run),
    )
    if stack:
        params["stack"] = stack
    if report_night:
        params["report"] = report_night
    return dashboard_link(dashboard_url, tab="Regressions", **params)


def nightly_report_href(dashboard_url: str | None, report_night: str) -> str | None:
    """The existing Overview > Nightly Report view, across all scopes."""
    if not dashboard_url or not report_night:
        return None
    split = urlsplit(dashboard_url)
    # Scope/window parameters would imply filters the full nightly mail does
    # not apply. Keep the destination explicit when migrating older links.
    return urlunsplit(split._replace(query=urlencode({
        "tab": "Overview", "view": "Nightly Report", "report": report_night,
    })))


def stack_changes_href(
    dashboard_url: str | None,
    *,
    detector: str,
    platform: str,
    sample: str,
    base_release: str | None,
    onset_release: str | None,
) -> str | None:
    """The Stack Changes view for one exact release window — the package diff
    behind a change window, where a reader goes to see what actually moved.

    The param names ``to``/``from`` must match what the dashboard's Stack
    Changes tab reads back (``PARAM_TO``/``PARAM_FROM`` in
    dashboard/tabs/reports/stack_changes.py) — a literal mismatch here silently
    breaks the deep link instead of raising.
    """
    if not dashboard_url or not onset_release:
        return None
    params = {
        "tab": "Stack Changes",
        "detector": detector,
        "platform": platform,
        "sample": sample,
        "to": onset_release,
    }
    if base_release:
        params["from"] = base_release
    return dashboard_link(dashboard_url, **params)


def regression_href(
    dashboard_url: str | None,
    *,
    verdict: MetricVerdict,
    base_release: str | None,
    onset_release: str | None,
) -> str | None:
    """The Stack Changes view for one exact regression — the package diff for
    its window with *that* metric already selected below it, which renders its
    trend, its onset and the ranked candidates in the same view.

    This is the one destination that answers "did my change do this?" without a
    second click, so it is what the pull-request comments point every row at.
    Where :func:`stack_changes_href` opens the range and leaves the reader to
    find their metric, this pins it: the ``reg_*`` params name a verdict
    exactly (see ``_query_verdict`` in dashboard/tabs/reports/stack_changes.py), and a
    verdict the tab cannot match falls back to the same unpinned range.

    Like :func:`stack_changes_href`, the param names are literals the dashboard
    reads back (``PARAM_REG_*``); a mismatch here loses the selection silently.
    Returns ``None`` when the verdict carries no onset identity — the tab needs
    one to tell two onsets of the same release apart, and a link that would
    quietly select the wrong step is worse than the unpinned one. Also ``None``
    for a window measured across a platform migration or a detector version
    switch: Stack Changes compares two releases of one series, and the base
    release is not in this one. And ``None`` for a window inside one release,
    which has no two releases to compare: :func:`window_href` lands on it.
    """
    if (
        verdict.base_platform != verdict.onset_run_platform
        or verdict.spans_detector_switch
        or (base_release is not None and base_release == onset_release)
    ):
        return None
    base = stack_changes_href(
        dashboard_url,
        detector=verdict.detector, platform=verdict.platform,
        sample=verdict.sample,
        base_release=base_release, onset_release=onset_release,
    )
    onset = verdict.onset_run_id or verdict.onset_run_date
    if not base or not onset:
        return None
    params = {
        "reg_detector": verdict.detector,
        "reg_sample": verdict.sample,
        "reg_config": verdict.label,
        "reg_metric": verdict.metric,
        "reg_onset": onset,
    }
    if verdict.sub_detector:
        params["reg_region"] = verdict.sub_detector
    return dashboard_link(base, **params)


# ── JSON (EOS artifact) ───────────────────────────────────────────────────────

def _sanitize(obj):
    """Make the dataclass dump strictly JSON-serializable: enums → values,
    non-finite floats → None (strict JSON has no Infinity/NaN)."""
    if isinstance(obj, Severity | Direction | Unjudged):
        return obj.value
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize(v) for v in obj]
    return obj


def to_json(report: NightlyReport) -> dict:
    """Plain-dict form of the report for ``json.dump``.

    The ``summary`` block duplicates the convenience properties so the CI
    workflow (and the dashboard banner) can gate on the report without
    re-deriving anything.
    """
    data = _sanitize(dataclasses.asdict(report))
    for group in data["groups"]:
        # Present only on a night that filed an older release's run beside
        # tonight's, the rare case it describes.
        if not group["history_run_urls"]:
            del group["history_run_urls"]
    if not report.night:
        # Present only on an outage night, where it *is* the report's date;
        # everywhere else the newest run date is the answer, and an empty key
        # would read as a claim.
        del data["night"]
    data["summary"] = {
        "report_night":     report.report_night,
        "n_detectors":      len(report.by_detector()),
        "n_regressions":    len(report.regressions),
        "n_new":            len(report.new_regressions),
        "n_reconfirmed":    len(report.reconfirmed_regressions),
        "n_watches":        len(report.watches),
        "n_failures":       len(report.failures) + len(report.job_failures),
        "has_alertable":    report.has_alertable,
    }
    return data


#: Field names :class:`MetricVerdict` accepts. Reports are read back by
#: whatever dashboard is deployed, which is not necessarily built from the
#: commit that wrote them, so unknown keys are dropped rather than raising —
#: a report gaining a field must not break older readers. Derived from the
#: dataclass, not hand-listed, on purpose: the accepted set *is* the
#: constructor's parameters by definition, and a second, hand-maintained list
#: would silently drift the day a field is added and the list is not.
_VERDICT_FIELDS = frozenset(f.name for f in dataclasses.fields(MetricVerdict))


def _hosts(raw: object) -> tuple[HostFact, ...]:
    """The machines behind one release, rebuilt from JSON.

    Read explicitly rather than left to the dict: everything the blame pipeline
    sees comes back through this reader, so a field that is written but never
    parsed is a field that does not exist in production — which is exactly what
    happened to this one. A host that cannot be read is dropped; the release
    then carries no host, which is the same "we do not know" the writer means by
    an empty tuple, and never a claim that the machine stayed the same.

    A hexadecimal name is preserved because it may be a legitimate hostname.
    The evidence reader has the adjacent releases and core counts needed to
    distinguish a likely pair of rotating legacy container IDs."""
    if not isinstance(raw, list):
        return ()
    hosts = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        cores = item.get("cpu_cores")
        try:
            hosts.append(HostFact(
                name=str(item.get("name") or ""),
                cpu_cores=None if cores is None else int(cores),
            ))
        except (TypeError, ValueError):
            continue
    return tuple(hosts)


def _host_levels(raw: object) -> tuple[HostLevel, ...]:
    """Each machine's own level for one release, rebuilt from JSON.

    Read with the same tolerance as :func:`_hosts`: an entry whose host or value
    cannot be read is dropped, and a missing key — every report written before
    the field existed — reads as no per-machine levels at all, which the
    evidence reader treats as "unknown", never as agreement."""
    if not isinstance(raw, list):
        return ()
    levels = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        host = _hosts([item.get("host")])
        try:
            value = float(item["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if host and math.isfinite(value):
            levels.append(HostLevel(host=host[0], value=value))
    return tuple(levels)


def _history(raw: object) -> tuple[ReleasePoint, ...]:
    """A verdict's release history, rebuilt from JSON.

    Best-effort by design, and the only field read this way: the history is
    *context* for a step, never part of the judgement, so a report whose tail
    cannot be read must still deliver its verdicts. A point that is not an
    object, or carries a severity this build has never heard of, is dropped —
    the tail comes back shorter, which the readers already handle (most verdicts
    have no history at all), rather than taking the report down with it.
    """
    if not isinstance(raw, list):
        return ()
    points = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            points.append(ReleasePoint(
                run_date=str(item.get("run_date", "")),
                value=None if item.get("value") is None else float(item["value"]),
                n_runs=int(item.get("n_runs") or 0),
                n_judged=int(item.get("n_judged") or 0),
                severity=Severity(item.get("severity", Severity.UNKNOWN.value)),
                direction=Direction(item.get("direction", Direction.NONE.value)),
                hosts=_hosts(item.get("hosts")),
                platform=str(item["platform"]) if item.get("platform") else None,
                host_levels=_host_levels(item.get("host_levels")),
                detector=str(item["detector"]) if item.get("detector") else None,
            ))
        except (TypeError, ValueError):
            continue
    return tuple(points)


def _region_deltas(raw: object) -> tuple[RegionDelta, ...]:
    """A verdict's region decomposition, rebuilt from JSON — same tolerance as
    :func:`_history`, and for the same reason: it is evidence about a step, not
    the judgement of one."""
    if not isinstance(raw, list):
        return ()
    deltas = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            deltas.append(RegionDelta(
                region=str(item.get("region", "")),
                base=None if item.get("base") is None else float(item["base"]),
                onset=None if item.get("onset") is None else float(item["onset"]),
                delta=float(item.get("delta") or 0.0),
            ))
        except (TypeError, ValueError):
            continue
    return tuple(deltas)


def _component_deltas(raw: object) -> tuple[ComponentDelta, ...]:
    """A verdict's component decomposition, rebuilt from JSON with the
    tolerance of :func:`_region_deltas`: an entry that cannot be read is left
    out, as is one with neither end, and a field that cannot is unknown."""
    if not isinstance(raw, list):
        return ()
    deltas = []
    for item in raw:
        if not isinstance(item, dict) or (delta := _finite(item.get("delta"))) is None:
            continue
        base, onset = _finite(item.get("base")), _finite(item.get("onset"))
        if base is None and onset is None:
            continue
        deltas.append(ComponentDelta(
            component=str(item.get("component", "")),
            base=base,
            onset=onset,
            delta=delta,
            package=str(item.get("package") or ""),
            instructions_change=_finite(item.get("instructions_change")),
        ))
    return tuple(deltas)


def _finite(raw: object) -> float | None:
    """*raw* as a finite float, or ``None``."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _event_sample(raw: object) -> EventSample | None:
    """One end of an event profile, or ``None`` when it cannot be read. The
    count and the two central figures are required; everything else degrades
    to unknown on its own."""
    if not isinstance(raw, dict):
        return None
    mean, median = _finite(raw.get("mean")), _finite(raw.get("median"))
    try:
        nights, n_events = int(raw.get("nights") or 0), int(raw.get("n_events") or 0)
    except (TypeError, ValueError):
        return None
    if mean is None or median is None or n_events <= 0:
        return None
    longest = []
    for item in raw.get("longest") or ():
        if not isinstance(item, dict):
            continue
        seconds = _finite(item.get("seconds"))
        try:
            event = int(item["event"])
        except (KeyError, TypeError, ValueError):
            continue
        if seconds is None:
            continue
        longest.append(LongEvent(
            event=event, seconds=seconds,
            region=str(item.get("region") or ""),
            region_seconds=_finite(item.get("region_seconds")),
        ))
    return EventSample(
        nights=nights, n_events=n_events, mean=mean, median=median,
        stepping_mean=_finite(raw.get("stepping_mean")),
        mean_without_longest=_finite(raw.get("mean_without_longest")),
        longest=tuple(longest),
    )


def _event_profile(raw: object) -> EventProfile | None:
    """A verdict's event profile, rebuilt from JSON with the tolerance of
    :func:`_region_deltas`: a profile missing either end is no profile, which
    every reader treats as unknown."""
    if not isinstance(raw, dict):
        return None
    base, onset = _event_sample(raw.get("base")), _event_sample(raw.get("onset"))
    if base is None or onset is None:
        return None
    matched = []
    for item in raw.get("matched") or ():
        if not isinstance(item, dict):
            continue
        try:
            event = int(item["event"])
        except (KeyError, TypeError, ValueError):
            continue
        matched.append(MatchedEvent(
            event=event, base=_finite(item.get("base")), onset=_finite(item.get("onset")),
        ))
    return EventProfile(base=base, onset=onset, matched=tuple(matched))


def _accepted_step(raw: object) -> AcceptedStep | None:
    """The step a verdict's series is settling after, rebuilt from JSON.

    Evidence like :func:`_region_deltas`, and read as whole or not at all: a
    step without its size, direction or onset cannot be placed in a window."""
    if not isinstance(raw, dict):
        return None
    value, baseline = _finite(raw.get("value")), _finite(raw.get("baseline_median"))
    if value is None or baseline is None:
        return None
    names = {
        f.name: str(raw[f.name]) if raw.get(f.name) else None
        for f in dataclasses.fields(AcceptedStep)
        if f.name not in ("direction", "value", "baseline_median", "pct_change")
    }
    if not all(names[k] for k in ("first_confirmed_run_id", "onset_run_id", "onset_run_date")):
        return None
    try:
        direction = Direction(raw.get("direction"))
    except ValueError:
        return None
    if direction is Direction.NONE:
        return None
    return AcceptedStep(
        direction=direction, value=value, baseline_median=baseline,
        pct_change=_finite(raw.get("pct_change")), **names,
    )


def _unjudged(raw: object) -> Unjudged | None:
    """Best-effort parser for an additive unjudged-cause value."""
    if raw is None:
        return None
    try:
        return Unjudged(raw)
    except (TypeError, ValueError):
        return None


_RELEASE_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _verdict_run_date(v: dict, g: dict) -> str | None:
    """A verdict's ``run_date``: the release its run measured.

    Reports written before failure and unjudged verdicts recorded it carry
    their run date there instead. Every verdict of a group is of tonight's
    run, whose release the group names, so such a verdict is given that
    release."""
    run_date = v.get("run_date")
    legacy = (
        Severity(v["severity"]) in (Severity.FAILURE, Severity.UNKNOWN)
        and run_date == v.get("run_id") == g.get("run_id")
    )
    release = _RELEASE_DATE.search(str(g.get("k4h_release") or ""))
    return release.group(0) if legacy and release else run_date


def from_json(data: dict) -> NightlyReport:
    """Rebuild a :class:`NightlyReport` from :func:`to_json` output (used by
    the dashboard when reading ``reports/{suite}/{night}/report.json`` off
    EOS)."""
    groups = []
    for g in data.get("groups", []):
        verdicts = [
            MetricVerdict(**{
                **{k: val for k, val in v.items() if k in _VERDICT_FIELDS},
                "run_date": _verdict_run_date(v, g),
                "severity": Severity(v["severity"]),
                "direction": Direction(v["direction"]),
                "history": _history(v.get("history")),
                "region_deltas": _region_deltas(v.get("region_deltas")),
                "event_profile": _event_profile(v.get("event_profile")),
                "component_deltas": _component_deltas(v.get("component_deltas")),
                "unjudged": _unjudged(v.get("unjudged")),
                "accepted_step": _accepted_step(v.get("accepted_step")),
            })
            for v in g.get("verdicts", [])
        ]
        groups.append(RunGroupReport(
            detector=g["detector"], platform=g["platform"], sample=g["sample"],
            k4h_release=g.get("k4h_release", ""), run_date=g.get("run_date", ""),
            run_id=g.get("run_id", ""), verdicts=verdicts,
            job_failures=list(g.get("job_failures", [])),
            notes=list(g.get("notes", [])),
            reliable=g.get("reliable"),
            github_run_url=g.get("github_run_url"),
            geometry_path=str(g.get("geometry_path") or ""),
            history_run_urls=tuple(g.get("history_run_urls") or ()),
        ))
    return NightlyReport(
        generated_at=data.get("generated_at", ""), groups=groups,
        night=str(data.get("night") or ""),
        suite=str(data.get("suite") or SIM),
    )
