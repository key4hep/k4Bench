"""Tools answering from the nightly reports: which nights exist, what one
flagged, a detector's flagged metrics, and one metric across nights."""

from __future__ import annotations

from collections import Counter

from chat.tools.base import (
    DETECTOR,
    NIGHT,
    PLATFORM,
    SAMPLE,
    SUITE,
    Context,
    Tool,
    ToolError,
    clean,
    group_name,
    obj,
    pct,
    rounded,
    val,
    window_of,
)
from chat.tables import release_of
from chat.tools.blame import windows_digest
from k4bench.regression.models import MetricVerdict
from k4bench.regression.render import regression_href, window_href


MAX_VERDICT_ROWS = 40
_SEVERITIES = frozenset({"CONFIRMED", "WATCH", "FAILURE", "ALL_FLAGGED"})
#: Each night is a whole parsed report held in the dashboard's cache.
MAX_HISTORY_NIGHTS = 14


def list_report_nights(ctx: Context, suite: str, limit: int = 14) -> dict:
    nights = ctx.store.report_nights(ctx.suite(suite))
    return {"suite": suite, "nights": nights[: max(1, min(int(limit), 120))],
            "total": len(nights)}


def get_night_summary(ctx: Context, suite: str, night: str | None = None) -> dict:
    suite = ctx.suite(suite)
    night = ctx.night(suite, night)
    report = ctx.report(suite, night)
    groups = []
    for g in report.groups:
        regs = g.regressions
        if not regs:
            continue
        biggest = sorted(regs, key=lambda v: -abs(v.pct_change or 0))
        groups.append({
            "detector": g.detector, "platform": g.platform, "sample": g.sample,
            "release": release_of(g), "n_confirmed": len(regs), "n_new": len(g.new_regressions),
            "directions": dict(Counter(val(v.direction) for v in regs)),
            "metrics": dict(Counter(v.metric for v in regs).most_common(8)),
            "largest": [brief(v) for v in biggest[:5]],
            "windows": windows_digest(ctx, suite, regs),
        })
    failures = [
        {"detector": g.detector, "platform": g.platform, "sample": g.sample, "failure": msg[:300]}
        for g, msg in report.job_failures[:20]
    ]
    return clean({
        "suite": suite, "night": night,
        "dashboard": ctx.link(suite, tab="Overview", view="Nightly Report", report=night),
        "counts": {
            "groups": len(report.groups),
            "confirmed": len(report.regressions),
            "new": len(report.new_regressions),
            "reconfirmed": len(report.reconfirmed_regressions),
            "watches": len(report.watches),
            "failures": len(report.failures),
            "job_failures": len(report.job_failures),
        },
        "confirmed_by_group": groups,
        "job_failures": failures,
        "unreliable_groups": [group_name(g) for g in report.groups if g.reliable is False],
        "unread_groups": [group_name(g) for g in report.groups if getattr(g, "unread", False)],
    })


def get_regressions(
    ctx: Context, suite: str, detector: str, night: str | None = None, sample: str | None = None,
    platform: str | None = None, metric: str | None = None, severity: str = "CONFIRMED",
) -> dict:
    suite = ctx.suite(suite)
    night = ctx.night(suite, night)
    report = ctx.report(suite, night)
    groups = [
        g for g in report.groups if g.detector == detector
        and (not sample or g.sample == sample) and (not platform or g.platform == platform)
    ]
    if not groups:
        known = sorted({g.detector for g in report.groups})
        raise ToolError(f"{detector} has no matching run group in the {night} report; detectors: {known}")
    severity = str(severity).upper()
    if severity not in _SEVERITIES:
        raise ToolError(f"severity must be one of {sorted(_SEVERITIES)}")
    wanted = {"ALL_FLAGGED": {"CONFIRMED", "WATCH", "FAILURE"}}.get(severity, {severity})
    rows = [
        (g, v) for g in groups for v in g.verdicts
        if val(v.severity) in wanted and (not metric or v.metric == metric)
    ]
    rows.sort(key=lambda gv: -abs(gv[1].pct_change or 0))
    detail = len(rows) <= 3
    out = []
    for g, v in rows[:MAX_VERDICT_ROWS]:
        row = clean({
            **brief(v), "sample": v.sample, "platform": v.platform,
            "severity": val(v.severity), "direction": val(v.direction),
            "value": rounded(v.value), "baseline_median": rounded(v.baseline_median),
            "window": window_of(v), "reason": (v.reason or "")[:400],
            "dashboard": verdict_link(ctx, suite, night, v, g.k4h_release),
        })
        if detail:
            row.update(clean({
                "history": [clean({
                    "release": p.run_date, "platform": p.platform, "value": rounded(p.value),
                    "severity": val(p.severity), "n_judged": p.n_judged,
                    "hosts": [h.name for h in p.hosts],
                }) for p in v.history[-12:]],
                "region_deltas": [clean({"region": r.region, "delta": rounded(r.delta)})
                                  for r in v.region_deltas[:6]],
                "component_deltas": [clean({
                    "component": c.component, "package": c.package, "delta": rounded(c.delta),
                    "instructions_change": rounded(c.instructions_change),
                }) for c in v.component_deltas[:6]],
            }))
        out.append(row)
    return clean({
        "suite": suite, "night": night, "detector": detector,
        "groups": [{"sample": g.sample, "platform": g.platform, "release": release_of(g),
                    "reliable": g.reliable, "job_failures": g.job_failures[:5],
                    "notes": g.notes[:5], "ci_run": g.github_run_url} for g in groups],
        "n_matching": len(rows), "verdicts": out,
    })


_NOT_MEASURED = "not measured"


def get_metric_history(
    ctx: Context, suite: str, detector: str, sample: str, metric: str, label: str = "baseline",
    sub_detector: str | None = None, platform: str | None = None, nights: int = 7,
    until: str | None = None,
) -> dict:
    suite = ctx.suite(suite)
    all_nights = ctx.store.report_nights(suite)
    start = all_nights.index(ctx.night(suite, until))
    chosen = all_nights[start: start + max(1, min(int(nights), MAX_HISTORY_NIGHTS))]
    series: dict[str, list[dict]] = {}
    no_run: list[str] = []
    unreadable: list[str] = []
    reports = ctx.store.read_reports(suite, tuple(chosen))
    if not reports:
        raise ToolError(f"none of the {suite} reports {list(chosen)} could be read")
    for night in reversed(chosen):
        report = reports.get(night)
        if report is None:
            # Not read: whether the group ran that night is unknown.
            unreadable.append(night)
            continue
        matched = [
            g for g in report.groups
            if g.detector == detector and g.sample == sample
            and (not platform or g.platform == platform)
        ]
        if not matched:
            no_run.append(night)
        for g in matched:
            v = next((
                v for v in g.verdicts
                if v.metric == metric and v.label == label
                and (v.sub_detector or None) == (sub_detector or None)
            ), None)
            if v is not None:
                point = {
                    "night": night, "release": v.run_date, "value": rounded(v.value),
                    "baseline_median": rounded(v.baseline_median), "change": pct(v.pct_change),
                    "severity": val(v.severity), "note": (v.reason or "")[:160],
                }
            else:
                # The group ran but has no value: say why, so a gap is
                # never read as a night without a report.
                why = g.job_failures[:1] or g.notes[:1] or [_NOT_MEASURED]
                point = {"night": night, "release": release_of(g), "missing": why[0][:200]}
            series.setdefault(g.platform, []).append(clean(point))
    points = [p for pts in series.values() for p in pts]
    # Nothing measured and nothing that says why: most likely a name that
    # does not exist, rather than a series that failed every night.
    if all(p.get("missing") == _NOT_MEASURED for p in points):
        raise ToolError(
            f"no {metric} verdict for {detector}/{sample}/{label} in those nights; check the "
            "names with get_regressions or get_night_summary"
        )
    return clean({
        "suite": suite, "detector": detector, "sample": sample, "label": label,
        "metric": metric, "sub_detector": sub_detector,
        "series": [{"platform": p, "points": pts} for p, pts in sorted(series.items())],
        "nights_without_this_group": no_run,
        "nights_not_read": unreadable,
        "note": "Each platform is a separate series with its own baseline."
        if len(series) > 1 else None,
    })


def brief(v: MetricVerdict) -> dict:
    return clean({
        "label": v.label, "metric": v.metric, "sub_detector": v.sub_detector,
        "change": pct(v.pct_change), "z": rounded(v.z_score),
    })


def verdict_link(ctx: Context, suite: str, night: str, v: MetricVerdict, stack: str) -> str | None:
    """The view that answers "did my change do this?" for *v*, chosen as the
    pull-request comments choose it: its Stack Changes diff with the metric
    pinned, else — a window inside one release, or one across a platform
    or detector switch — the Regressions view on its exact window."""
    return regression_href(
        ctx.page(suite), verdict=v,
        base_release=v.last_accepted_run_date, onset_release=v.onset_run_date,
    ) or window_href(
        ctx.page(suite), detector=v.detector, platform=v.platform, sample=v.sample,
        base_release=v.last_accepted_run_date, onset_release=v.onset_run_date,
        base_run=v.last_accepted_run_id, onset_run=v.onset_run_id,
        stack=stack, report_night=night,
    )


LIST_REPORT_NIGHTS = Tool(
    "list_report_nights",
    "The nights that have a nightly regression report, newest first.",
    obj({"suite": SUITE, "limit": {"type": "integer", "description": "default 14"}}, ["suite"]),
    lambda a: f"Listing {a.get('suite', '')} report nights",
    list_report_nights,
)


NIGHT_SUMMARY = Tool(
    "get_night_summary",
    "One nightly report at a glance: counts, the confirmed regressions grouped by "
    "detector and sample with their largest changes, change windows and blame's verdict "
    "(real or likely noise, top candidates), job failures, and unreliable or unread "
    "groups.",
    obj({"suite": SUITE, "night": NIGHT}, ["suite"]),
    lambda a: f"Reading the {a.get('suite', '')} report for {a.get('night') or 'the latest night'}",
    get_night_summary,
)


REGRESSIONS = Tool(
    "get_regressions",
    "Detailed flagged metrics of one detector on one night: value, baseline, change, "
    "z-score, change window, the engine's reason and a dashboard link. With a metric, "
    "also its release-level history and where inside the detector or job it moved.",
    obj({
        "suite": SUITE, "night": NIGHT, "detector": DETECTOR, "sample": SAMPLE,
        "platform": PLATFORM,
        "metric": {"type": "string", "description": "e.g. wall_time_s, peak_vmem_mb"},
        "severity": {"type": "string", "enum": ["CONFIRMED", "WATCH", "FAILURE", "ALL_FLAGGED"],
                     "description": "default CONFIRMED"},
    }, ["suite", "detector"]),
    lambda a: f"Reading flagged metrics of {a.get('detector', '')}",
    get_regressions,
)


METRIC_HISTORY = Tool(
    "get_metric_history",
    "One metric's value and verdict on each of the last nights' reports, to see a "
    "trend, a step, or noise: one series per platform, since platforms have separate "
    "baselines. Reads one report per night, so ask for few nights.",
    obj({
        "suite": SUITE, "detector": DETECTOR, "sample": SAMPLE, "platform": PLATFORM,
        "metric": {"type": "string"},
        "label": {"type": "string", "description": "benchmark config, default 'baseline'"},
        "sub_detector": {"type": "string"},
        "nights": {"type": "integer", "description": f"default 7, at most {MAX_HISTORY_NIGHTS}"},
        "until": {"type": "string", "description": "last night YYYY-MM-DD, default latest"},
    }, ["suite", "detector", "sample", "metric"]),
    lambda a: f"Reading the history of {a.get('metric', '')} for {a.get('detector', '')}",
    get_metric_history,
)
