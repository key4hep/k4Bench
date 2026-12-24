"""Blame's attribution of confirmed regressions, joined to each regression's
exact change window."""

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
    clean,
    obj,
    window_of,
)
from k4bench.blame.models import (
    BlameEntry,
    BlameReport,
    BlameSchemaError,
    WindowBlame,
    rank_group_key,
    sidecar_nights,
)
from k4bench.regression.models import MetricVerdict
from k4bench.regression.render import window_token


def get_blame(
    ctx: Context, suite: str, detector: str, night: str | None = None, sample: str | None = None,
    platform: str | None = None,
) -> dict:
    """Each confirmed regression joined to the blame entry that examined its
    exact window (:meth:`BlameReport.entry_for`, on the night
    :func:`sidecar_nights` names), grouped the way blame ranks them
    (:func:`rank_group_key`): a same-release window keeps its run window."""
    suite = ctx.suite(suite)
    night = ctx.night(suite, night)
    report = ctx.report(suite, night)
    verdicts = [
        v for g in report.groups if g.detector == detector
        and (not sample or g.sample == sample) and (not platform or g.platform == platform)
        for v in g.regressions
    ]
    if not verdicts:
        return {"suite": suite, "night": night, "detector": detector, "windows": [],
                "note": f"{detector} has no confirmed regression in the {night} report, so "
                        "nothing was blamed; get_regressions shows what was flagged."}
    windows: dict = {}
    for v, (entry, source) in zip(verdicts, blame_entries(ctx, suite, verdicts)):
        w = windows.setdefault(rank_group_key(v), {"regressions": [], "nights": set()})
        w["regressions"].append((v, entry))
        if entry is not None:
            w["nights"].add(source)
    out = [blame_window(key, w) for key, w in windows.items()]
    return {"suite": suite, "night": night, "detector": detector, "windows": out}


def blame_entries(
    ctx: Context, suite: str, verdicts: list[MetricVerdict],
) -> list[tuple[BlameEntry | None, str | None]]:
    """Each verdict's blame entry and the night it was read from: the entry
    that examined the verdict's exact window (:meth:`BlameReport.entry_for`)
    on the first night :func:`sidecar_nights` names that has one."""
    sidecars: dict[str, BlameReport | None] = {}

    def sidecar(n: str) -> BlameReport | None:
        if n not in sidecars:
            raw = ctx.store.blame(suite, n)
            try:
                sidecars[n] = BlameReport.from_json(raw) if raw else None
            except BlameSchemaError:
                sidecars[n] = None
        return sidecars[n]

    found = []
    for v in verdicts:
        entry, source = None, None
        for n in sidecar_nights(v):
            blame = sidecar(n)
            entry = blame.entry_for(v) if blame else None
            if entry is not None:
                source = n
                break
        found.append((entry, source))
    return found


def windows_digest(ctx: Context, suite: str, verdicts: list[MetricVerdict]) -> list[dict]:
    """A group's change windows, grouped as blame ranks them
    (:func:`rank_group_key`), each with its count and blame's verdict."""
    windows: dict = {}
    for v, (entry, _) in zip(verdicts, blame_entries(ctx, suite, verdicts)):
        w = windows.setdefault(rank_group_key(v), {"window": window_of(v), "entries": []})
        w["entries"].append(entry)
    return [
        {"window": w["window"], "n_confirmed": len(w["entries"]), "blame": blame_digest(w["entries"])}
        for w in windows.values()
    ]


def blame_digest(entries: list[BlameEntry | None]) -> dict:
    """A group's blame at a glance, for the night summary: how many of its
    regressions blame examined, what it judged them, and its top judged
    candidates (none when it withheld the ranking). :func:`get_blame`
    has the detail."""
    found = [e for e in entries if e is not None]
    if not found:
        return {"attributed": 0, "of": len(entries)}
    top: dict[str, dict] = {}
    if not any(e.discovery_incomplete for e in found):
        for e in found:
            best = next((c for c in e.candidates if c.ranked and not e.ruled_out_by(c)), None)
            if best is not None:
                top.setdefault(f"{best.repo}#{best.number}", {
                    "pr": f"{best.repo}#{best.number}", "score": best.score, "url": best.url,
                })
    return clean({
        "attributed": len(found), "of": len(entries),
        "assessments": dict(Counter(e.assessment.verdict for e in found if e.assessment)),
        "top_candidates": sorted(top.values(), key=lambda c: -c["score"])[:3],
        "ranking_withheld": any(e.discovery_incomplete for e in found) or None,
    })


def blame_window(key, window: dict) -> dict:
    """One change window's blame. Every metric of a window shares one ranking,
    so the first entry's candidates — in blame's own order, judged ones first —
    stand for all of them. What rules one out is each metric's own, so that is
    read over the whole window (:class:`~k4bench.blame.models.WindowBlame`)."""
    regressions: list[tuple[MetricVerdict, BlameEntry | None]] = window["regressions"]
    verdicts = [v for v, _ in regressions]
    entries = [entry for _, entry in regressions if entry is not None]
    row = {
        "sample": key.sample, "platform": key.platform,
        "window": window_token(key.base_release, key.onset_release,
                               key.base_run_id, key.onset_run_id),
        "n_regressions": len(verdicts), "n_attributed": len(entries),
        "metrics": dict(Counter(v.metric for v in verdicts).most_common(6)),
        "blame_night": sorted(window["nights"]),
    }
    if not entries:
        row["note"] = ("Not attributed: no blame entry examined this window (no blame for "
                       "its night, or blame could not attribute it).")
        return clean(row)
    first = entries[0]
    whole = WindowBlame(tuple(regressions))
    examples: list[dict] = []
    for e in entries:
        if e.assessment and len(examples) < 3 and all(x["reason"] != e.assessment.reason for x in examples):
            examples.append({"metric": e.metric, "label": e.label, "verdict": e.assessment.verdict,
                             "reason": e.assessment.reason[:400]})
    row.update({
        "assessments": dict(Counter(e.assessment.verdict for e in entries if e.assessment)),
        "assessment_examples": examples,
        "ranking_withheld": (
            "The candidate set or its file evidence is incomplete, so blame did not rank it: "
            "do not name a most likely candidate."
        ) if any(e.discovery_incomplete for e in entries) else None,
        "candidates": [clean({
            "pr": f"{c.repo}#{c.number}", "title": c.title, "url": c.url, "author": c.author,
            "merged_at": c.merged_at, "ranked": c.ranked, "score": c.score if c.ranked else None,
            "why": c.description[:300], "against": c.against[:300],
            "ruled_out_by": list(whole.ruled_out_by(c)),
        }) for c in first.candidates[:6]],
        "repos_changed": [clean({
            "package": r.package, "status": r.status, "compare": r.compare_url,
            "n_candidates": len(r.candidates),
        }) for r in first.repos[:15]],
        "likely_external": whole.likely_external or None,
        "external_changes": [
            {"name": x.name, "kind": x.kind, "before": x.before, "after": x.after}
            for x in first.external_changes[:15]
        ],
        "n_unchanged_repos": first.n_unchanged,
    })
    return clean(row)


BLAME = Tool(
    "get_blame",
    "Blame attribution for one detector's confirmed regressions on a night, one entry "
    "per change window: whether the change looks real or like noise, the pull requests "
    "most likely to have caused it (scored 0-100, or unranked when the candidate set "
    "is incomplete), the repositories that moved and the recorded external changes. `likely_external` "
    "marks a window none of whose pull requests is a plausible cause while an external "
    "change (ROOT, Geant4, …) was recorded. A candidate with `ruled_out_by` is not a "
    "plausible cause of any of the window's regressions, whatever it scored: those scopes "
    "took the same steps without its package.",
    obj({"suite": SUITE, "night": NIGHT, "detector": DETECTOR, "sample": SAMPLE,
          "platform": PLATFORM}, ["suite", "detector"]),
    lambda a: f"Checking blame for {a.get('detector', '')}",
    get_blame,
)
