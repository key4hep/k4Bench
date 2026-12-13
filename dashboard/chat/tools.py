"""The chat's tools: read-only questions to the run store.

Two kinds, because two kinds of question come up:

* **Curated** tools answer the common questions from the parsed nightly
  reports, the blame sidecars and the stack provenance, compactly and with the
  dashboard's own deep links — what a night flagged, why, what changed in the
  stack. They read through the dashboard's caches, so a night the viewer has
  open costs nothing more.
* **Store** tools reach everything else on the store: list any directory, read
  any file — a slice of a JSON document, a grep of a log, the head of a CSV.
  Bounded in size, never executing anything.

Every tool returns a JSON-serialisable dict; :meth:`Toolbox.run` turns it into
the text the model reads, and turns a failure into an error the model can act
on rather than an exception.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from k4bench.blame.models import (
    BlameEntry,
    BlameReport,
    BlameSchemaError,
    rank_group_key,
    sidecar_nights,
)
from k4bench.layout import RECO, SIM, SUITES
from k4bench.provenance.diff import diff_release_stacks
from k4bench.provenance.stack import StackSnapshot
from k4bench.regression.models import MetricVerdict, NightlyReport
from k4bench.regression.render import (
    dashboard_link,
    regression_href,
    suite_page_url,
    window_href,
    window_token,
)

#: The most text one tool result may hand the model.
MAX_RESULT_CHARS = 20_000
#: The most bytes read of one store file: whole JSON documents up to this
#: size can be sliced; larger ones, and text, are read only this far.
MAX_FILE_BYTES = 16 * 1024 * 1024
#: Bytes read of a text file when only its head is wanted.
TEXT_HEAD_BYTES = 2 * 1024 * 1024
MAX_GREP_LINES = 80
#: A grep looks for at most this many plain strings, in at most this much of
#: each line: plain strings, because the pattern comes from a model anyone can
#: talk to, and a pathological regular expression would stall the dashboard.
MAX_GREP_TERMS = 8
MAX_GREP_LINE_CHARS = 2000
MAX_LISTING = 200
MAX_VERDICT_ROWS = 40
_SEVERITIES = frozenset({"CONFIRMED", "WATCH", "FAILURE", "ALL_FLAGGED"})
#: Each night is a whole parsed report held in the dashboard's cache.
MAX_HISTORY_NIGHTS = 14

_SAFE_PATH = re.compile(r"^[A-Za-z0-9._\-+=@,/]*$")


class ToolError(Exception):
    """A question the store cannot answer as asked; the message says why."""


class StoreAccess(Protocol):
    """The store as the tools read it (the dashboard's cached readers)."""

    def report_nights(self, suite: str) -> list[str]: ...  # newest first
    def report(self, suite: str, night: str) -> NightlyReport | None: ...
    def blame(self, suite: str, night: str) -> dict | None: ...
    def stack(
        self, suite: str, platform: str, release: str, detector: str | None, sample: str | None,
    ) -> StackSnapshot | None: ...
    def packages(self, suite: str, platform: str, release: str) -> dict | None: ...
    def releases(self, suite: str, platform: str) -> list[str]: ...  # newest first
    def list_dir(self, path: str) -> tuple[list[str], list[str]]: ...
    def read_file(self, path: str, max_bytes: int) -> tuple[bytes, bool]: ...


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    #: The status line shown while it runs, from its arguments.
    label: Callable[[dict], str]

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters,
        }}


def _obj(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


_SUITE = {"type": "string", "enum": list(SUITES), "description": "sim (ddsim) or reco (k4run)"}
_NIGHT = {"type": "string", "description": "Report night YYYY-MM-DD, or 'latest'"}
_DETECTOR = {"type": "string", "description": "Detector config, e.g. ALLEGRO_o1_v03"}
_SAMPLE = {"type": "string", "description": "Sample, e.g. single_e-_10GeV or p8_ee_Zbb_ecm91"}
_RELEASE = {"type": "string", "description": "Key4hep release date YYYY-MM-DD"}
_PLATFORM = {"type": "string", "description": "e.g. x86_64-el9-gcc16-opt; default: every platform"}

TOOLS: tuple[Tool, ...] = (
    Tool(
        "get_current_view",
        "What the viewer currently has open on the dashboard: page, section, detector, "
        "platform, sample, release, run, trend window and URL parameters. Call it when the "
        "question refers to 'this', 'here' or what they are looking at.",
        _obj({}), lambda a: "Looking at your current view",
    ),
    Tool(
        "list_report_nights",
        "The nights that have a nightly regression report, newest first.",
        _obj({"suite": _SUITE, "limit": {"type": "integer", "description": "default 14"}}, ["suite"]),
        lambda a: f"Listing {a.get('suite', '')} report nights",
    ),
    Tool(
        "get_night_summary",
        "One nightly report at a glance: counts, the confirmed regressions grouped by "
        "detector and sample with their largest changes, change windows and blame's verdict "
        "(real or likely noise, top candidates), job failures, and unreliable or unread "
        "groups.",
        _obj({"suite": _SUITE, "night": _NIGHT}, ["suite"]),
        lambda a: f"Reading the {a.get('suite', '')} report for {a.get('night') or 'the latest night'}",
    ),
    Tool(
        "get_regressions",
        "Detailed flagged metrics of one detector on one night: value, baseline, change, "
        "z-score, change window, the engine's reason and a dashboard link. With a metric, "
        "also its release-level history and where inside the detector or job it moved.",
        _obj({
            "suite": _SUITE, "night": _NIGHT, "detector": _DETECTOR, "sample": _SAMPLE,
            "platform": _PLATFORM,
            "metric": {"type": "string", "description": "e.g. wall_time_s, peak_vmem_mb"},
            "severity": {"type": "string", "enum": ["CONFIRMED", "WATCH", "FAILURE", "ALL_FLAGGED"],
                         "description": "default CONFIRMED"},
        }, ["suite", "detector"]),
        lambda a: f"Reading flagged metrics of {a.get('detector', '')}",
    ),
    Tool(
        "get_blame",
        "Blame attribution for one detector's confirmed regressions on a night, one entry "
        "per change window: whether the change looks real or like noise, the pull requests "
        "most likely to have caused it (scored 0-100, or unranked when the candidate set "
        "is incomplete), the repositories that moved and the recorded external changes.",
        _obj({"suite": _SUITE, "night": _NIGHT, "detector": _DETECTOR, "sample": _SAMPLE,
              "platform": _PLATFORM}, ["suite", "detector"]),
        lambda a: f"Checking blame for {a.get('detector', '')}",
    ),
    Tool(
        "get_metric_history",
        "One metric's value and verdict on each of the last nights' reports, to see a "
        "trend, a step, or noise: one series per platform, since platforms have separate "
        "baselines. Reads one report per night, so ask for few nights.",
        _obj({
            "suite": _SUITE, "detector": _DETECTOR, "sample": _SAMPLE, "platform": _PLATFORM,
            "metric": {"type": "string"},
            "label": {"type": "string", "description": "benchmark config, default 'baseline'"},
            "sub_detector": {"type": "string"},
            "nights": {"type": "integer", "description": f"default 7, at most {MAX_HISTORY_NIGHTS}"},
            "until": {"type": "string", "description": "last night YYYY-MM-DD, default latest"},
        }, ["suite", "detector", "sample", "metric"]),
        lambda a: f"Reading the history of {a.get('metric', '')} for {a.get('detector', '')}",
    ),
    Tool(
        "get_stack_changes",
        "What changed in the Key4hep stack between two releases on a platform: package "
        "versions and commits, externals such as Geant4 and ROOT, and, with a detector and "
        "sample, whether the benchmark loads each changed package.",
        _obj({
            "suite": _SUITE, "platform": {"type": "string"},
            "base_release": _RELEASE, "head_release": _RELEASE,
            "detector": _DETECTOR, "sample": _SAMPLE,
        }, ["suite", "platform", "base_release", "head_release"]),
        lambda a: f"Comparing the stacks {a.get('base_release', '')} → {a.get('head_release', '')}",
    ),
    Tool(
        "browse_store",
        "List one directory of the run store. Layout: "
        "runs/{suite}/{concept}/{detector}/{platform}/{stack}/{sample}/{date}/, "
        "reports/{suite}/{night}/, reproducers/{suite}/, inputs/{suite}/{concept}/{detector}/. "
        "Listings can take up to 30 s; prefer the curated tools when they answer.",
        _obj({"path": {"type": "string", "description": "store-relative, '' for the root"}}),
        lambda a: f"Listing {a.get('path') or 'the store root'}",
    ),
    Tool(
        "read_store_file",
        "Read one store file. JSON: give json_path (e.g. 'groups.0.verdicts.3') to select a "
        "part; a large selection comes back as an outline to drill into. Text and logs: give "
        "grep for the lines containing it (plain text, case-insensitive; separate "
        "alternatives with |, e.g. 'G4Exception|FATAL'), else the head comes back.",
        _obj({
            "path": {"type": "string"},
            "json_path": {"type": "string"},
            "grep": {"type": "string"},
            "max_chars": {"type": "integer", "description": "default 8000"},
        }, ["path"]),
        lambda a: f"Reading {a.get('path', '')}",
    ),
)

_BY_NAME = {t.name: t for t in TOOLS}


class Toolbox:
    def __init__(
        self, store: StoreAccess, *, dashboard_url: str,
        view: Callable[[], dict | None] = lambda: None,
    ):
        self.store = store
        self.dashboard_url = dashboard_url
        self.view = view

    @property
    def schemas(self) -> list[dict]:
        return [t.schema() for t in TOOLS]

    def label(self, name: str, args: dict) -> str:
        tool = _BY_NAME.get(name)
        try:
            return tool.label(args) if tool else f"Calling {name}"
        except Exception:  # noqa: BLE001 - a label must never break a turn
            return f"Calling {name}"

    def run(self, name: str, arguments: str | dict) -> tuple[str, bool]:
        """The tool's result as text for the model, and whether it succeeded."""
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else dict(arguments)
            if not isinstance(args, dict):
                raise ToolError("arguments must be a JSON object")
            if name not in _BY_NAME:
                raise ToolError(f"unknown tool {name!r}")
            result = getattr(self, f"_{name}")(**args)
            ok = True
        except ToolError as exc:
            result, ok = {"error": str(exc)}, False
        except TypeError as exc:
            result, ok = {"error": f"bad arguments: {exc}"}, False
        except ValueError as exc:
            result, ok = {"error": f"could not read that: {exc}"}, False
        except Exception as exc:  # noqa: BLE001 - the model gets the failure, the viewer an answer
            result, ok = {"error": f"{type(exc).__name__}: {exc}"}, False
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + " …[cut: result too long, ask for less]"
        return text, ok

    # ── shared helpers ───────────────────────────────────────────────────────

    def _suite(self, suite: str) -> str:
        if suite not in SUITES:
            raise ToolError(f"suite must be one of {list(SUITES)}")
        return suite

    def _night(self, suite: str, night: str | None) -> str:
        nights = self.store.report_nights(suite)
        if not nights:
            raise ToolError(f"no {suite} reports exist yet")
        if not night or night == "latest":
            return nights[0]
        if night not in nights:
            raise ToolError(f"no {suite} report for {night}; the latest nights are {nights[:10]}")
        return night

    def _report(self, suite: str, night: str) -> NightlyReport:
        report = self.store.report(suite, night)
        if report is None:
            raise ToolError(f"the {suite} report for {night} could not be read")
        return report

    def _page(self, suite: str) -> str:
        return suite_page_url(self.dashboard_url, suite)

    def _link(self, suite: str, **params: str) -> str:
        return dashboard_link(self._page(suite), **params)

    @staticmethod
    def _brief(v: MetricVerdict) -> dict:
        return _clean({
            "label": v.label, "metric": v.metric, "sub_detector": v.sub_detector,
            "change": _pct(v.pct_change), "z": _round(v.z_score),
        })

    def _verdict_link(self, suite: str, night: str, v: MetricVerdict, stack: str) -> str | None:
        """The view that answers "did my change do this?" for *v*, chosen as the
        pull-request comments choose it: its Stack Changes diff with the metric
        pinned, else — a window inside one release, or one across a platform
        or detector switch — the Regressions view on its exact window."""
        return regression_href(
            self._page(suite), verdict=v,
            base_release=v.last_accepted_run_date, onset_release=v.onset_run_date,
        ) or window_href(
            self._page(suite), detector=v.detector, platform=v.platform, sample=v.sample,
            base_release=v.last_accepted_run_date, onset_release=v.onset_run_date,
            base_run=v.last_accepted_run_id, onset_run=v.onset_run_id,
            stack=stack, report_night=night,
        )

    def _windows_digest(self, suite: str, verdicts: list[MetricVerdict]) -> list[dict]:
        """A group's change windows, grouped as blame ranks them
        (:func:`rank_group_key`), each with its count and blame's verdict."""
        windows: dict = {}
        for v, (entry, _) in zip(verdicts, self._blame_entries(suite, verdicts)):
            w = windows.setdefault(rank_group_key(v), {"window": _window(v), "entries": []})
            w["entries"].append(entry)
        return [
            {"window": w["window"], "n_confirmed": len(w["entries"]), "blame": _blame_digest(w["entries"])}
            for w in windows.values()
        ]

    # ── curated tools ────────────────────────────────────────────────────────

    def _get_current_view(self) -> dict:
        view = self.view()
        if not view:
            return {"view": None, "note": "The viewer has no dashboard page open yet."}
        return {"view": view}

    def _list_report_nights(self, suite: str, limit: int = 14) -> dict:
        nights = self.store.report_nights(self._suite(suite))
        return {"suite": suite, "nights": nights[: max(1, min(int(limit), 120))],
                "total": len(nights)}

    def _get_night_summary(self, suite: str, night: str | None = None) -> dict:
        suite = self._suite(suite)
        night = self._night(suite, night)
        report = self._report(suite, night)
        groups = []
        for g in report.groups:
            regs = g.regressions
            if not regs:
                continue
            biggest = sorted(regs, key=lambda v: -abs(v.pct_change or 0))
            groups.append({
                "detector": g.detector, "platform": g.platform, "sample": g.sample,
                "release": g.run_date, "n_confirmed": len(regs), "n_new": len(g.new_regressions),
                "directions": dict(Counter(_val(v.direction) for v in regs)),
                "metrics": dict(Counter(v.metric for v in regs).most_common(8)),
                "largest": [self._brief(v) for v in biggest[:5]],
                "windows": self._windows_digest(suite, regs),
            })
        failures = [
            {"detector": g.detector, "platform": g.platform, "sample": g.sample, "failure": msg[:300]}
            for g, msg in report.job_failures[:20]
        ]
        return _clean({
            "suite": suite, "night": night,
            "dashboard": self._link(suite, tab="Overview", view="Nightly Report", report=night),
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
            "unreliable_groups": [_group_name(g) for g in report.groups if g.reliable is False],
            "unread_groups": [_group_name(g) for g in report.groups if getattr(g, "unread", False)],
        })

    def _get_regressions(
        self, suite: str, detector: str, night: str | None = None, sample: str | None = None,
        platform: str | None = None, metric: str | None = None, severity: str = "CONFIRMED",
    ) -> dict:
        suite = self._suite(suite)
        night = self._night(suite, night)
        report = self._report(suite, night)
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
            if _val(v.severity) in wanted and (not metric or v.metric == metric)
        ]
        rows.sort(key=lambda gv: -abs(gv[1].pct_change or 0))
        detail = len(rows) <= 3
        out = []
        for g, v in rows[:MAX_VERDICT_ROWS]:
            row = _clean({
                **self._brief(v), "sample": v.sample, "platform": v.platform,
                "severity": _val(v.severity), "direction": _val(v.direction),
                "value": _round(v.value), "baseline_median": _round(v.baseline_median),
                "window": _window(v), "reason": (v.reason or "")[:400],
                "dashboard": self._verdict_link(suite, night, v, g.k4h_release),
            })
            if detail:
                row.update(_clean({
                    "history": [_clean({
                        "release": p.run_date, "platform": p.platform, "value": _round(p.value),
                        "severity": _val(p.severity), "n_judged": p.n_judged,
                        "hosts": [h.name for h in p.hosts],
                    }) for p in v.history[-12:]],
                    "region_deltas": [_clean({"region": r.region, "delta": _round(r.delta)})
                                      for r in v.region_deltas[:6]],
                    "component_deltas": [_clean({
                        "component": c.component, "package": c.package, "delta": _round(c.delta),
                        "instructions_change": _round(c.instructions_change),
                    }) for c in v.component_deltas[:6]],
                }))
            out.append(row)
        return _clean({
            "suite": suite, "night": night, "detector": detector,
            "groups": [{"sample": g.sample, "platform": g.platform, "release": g.run_date,
                        "reliable": g.reliable, "job_failures": g.job_failures[:5],
                        "notes": g.notes[:5], "ci_run": g.github_run_url} for g in groups],
            "n_matching": len(rows), "verdicts": out,
        })

    def _get_blame(
        self, suite: str, detector: str, night: str | None = None, sample: str | None = None,
        platform: str | None = None,
    ) -> dict:
        """Each confirmed regression joined to the blame entry that examined its
        exact window (:meth:`BlameReport.entry_for`, on the night
        :func:`sidecar_nights` names), grouped the way blame ranks them
        (:func:`rank_group_key`): a same-release window keeps its run window."""
        suite = self._suite(suite)
        night = self._night(suite, night)
        report = self._report(suite, night)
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
        for v, (entry, source) in zip(verdicts, self._blame_entries(suite, verdicts)):
            w = windows.setdefault(rank_group_key(v), {"verdicts": [], "entries": [], "nights": set()})
            w["verdicts"].append(v)
            if entry is not None:
                w["entries"].append(entry)
                w["nights"].add(source)
        out = [_blame_window(key, w) for key, w in windows.items()]
        return {"suite": suite, "night": night, "detector": detector, "windows": out}

    def _blame_entries(
        self, suite: str, verdicts: list[MetricVerdict],
    ) -> list[tuple[BlameEntry | None, str | None]]:
        """Each verdict's blame entry and the night it was read from: the entry
        that examined the verdict's exact window (:meth:`BlameReport.entry_for`)
        on the first night :func:`sidecar_nights` names that has one."""
        sidecars: dict[str, BlameReport | None] = {}

        def sidecar(n: str) -> BlameReport | None:
            if n not in sidecars:
                raw = self.store.blame(suite, n)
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

    def _get_metric_history(
        self, suite: str, detector: str, sample: str, metric: str, label: str = "baseline",
        sub_detector: str | None = None, platform: str | None = None, nights: int = 7,
        until: str | None = None,
    ) -> dict:
        suite = self._suite(suite)
        all_nights = self.store.report_nights(suite)
        start = all_nights.index(self._night(suite, until))
        chosen = all_nights[start: start + max(1, min(int(nights), MAX_HISTORY_NIGHTS))]
        series: dict[str, list[dict]] = {}
        for night in reversed(chosen):
            report = self.store.report(suite, night)
            for g in report.groups if report else []:
                if g.detector != detector or g.sample != sample or (platform and g.platform != platform):
                    continue
                v = next((
                    v for v in g.verdicts
                    if v.metric == metric and v.label == label
                    and (v.sub_detector or None) == (sub_detector or None)
                ), None)
                if v is not None:
                    series.setdefault(g.platform, []).append(_clean({
                        "night": night, "release": v.run_date, "value": _round(v.value),
                        "baseline_median": _round(v.baseline_median), "change": _pct(v.pct_change),
                        "severity": _val(v.severity), "note": (v.reason or "")[:160],
                    }))
        if not series:
            raise ToolError(
                f"no {metric} verdict for {detector}/{sample}/{label} in those nights; check the "
                "names with get_regressions or get_night_summary"
            )
        return _clean({
            "suite": suite, "detector": detector, "sample": sample, "label": label,
            "metric": metric, "sub_detector": sub_detector,
            "series": [{"platform": p, "points": pts} for p, pts in sorted(series.items())],
            "note": "Each platform is a separate series with its own baseline."
            if len(series) > 1 else None,
        })

    def _get_stack_changes(
        self, suite: str, platform: str, base_release: str, head_release: str,
        detector: str | None = None, sample: str | None = None,
    ) -> dict:
        """The Stack Changes view's own comparison (:func:`diff_release_stacks`):
        whole measured stacks only when both ends were captured completely."""
        suite = self._suite(suite)
        snapshots = [self.store.stack(suite, platform, r, detector, sample)
                     for r in (base_release, head_release)]
        packages = [
            snap.packages if snap is not None else self.store.packages(suite, platform, r)
            for snap, r in zip(snapshots, (base_release, head_release))
        ]
        missing = [r for r, p in zip((base_release, head_release), packages) if not p]
        if missing:
            known = self.store.releases(suite, platform)
            if not known:
                raise ToolError(f"{suite} has benchmarked no release on {platform}")
            raise ToolError(
                f"no recorded stack for release(s) {missing} on {platform}; the releases "
                f"benchmarked there, newest first, start {known[:12]}"
            )
        diff = diff_release_stacks(*packages, *snapshots)
        if diff.measured:
            parts = ["package versions and commits", "externals such as Geant4 and ROOT"]
            parts += [{"datasets": "Geant4 datasets", "os": "the OS"}[c] for c in diff.covered]
            source = "measured stacks: " + ", ".join(parts)
            missing_parts = [{"datasets": "Geant4 datasets", "os": "the OS"}[c]
                             for c in ("datasets", "os") if c not in diff.covered]
            if missing_parts:
                source += f" ({' and '.join(missing_parts)} not recorded at both ends, not compared)"
        else:
            uncaptured = [r for r, snap in zip((base_release, head_release), snapshots)
                          if snap is None or not snap.complete]
            source = (f"tracked git commits only: the measured stack of {', '.join(uncaptured)} "
                      "was not captured whole, so versions, externals such as Geant4 and ROOT, "
                      "and datasets were not compared")
        if diff.unknown_revisions:
            source += (f"; {len(diff.unknown_revisions)} package(s) could not be compared, their "
                       "revision unrecorded at one end, so finding no change among the rest does "
                       "not show the stacks are identical")
        changes = sorted(diff.changes, key=lambda c: (c.loaded is not True, c.name))
        rows = [_clean({
            "package": c.name, "kind": c.kind, "before": c.base_value, "after": c.head_value,
            "loaded_by_benchmark": c.loaded, "repo": c.repo_url,
        }) for c in changes[:80]]
        params = {"tab": "Stack Changes", "platform": platform, "from": base_release, "to": head_release}
        if detector:
            params["detector"] = detector
        if sample:
            params["sample"] = sample
        return _clean({
            "suite": suite, "platform": platform, "base_release": base_release,
            "head_release": head_release, "source": source, "n_changes": len(changes),
            "not_compared": list(diff.unknown_revisions),
            "changes": rows, "dashboard": self._link(suite, **params),
        })

    # ── store tools ──────────────────────────────────────────────────────────

    def _browse_store(self, path: str = "") -> dict:
        path = _store_path(path)
        dirs, files = self.store.list_dir(path)
        return _clean({
            "path": path or "/", "directories": dirs[:MAX_LISTING], "files": files[:MAX_LISTING],
            "truncated": len(dirs) > MAX_LISTING or len(files) > MAX_LISTING or None,
        })

    def _read_store_file(
        self, path: str, json_path: str | None = None, grep: str | None = None,
        max_chars: int = 8000,
    ) -> dict:
        path = _store_path(path)
        if not path or path.endswith("/"):
            raise ToolError("give a file path; use browse_store for directories")
        max_chars = max(500, min(int(max_chars), MAX_RESULT_CHARS - 1000))
        is_json = path.endswith(".json")
        data, truncated = self.store.read_file(path, MAX_FILE_BYTES if (is_json or grep) else TEXT_HEAD_BYTES)
        if is_json:
            if truncated:
                raise ToolError(f"{path} is larger than {MAX_FILE_BYTES // 2**20} MB")
            doc = _select(json.loads(data), json_path)
            text = json.dumps(doc, ensure_ascii=False, default=str)
            if len(text) <= max_chars:
                return {"path": path, "json_path": json_path, "content": doc}
            return {"path": path, "json_path": json_path, "too_large_chars": len(text),
                    "outline": _outline(doc),
                    "hint": "select a smaller part with json_path, e.g. a key or a list index"}
        text = data.decode("utf-8", errors="replace")
        if grep:
            terms = [t.strip().lower() for t in grep.split("|") if t.strip()][:MAX_GREP_TERMS]
            if not terms:
                raise ToolError("grep needs some text to look for")
            n, hits = 0, []
            for i, line in enumerate(io.StringIO(text), 1):
                if any(t in line[:MAX_GREP_LINE_CHARS].lower() for t in terms):
                    n += 1
                    if len(hits) < MAX_GREP_LINES:
                        hits.append(f"{i}: {line.rstrip()[:300]}")
            return _clean({"path": path, "grep": terms, "n_matches": n,
                           "lines": hits, "file_truncated": truncated or None})
        lines = text.count("\n")
        return _clean({
            "path": path, "content": text[:max_chars],
            "shown_chars": min(len(text), max_chars), "lines_read": lines,
            "more": (truncated or len(text) > max_chars) or None,
        })


# ── helpers ──────────────────────────────────────────────────────────────────

def _val(x) -> str:
    return getattr(x, "value", x)


def _round(x, digits: int = 4):
    """*x* to *digits* significant figures: per-event times of a few hundred
    microseconds keep their value, which fixed decimals would round to zero."""
    if isinstance(x, float) and math.isfinite(x) and x != 0.0:
        return float(f"{x:.{digits}g}")
    return x


def _pct(x: float | None) -> str | None:
    return None if x is None else f"{x * 100:+.1f}%"


def _window(v: MetricVerdict) -> str:
    """*v*'s change window as the dashboard's ``?window=`` token
    (:func:`window_token`): ``BASE..ONSET``, run-qualified as
    ``REL..REL@RUN..RUN`` inside one release, ``..ONSET`` when open."""
    if not v.onset_run_date:
        return "none"
    return window_token(v.last_accepted_run_date, v.onset_run_date,
                        v.last_accepted_run_id, v.onset_run_id)


def _group_name(g) -> str:
    return f"{g.detector}/{g.platform}/{g.sample}"


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


def _blame_digest(entries: list[BlameEntry | None]) -> dict:
    """A group's blame at a glance, for the night summary: how many of its
    regressions blame examined, what it judged them, and its top judged
    candidates (none when it withheld the ranking). :meth:`Toolbox._get_blame`
    has the detail."""
    found = [e for e in entries if e is not None]
    if not found:
        return {"attributed": 0, "of": len(entries)}
    top: dict[str, dict] = {}
    if not any(e.discovery_incomplete for e in found):
        for e in found:
            best = next((c for c in e.candidates if c.ranked), None)
            if best is not None:
                top.setdefault(f"{best.repo}#{best.number}", {
                    "pr": f"{best.repo}#{best.number}", "score": best.score, "url": best.url,
                })
    return _clean({
        "attributed": len(found), "of": len(entries),
        "assessments": dict(Counter(e.assessment.verdict for e in found if e.assessment)),
        "top_candidates": sorted(top.values(), key=lambda c: -c["score"])[:3],
        "ranking_withheld": any(e.discovery_incomplete for e in found) or None,
    })


def _blame_window(key, window: dict) -> dict:
    """One change window's blame. Every metric of a window shares one ranking,
    so the first entry's candidates — in blame's own order, judged ones first —
    stand for all of them."""
    verdicts: list[MetricVerdict] = window["verdicts"]
    entries: list[BlameEntry] = window["entries"]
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
        return _clean(row)
    first = entries[0]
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
        "candidates": [_clean({
            "pr": f"{c.repo}#{c.number}", "title": c.title, "url": c.url, "author": c.author,
            "merged_at": c.merged_at, "ranked": c.ranked, "score": c.score if c.ranked else None,
            "why": c.description[:300], "against": c.against[:300],
        }) for c in first.candidates[:6]],
        "repos_changed": [_clean({
            "package": r.package, "status": r.status, "compare": r.compare_url,
            "n_candidates": len(r.candidates),
        }) for r in first.repos[:15]],
        "external_changes": [
            {"name": x.name, "kind": x.kind, "before": x.before, "after": x.after}
            for x in first.external_changes[:15]
        ],
        "n_unchanged_repos": first.n_unchanged,
    })
    return _clean(row)


def _store_path(raw: str | None) -> str:
    """A store-relative path, or :class:`ToolError` for one that leaves the store."""
    path = (raw or "").strip()
    path = re.sub(r"^https?://[^/]+/?", "", path).lstrip("/")
    if not _SAFE_PATH.match(path) or any(part in ("..", ".") for part in path.split("/")):
        raise ToolError(f"not a store path: {raw!r}")
    return path


def _select(doc, json_path: str | None):
    if not json_path:
        return doc
    parts = [p for p in re.split(r"[./]", json_path.replace("[", ".").replace("]", "")) if p]
    for part in parts:
        if isinstance(doc, list):
            try:
                doc = doc[int(part)]
            except (ValueError, IndexError) as exc:
                raise ToolError(f"{part!r} is not an index of a list of {len(doc)}") from exc
        elif isinstance(doc, dict):
            if part not in doc:
                raise ToolError(f"no key {part!r}; keys here: {list(doc)[:40]}")
            doc = doc[part]
        else:
            raise ToolError(f"cannot select {part!r} inside a {type(doc).__name__}")
    return doc


def _outline(doc, depth: int = 2):
    if isinstance(doc, dict):
        if depth == 0:
            return f"object with {len(doc)} keys"
        return {k: _outline(v, depth - 1) for k, v in list(doc.items())[:40]}
    if isinstance(doc, list):
        first = _outline(doc[0], depth - 1) if doc and depth else None
        return {"list_of": len(doc), "first": first} if first is not None else f"list of {len(doc)}"
    if isinstance(doc, str) and len(doc) > 80:
        return doc[:80] + "…"
    return doc


SUITE_NAMES = {SIM: "Simulation (ddsim)", RECO: "Reconstruction (k4run)"}
