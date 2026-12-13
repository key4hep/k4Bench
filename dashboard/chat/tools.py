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

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from k4bench.blame.models import BlameReport, BlameSchemaError
from k4bench.layout import RECO, SIM, SUITES
from k4bench.provenance.diff import diff_packages, diff_stacks
from k4bench.provenance.stack import StackSnapshot
from k4bench.regression.models import MetricVerdict, NightlyReport
from k4bench.regression.render import (
    dashboard_link,
    regression_href,
    suite_page_url,
)

#: The most text one tool result may hand the model.
MAX_RESULT_CHARS = 20_000
#: The most bytes read of one store file: whole JSON documents up to this
#: size can be sliced; larger ones, and text, are read only this far.
MAX_FILE_BYTES = 16 * 1024 * 1024
#: Bytes read of a text file when only its head is wanted.
TEXT_HEAD_BYTES = 2 * 1024 * 1024
MAX_GREP_LINES = 80
MAX_LISTING = 200
MAX_VERDICT_ROWS = 40
MAX_HISTORY_NIGHTS = 30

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
        "detector and sample with their largest changes and change windows, job failures, "
        "unreliable or unread groups, and whether blame attribution exists for the night.",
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
            "metric": {"type": "string", "description": "e.g. wall_time_s, peak_vmem_mb"},
            "severity": {"type": "string", "enum": ["CONFIRMED", "WATCH", "FAILURE", "ALL_FLAGGED"],
                         "description": "default CONFIRMED"},
        }, ["suite", "detector"]),
        lambda a: f"Reading flagged metrics of {a.get('detector', '')}",
    ),
    Tool(
        "get_blame",
        "Blame attribution for one detector (and sample) on a night: whether each change "
        "looks real or like noise, and the pull requests most likely to have caused it, "
        "scored 0-100, with the repositories that moved and recorded external changes.",
        _obj({"suite": _SUITE, "night": _NIGHT, "detector": _DETECTOR, "sample": _SAMPLE},
             ["suite", "detector"]),
        lambda a: f"Checking blame for {a.get('detector', '')}",
    ),
    Tool(
        "get_metric_history",
        "One metric's value and verdict on each of the last nights' reports, to see a "
        "trend, a step, or noise. Reads one report per night, so ask for few nights.",
        _obj({
            "suite": _SUITE, "detector": _DETECTOR, "sample": _SAMPLE,
            "metric": {"type": "string"},
            "label": {"type": "string", "description": "benchmark config, default 'baseline'"},
            "sub_detector": {"type": "string"},
            "nights": {"type": "integer", "description": f"default 14, at most {MAX_HISTORY_NIGHTS}"},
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
        "grep (a regular expression) for matching lines, else the head comes back.",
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
                "windows": sorted({_window(v) for v in regs}),
                "metrics": dict(Counter(v.metric for v in regs).most_common(8)),
                "largest": [self._brief(v) for v in biggest[:5]],
            })
        failures = [
            {"detector": g.detector, "sample": g.sample, "failure": msg[:300]}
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
            "unreliable_groups": [f"{g.detector}/{g.sample}" for g in report.groups if g.reliable is False],
            "unread_groups": [f"{g.detector}/{g.sample}" for g in report.groups if getattr(g, "unread", False)],
            "blame_available": self.store.blame(suite, night) is not None,
        })

    def _get_regressions(
        self, suite: str, detector: str, night: str | None = None, sample: str | None = None,
        metric: str | None = None, severity: str = "CONFIRMED",
    ) -> dict:
        suite = self._suite(suite)
        night = self._night(suite, night)
        report = self._report(suite, night)
        groups = [g for g in report.groups if g.detector == detector and (not sample or g.sample == sample)]
        if not groups:
            known = sorted({g.detector for g in report.groups})
            raise ToolError(f"{detector} has no run group in the {night} report; detectors: {known}")
        wanted = {"ALL_FLAGGED": {"CONFIRMED", "WATCH", "FAILURE"}}.get(severity, {severity})
        rows = [
            v for g in groups for v in g.verdicts
            if _val(v.severity) in wanted and (not metric or v.metric == metric)
        ]
        rows.sort(key=lambda v: -abs(v.pct_change or 0))
        detail = len(rows) <= 3
        out = []
        for v in rows[:MAX_VERDICT_ROWS]:
            row = _clean({
                **self._brief(v), "sample": v.sample, "severity": _val(v.severity),
                "direction": _val(v.direction), "value": _round(v.value),
                "baseline_median": _round(v.baseline_median), "window": _window(v),
                "reason": (v.reason or "")[:400],
                "dashboard": regression_href(
                    self._page(suite), verdict=v,
                    base_release=v.last_accepted_run_date, onset_release=v.onset_run_date,
                ),
            })
            if detail:
                row.update(_clean({
                    "history": [_clean({
                        "release": p.run_date, "value": _round(p.value), "severity": _val(p.severity),
                        "n_judged": p.n_judged, "hosts": [h.name for h in p.hosts],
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
    ) -> dict:
        suite = self._suite(suite)
        night = self._night(suite, night)
        raw = self.store.blame(suite, night)
        if not raw:
            return {"suite": suite, "night": night, "blame": None, "note": (
                "No blame for this night. Blame runs only for confirmed regressions whose change "
                "window spans two releases; a regression re-confirmed on a later night is blamed "
                "on the night it was first confirmed (see get_regressions' window).")}
        try:
            blame = BlameReport.from_json(raw)
        except BlameSchemaError as exc:
            raise ToolError(f"the blame file for {night} is malformed: {exc}") from exc
        entries = [e for e in blame.entries if e.detector == detector and (not sample or e.sample == sample)]
        if not entries:
            present = sorted({f"{e.detector}/{e.sample}" for e in blame.entries})
            return {"suite": suite, "night": night, "blame": None,
                    "note": f"No blame entry for {detector}; this night's blame covers {present}."}
        windows: dict[tuple, dict] = {}
        for e in entries:
            w = windows.setdefault((e.sample, e.platform, e.base_release, e.onset_release), {
                "sample": e.sample, "platform": e.platform,
                "window": f"{e.base_release or '?'} -> {e.onset_release}",
                "assessments": Counter(), "assessment_examples": [], "candidates": {},
                "repos": {}, "external_changes": {}, "n_unchanged_repos": e.n_unchanged,
            })
            if e.assessment:
                w["assessments"][e.assessment.verdict] += 1
                if len(w["assessment_examples"]) < 3 and all(
                    x["reason"] != e.assessment.reason for x in w["assessment_examples"]
                ):
                    w["assessment_examples"].append({
                        "metric": e.metric, "label": e.label, "verdict": e.assessment.verdict,
                        "reason": e.assessment.reason[:400],
                    })
            for r in e.repos:
                w["repos"].setdefault(r.package, _clean({
                    "package": r.package, "status": r.status, "compare": r.compare_url,
                    "n_candidates": len(r.candidates), "incomplete": r.truncated or r.commits_unavailable,
                }))
                for c in r.candidates:
                    key = f"{c.repo}#{c.number}"
                    best = w["candidates"].get(key)
                    if best is None or c.score > best["score"]:
                        w["candidates"][key] = _clean({
                            "pr": key, "title": c.title, "url": c.url, "author": c.author,
                            "merged_at": c.merged_at, "score": c.score, "ranked": c.ranked,
                            "why": c.description[:300], "against": c.against[:300],
                        })
            for x in e.external_changes:
                w["external_changes"].setdefault(
                    f"{x.scope}:{x.name}",
                    {"name": x.name, "kind": x.kind, "before": x.before, "after": x.after},
                )
        out = []
        for w in windows.values():
            out.append({
                **{k: w[k] for k in ("sample", "platform", "window", "assessment_examples", "n_unchanged_repos")},
                "assessments": dict(w["assessments"]),
                "candidates": sorted(w["candidates"].values(), key=lambda c: -c["score"])[:6],
                "repos_changed": list(w["repos"].values())[:15],
                "external_changes": list(w["external_changes"].values())[:15],
            })
        return {"suite": suite, "night": night, "detector": detector, "windows": out}

    def _get_metric_history(
        self, suite: str, detector: str, sample: str, metric: str, label: str = "baseline",
        sub_detector: str | None = None, nights: int = 14, until: str | None = None,
    ) -> dict:
        suite = self._suite(suite)
        all_nights = self.store.report_nights(suite)
        start = all_nights.index(self._night(suite, until))
        chosen = all_nights[start: start + max(1, min(int(nights), MAX_HISTORY_NIGHTS))]
        points = []
        for night in reversed(chosen):
            report = self.store.report(suite, night)
            v = next((
                v for g in (report.groups if report else []) for v in g.verdicts
                if v.detector == detector and v.sample == sample and v.metric == metric
                and v.label == label and (v.sub_detector or None) == (sub_detector or None)
            ), None)
            if v is None:
                points.append({"night": night, "value": None})
                continue
            points.append(_clean({
                "night": night, "release": v.run_date, "value": _round(v.value),
                "baseline_median": _round(v.baseline_median), "change": _pct(v.pct_change),
                "severity": _val(v.severity), "note": (v.reason or "")[:160],
            }))
        if all(p.get("value") is None for p in points):
            raise ToolError(
                f"no {metric} verdict for {detector}/{sample}/{label} in those nights; check the "
                "names with get_regressions or get_night_summary"
            )
        return {"suite": suite, "detector": detector, "sample": sample, "label": label,
                "metric": metric, "sub_detector": sub_detector, "points": points}

    def _get_stack_changes(
        self, suite: str, platform: str, base_release: str, head_release: str,
        detector: str | None = None, sample: str | None = None,
    ) -> dict:
        suite = self._suite(suite)
        base = self.store.stack(suite, platform, base_release, detector, sample)
        head = self.store.stack(suite, platform, head_release, detector, sample)
        if base is not None and head is not None:
            changes = diff_stacks(base, head)
            source = "measured stacks (packages, externals, Geant4 datasets, OS)"
        else:
            old = self.store.packages(suite, platform, base_release)
            new = self.store.packages(suite, platform, head_release)
            if old is None or new is None:
                missing = [r for r, p in ((base_release, old), (head_release, new)) if p is None]
                known = self.store.releases(suite, platform)
                if not known:
                    raise ToolError(f"{suite} has benchmarked no release on {platform}")
                raise ToolError(
                    f"no recorded stack for release(s) {missing} on {platform}; the releases "
                    f"benchmarked there, newest first, start {known[:12]}"
                )
            changes = diff_packages(old, new)
            source = ("tracked git commits only: versions, externals such as Geant4 and "
                      "ROOT, and datasets were not compared")
        changes = sorted(changes, key=lambda c: (c.loaded is not True, c.name))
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
            try:
                pattern = re.compile(grep, re.IGNORECASE)
            except re.error:
                pattern = re.compile(re.escape(grep), re.IGNORECASE)
            hits = [f"{i}: {line[:300]}" for i, line in enumerate(text.splitlines(), 1) if pattern.search(line)]
            return _clean({"path": path, "grep": grep, "n_matches": len(hits),
                           "lines": hits[:MAX_GREP_LINES], "file_truncated": truncated or None})
        lines = text.count("\n")
        return _clean({
            "path": path, "content": text[:max_chars],
            "shown_chars": min(len(text), max_chars), "lines_read": lines,
            "more": (truncated or len(text) > max_chars) or None,
        })


# ── helpers ──────────────────────────────────────────────────────────────────

def _val(x) -> str:
    return getattr(x, "value", x)


def _round(x, nd: int = 3):
    if isinstance(x, float):
        return round(x, nd)
    return x


def _pct(x: float | None) -> str | None:
    return None if x is None else f"{x * 100:+.1f}%"


def _window(v: MetricVerdict) -> str:
    if not v.onset_run_date:
        return "none"
    return f"{v.last_accepted_run_date or 'open'} -> {v.onset_run_date}"


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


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
