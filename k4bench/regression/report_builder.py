"""Assemble one suite's nightly regression report from the EOS run history.

Walks every ``(detector, platform, sample)`` triple of the suite's run tree
below the WebEOS data URL (the same hierarchy the dashboard's sidebar cascades
through — these triples have independent baselines and are never pooled), and
never another suite's (see :mod:`k4bench.layout`). Pulls a trailing
window of runs into the local cache, rebuilds the trend frames with
:mod:`k4bench.analysis.trend`, attaches per-run reliability verdicts with
:mod:`k4bench.results.reliability_evidence`, and runs the step detector in
:mod:`k4bench.regression.engine` over every metric series.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from collections.abc import Callable, Collection, Sequence
from datetime import datetime, timezone
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TypeVar

import pandas as pd
import requests

from k4bench.analysis.loader import (
    config_rows_for_keys,
    failed_config_keys,
    failed_config_mask,
    judgeable_config_keys,
    judgeable_config_rows,
    newest_run_key,
    release_day,
    run_key,
    run_keys,
)
from k4bench.analysis.trend import (
    build_machine_info_trend,
    build_results_trend,
    parse_run_dir,
    run_dir_identity,
)
from k4bench.artifacts import RECORDS
from k4bench.blame.models import rank_group_key
from k4bench.layout import RECO, SIM, iter_run_dirs
from k4bench.regression.catalog import (
    COMPONENT,
    REPORTED_ONLY_REASONS,
    RESULTS,
    MetricSource,
    sources,
)
from k4bench.regression.engine import (
    BASELINE_WINDOW_RUNS,
    evaluate_series,
    release_key,
)
from k4bench.regression.history import cpu_models, history_tail, host_facts, release_points
from k4bench.regression.lineage import predecessor_series, successor_series
from k4bench.regression.models import (
    MISSING_RUN_FAILURE,
    REPORTED_ONLY_REASON,
    UNREAD_FAILURE,
    UNRELIABLE_HOST_REASON,
    AcceptedStep,
    Direction,
    HostFact,
    MetricVerdict,
    NightlyReport,
    RunGroupReport,
    SeriesId,
    Severity,
    Unjudged,
)
from k4bench.regression.components import MAX_COMPONENTS, component_deltas, decomposed_as
from k4bench.regression.regions import dirs_by_release, region_evidence
from k4bench.remote import (
    fetch_runs_windowed,
    list_detectors,
    list_platforms,
    list_run_dates_all_stacks,
    scan_stack_samples,
)
from k4bench.results.reliability_evidence import run_reliability_map

_log = logging.getLogger(__name__)

#: Trailing runs a triple is judged from: its own, and while it has fewer, the
#: ones of the platform or detector config it continues that came just before.
#: Three times the baseline window, so that the detector still has a full window
#: of *reliable* baseline runs when a stretch of nights was contaminated or
#: failed, and tonight's verdict hardly depends on where the window starts: the
#: first nights of a window warm up, and a change confirmed near its start
#: re-anchors the baseline.
FETCH_WINDOW_RUNS = 3 * BASELINE_WINDOW_RUNS

#: Date-only fallback for :func:`_same_batch`: a triple whose newest run is this
#: many days behind the report night is taken to belong to the same nightly
#: batch. One night's benchmark jobs are stamped with the date each one *starts*,
#: and they start staggered on a runner they queue for, so a batch that begins
#: near midnight lands partly on one date and partly on the next.
#:
#: Only consulted for a report night that recorded no CI run at all, because on
#: its own the date cannot decide the question: a triple whose job crashed and
#: uploaded nothing looks exactly like one that started before midnight, and one
#: night is the commonest outage there is. Nights predating ``github_run_url``
#: are the case that needs it; there, keeping the run is the lesser error, since
#: the alternative is to cry *missing run* every time a batch crosses midnight.
SAME_BATCH_LAG_DAYS = 1

#: A triple whose newest run is older than the report night by more than this
#: many days is treated as retired (dropped from the report) rather than
#: flagged as a missing run every night forever — e.g. a detector removed from
#: the benchmark matrix.
MISSING_RUN_GRACE_DAYS = 7

#: Seconds waited before each retry of a read of the report's inputs that the
#: store did not answer — one retry per entry (see :class:`ReportReads`). WebEOS
#: answers a cold directory listing slowly, or with a ``504`` after 30 s, and
#: the same listing is usually fast again a minute or two later;
#: :mod:`k4bench.remote` retries each request once, which rides out a blip but
#: not a listing that stays cold for that long.
READ_BACKOFF_S = (30.0, 90.0)

#: The most one report waits between attempts, summed over all of its reads.
#: A store that has used it up is down rather than slow: every read after that
#: is final on its first failure, so an outage costs the report minutes rather
#: than hours, and the report still says which triples it could not read.
READ_BACKOFF_BUDGET_S = 600.0

#: Wall-clock seconds, from the first read, after which a report starts no new
#: read of EOS (see :class:`ReportReads`); every triple not yet read is then
#: reported as not judged without a request. A healthy night reads a suite's
#: whole window into an empty cache in about 18 minutes, so an hour is over
#: three times that — room for a slow night of cold listings — while a WebEOS
#: outage, where every request costs :mod:`k4bench.remote`'s timeouts (10 s to
#: connect, 35 s to read, one retry: about 70 s) before it fails, cannot hold
#: the report for hours. The deadline is checked before each read, so a report
#: overruns it by at most the one read in flight.
READ_DEADLINE_S = 3600.0

#: Consecutive triples whose reads failed after which a report stops reading
#: (see :class:`ReportReads`). A sample is a triple and a detector/platform
#: holds two of them, so a fault confined to one tree — a broken stack
#: listing, an unreadable predecessor — fails two triples in a row; four is
#: two such trees in a row, which is the store, not a directory.
READ_BREAKER_TRIPLES = 4

#: How much of a failure's reason the report keeps; the report is mailed, and
#: an unanswered read's reason ends in a URL.
_REASON_CHARS = 300

_T = TypeVar("_T")

#: Waits between attempts, and the clock the deadline runs on
#: (:class:`ReportReads`); seams for tests.
_sleep = time.sleep
_clock = time.monotonic


def _is_absent(exc: requests.RequestException) -> bool:
    """True for a ``404``: the path does not exist, which is an answer."""
    return exc.response is not None and exc.response.status_code == 404


class ReadsStopped(requests.RequestException):
    """A read the report did not make: its reads had already stopped (see
    :class:`ReportReads`). A :class:`requests.RequestException`, so whatever
    handles an unanswered read handles this one too."""


class ReportReads:
    """Every read one report makes of EOS: retried, bounded, and stopped.

    A read the store does not answer is asked again after each of
    :data:`READ_BACKOFF_S`, within :data:`READ_BACKOFF_BUDGET_S` of waiting
    summed over the report. Only an unanswered read is retried: a ``404`` is an
    answer, and a local error — the cache disk full — is neither the store's
    fault nor fixed by asking it again. The last failure is raised.

    Reads stop for good once :data:`READ_DEADLINE_S` has passed since this
    object was made, or once :data:`READ_BREAKER_TRIPLES` triples in a row
    have failed (:meth:`triple_read`, :meth:`triple_failed`). After that every
    read raises :class:`ReadsStopped` without a request, so a sustained outage
    costs the report a bounded time and the triples it did not reach are still
    named. One instance spans a report and any rebuild of it (the outage
    report), so the bound is the job's rather than each build's.
    """

    def __init__(self) -> None:
        self.budget_s = READ_BACKOFF_BUDGET_S
        self.deadline = _clock() + READ_DEADLINE_S
        self.failed_in_a_row = 0
        self._stopped = ""
        self._run_dates: dict[tuple[str, ...], dict[str, list[str]]] = {}

    def run_dates(
        self, data_url: str, suite: str, detector: str, platform: str, sample: str,
    ) -> dict[str, list[str]]:
        """A triple's run dates by stack, listed strictly
        (:func:`~k4bench.remote.list_run_dates_all_stacks`) at most once per
        report: deciding whether a triple is retired, reading it, and reading it
        again as the series a successor continues share the one listing. A
        listing that raises is not kept, so asking again lists again. Not
        itself retried: callers ask through :meth:`__call__`."""
        key = (data_url, suite, detector, platform, sample)
        if key not in self._run_dates:
            self._run_dates[key] = list_run_dates_all_stacks(
                data_url, suite, detector, platform, sample, strict=True,
            )
        return self._run_dates[key]

    @property
    def stopped(self) -> str:
        """Why reads have stopped, or ``""`` while they have not."""
        if not self._stopped:
            if self.failed_in_a_row >= READ_BREAKER_TRIPLES:
                self._stopped = (
                    f"{self.failed_in_a_row} triples in a row could not be read"
                )
            elif _clock() >= self.deadline:
                self._stopped = (
                    f"the report's {READ_DEADLINE_S / 60:.0f}-minute read deadline passed"
                )
        return self._stopped

    def triple_read(self) -> None:
        """A triple's reads all answered."""
        self.failed_in_a_row = 0

    def triple_failed(self) -> None:
        """A triple's reads failed after their retries."""
        self.failed_in_a_row += 1

    def __call__(self, read: Callable[[], _T], what: str) -> _T:
        for delay in (*READ_BACKOFF_S, None):
            if self.stopped:
                raise ReadsStopped(f"EOS reads stopped: {self.stopped}")
            try:
                return read()
            except requests.RequestException as exc:
                if (
                    _is_absent(exc) or delay is None or delay > self.budget_s
                    or _clock() + delay >= self.deadline
                ):
                    raise
                self.budget_s -= delay
                _log.warning("%s: not answered, retrying in %.0f s — %s", what, delay, exc)
                _sleep(delay)
        raise AssertionError("unreachable: the last attempt returns or raises")


def _reason(exc: BaseException) -> str:
    """*exc* on one line, cut to :data:`_REASON_CHARS`."""
    text = " ".join(str(exc).split()) or type(exc).__name__
    return text if len(text) <= _REASON_CHARS else text[: _REASON_CHARS - 1] + "…"


def _unread_group(
    detector: str, platform: str, sample: str, exc: Exception,
) -> RunGroupReport:
    """The report's entry for a triple it could not judge, saying why.

    Dated by :func:`_finalize_report`, once the report night is known. It holds
    no release and no verdict, so nothing downstream can read a regression, an
    all-clear or a clean control into it."""
    if isinstance(exc, ReadsStopped):
        why = f"its runs were not read — {_reason(exc)}"
    elif isinstance(exc, requests.RequestException):
        why = f"its runs could not be read from EOS — {_reason(exc)}"
    else:
        why = f"its report could not be built — {type(exc).__name__}: {_reason(exc)}"
    return RunGroupReport(
        detector=detector, platform=platform, sample=sample,
        k4h_release="", run_date="", run_id="",
        job_failures=[f"{UNREAD_FAILURE} {why}"],
    )


def _reliable_column(keys: pd.Series, reliability: dict[str, bool | None]) -> list:
    """Per-row tri-state reliability of the runs *keys* name, kept as Python
    objects (no NaN coercion)."""
    return [reliability.get(key) for key in keys]


def _measured_release(rows: pd.DataFrame, fallback: str) -> str:
    """The release the run of *rows* measured (their ``x_date``), as a
    verdict's ``run_date`` records it; *fallback* where the frame does not say."""
    if "x_date" not in rows.columns or rows.empty:
        return fallback
    return release_day(rows["x_date"].iloc[0]) or fallback


def _names_run(verdict: MetricVerdict, key: str) -> bool:
    """Whether *verdict* was issued for the run *key* names: its run id and the
    release it measured (its ``run_date``) are that run's."""
    return run_key(verdict.run_id, verdict.run_date) == key


def _series_history(
    df: pd.DataFrame,
    mask: pd.Series,
    metric: str,
    reliability: dict[str, bool | None],
    machines: dict[str, str] | None = None,
) -> pd.DataFrame:
    """One config's metric history in the shape the engine walks (see
    :func:`~k4bench.regression.engine.evaluate_series`) — the measurement as
    measured, with the per-run reliability the walk needs to skip contended
    nights and, given *machines* (from :func:`cpu_models`), the CPU model each
    night ran on, which the walk re-anchors at when it changes."""
    sub = df.loc[mask, ["run_id", "x_date", metric]]
    keys = run_keys(sub)
    history = pd.DataFrame({
        "run_id":   sub["run_id"].astype(str).to_numpy(),
        "run_date": sub["x_date"].to_numpy(),
        "value":    sub[metric].to_numpy(),
        "reliable": _reliable_column(keys, reliability),
    })
    if machines:
        history["machine"] = [machines.get(key) for key in keys]
    return history


@dataclasses.dataclass(frozen=True)
class PredecessorRuns:
    """One run group's predecessor frames — a replaced platform's or a replaced
    detector config's — whose series this group's series continue (see
    :mod:`k4bench.regression.lineage`).

    Kept apart from the group's own frames and joined per metric series only:
    everything else read off those frames — tonight's release, the CI run, the
    config roster, failures, region timings — is a statement about *this*
    group, which a predecessor row would answer wrongly.
    """

    detector: str
    platform: str
    #: Each source's frame (see :func:`_frames`), failed configs left out.
    frames: dict[str, pd.DataFrame | None]
    reliability: dict[str, bool | None]
    hosts: dict[str, HostFact] = dataclasses.field(default_factory=dict)
    #: ``run key ->`` CPU model (see :func:`cpu_models`).
    machines: dict[str, str] = dataclasses.field(default_factory=dict)
    #: The run directories the frames were built from, for evidence read per
    #: run rather than from the frames (region timings).
    run_dirs: tuple[str, ...] = ()


def _preceding_rows(
    df: pd.DataFrame | None, date_column: str, own: pd.DataFrame | None, own_date_column: str,
    *, same_platform: bool = False,
) -> pd.DataFrame | None:
    """Rows of a predecessor frame measured before the successor's first night,
    on both the release date and the run date — the same cutoff a continued
    series applies (see :func:`_continued_history`).

    On *same_platform* (a detector config succession) a predecessor night of the
    successor's first release is kept too: there the release names one build,
    and its last nights are the before measurement of the geometry change."""
    if df is None or df.empty or own is None or own.empty:
        return None
    first_release = pd.to_datetime(own[own_date_column], errors="coerce").min()
    first_run = pd.to_datetime(own["run_id"], errors="coerce").min()
    if pd.isna(first_release) or pd.isna(first_run):
        return None
    releases = pd.to_datetime(df[date_column], errors="coerce")
    runs = pd.to_datetime(df["run_id"], errors="coerce")
    released_before = (
        releases <= first_release if same_platform else releases < first_release
    )
    return df[
        releases.notna() & released_before
        & runs.notna() & (runs < first_run)
    ]


def _frames(suite: str, run_dirs: tuple[str, ...]) -> dict[str, pd.DataFrame | None]:
    """The frame of each of *suite*'s sources (:mod:`k4bench.regression.catalog`),
    built from *run_dirs*, by source name."""
    return {source.name: source.build(run_dirs) for source in sources(suite)}


def _judgeable(frames: dict[str, pd.DataFrame | None]) -> dict[str, pd.DataFrame | None]:
    """*frames* without the rows of failed configs (see
    :func:`~k4bench.analysis.loader.judgeable_config_rows`), which the results
    frame names."""
    results_df = frames[RESULTS]
    return {name: judgeable_config_rows(df, results_df) for name, df in frames.items()}


def predecessor_runs(
    suite: str, detector: str, platform: str, run_dirs: tuple[str, ...],
) -> PredecessorRuns | None:
    """Build :class:`PredecessorRuns` from the predecessor's run directories in
    *suite*.

    Failed configs are dropped as they are for the group's own runs: a gap must
    not enter a continued series any more than the group's own.
    """
    if not run_dirs:
        return None
    frames = _frames(suite, run_dirs)
    machine_df = build_machine_info_trend(run_dirs)
    return PredecessorRuns(
        detector=detector,
        platform=platform,
        frames=_judgeable(frames),
        reliability=run_reliability_map(frames[RESULTS], machine_df),
        hosts=host_facts(machine_df),
        machines=cpu_models(machine_df),
        run_dirs=tuple(run_dirs),
    )


def _continued_history(
    own: pd.DataFrame,
    predecessor: PredecessorRuns | None,
    df: pd.DataFrame | None,
    label: str,
    metric: str,
    series: SeriesId,
) -> pd.DataFrame:
    """*own* history with the predecessor's matching series in front of it,
    its rows marked with whichever of platform and detector differs from
    *series*.

    Matched on ``(label, metric)``: a config the predecessor never ran has no
    history to continue, and another config's would be a fabricated one.

    Only predecessor nights that precede the successor's first on both dates
    are kept. A release date names a different build on each platform, and the
    engine pools every night sharing one as repeat measurements of the same
    software. A measurement taken after the successor started — an old release
    rerun on the replaced platform — would change verdicts already issued.
    A detector config replaced on the same platform also keeps its nights of
    the successor's first release, measured before the switch: the engine
    walks them as a segment of their own (see
    :func:`~k4bench.regression.engine.evaluate_series`).
    """
    if predecessor is None or df is None or df.empty or metric not in df.columns:
        return own
    mask = df["label"] == label
    if not mask.any():
        return own
    before = _preceding_rows(
        _series_history(df, mask, metric, predecessor.reliability, predecessor.machines),
        "run_date",
        own, "run_date", same_platform=predecessor.platform == series.platform,
    )
    if before is None or before.empty:
        return own
    markers = {}
    if predecessor.platform != series.platform:
        markers["platform"] = predecessor.platform
    if predecessor.detector != series.detector:
        markers["detector"] = predecessor.detector
    return pd.concat([before.assign(**markers), own], ignore_index=True)


def _with_endpoint_series(
    verdict: MetricVerdict,
    own_runs: set[str],
    predecessor: PredecessorRuns | None,
) -> MetricVerdict:
    """*verdict* naming the replaced platform or detector config on a window
    end measured there, on the step its baseline is settling after as well.

    A continued series only ever holds the predecessor's runs and the group's
    own, so a window end that is not one of the group's own runs is the
    predecessor's.
    """
    if predecessor is None:
        return verdict

    def _ends(window: MetricVerdict | AcceptedStep) -> dict[str, str]:
        changes = {}
        for end in ("last_accepted", "onset"):
            run_id = getattr(window, f"{end}_run_id")
            if not run_id or run_id in own_runs:
                continue
            if predecessor.platform != verdict.platform:
                changes[f"{end}_platform"] = predecessor.platform
            if predecessor.detector != verdict.detector:
                changes[f"{end}_detector"] = predecessor.detector
        return changes

    changes: dict[str, object] = dict(_ends(verdict))
    step = verdict.accepted_step
    if step is not None and (step_ends := _ends(step)):
        changes["accepted_step"] = dataclasses.replace(step, **step_ends)
    return dataclasses.replace(verdict, **changes) if changes else verdict


def unjudged_value_verdicts(
    *,
    suite: str,
    detector: str,
    platform: str,
    sample: str,
    frames: dict[str, pd.DataFrame | None],
    tonight: str,
    already: set[tuple[str, str, str | None]],
    tonight_key: str | None = None,
) -> list[MetricVerdict]:
    """Raw metric values for *tonight*'s run as unjudged ``UNKNOWN`` verdicts.

    Two different things end up here. The engine skips unreliable runs (they
    must not pollute baselines or flags), so their metrics get no verdict and
    their values would never reach the report the dashboard's Overview tab
    reads — leaving that tab unable to plot them even with "Exclude unreliable
    runs" off. And each source's
    :attr:`~k4bench.regression.catalog.MetricSource.reported_only` metrics are
    never judged on any night by design, but are still worth being able to
    look up.

    Either way this records tonight's raw value for every config's metric of
    *suite*'s sources (*frames*, by source name) not *already* judged —
    ``(label, metric, sub_detector)`` — marked ``UNKNOWN`` (never a flag), so
    the value is preserved for display. A normally-judged run is already
    covered. Only whole-job metrics are recorded: a component's history is read
    from the runs by every view that draws it.

    Tonight's run is the one *tonight_key* names, by default the newest
    release filed under *tonight* (see
    :func:`~k4bench.analysis.loader.newest_run_key`).
    """
    out: list[MetricVerdict] = []
    if tonight_key is None:
        tonight_key = newest_run_key(list(frames.values()), tonight)

    def _emit(df: pd.DataFrame | None, source: MetricSource) -> None:
        if df is None or df.empty:
            return
        df = source.job_rows(df)
        tonight_rows = df[run_keys(df) == tonight_key]
        metrics = {**source.judged, **source.reported_only}
        for label in sorted(tonight_rows["label"].dropna().unique()):
            row = tonight_rows[tonight_rows["label"] == label]
            for metric, family in metrics.items():
                if metric not in row.columns or (str(label), metric, None) in already:
                    continue
                val = row[metric].iloc[0]
                if pd.isna(val) or not math.isfinite(float(val)):
                    continue
                reported_only = metric in source.reported_only
                out.append(
                    MetricVerdict(
                        detector=detector,
                        platform=platform,
                        sample=sample,
                        label=str(label),
                        metric_family=family,
                        metric=metric,
                        sub_detector=None,
                        run_id=tonight,
                        run_date=_measured_release(row, tonight),
                        value=float(val),
                        baseline_median=None,
                        baseline_mad=None,
                        pct_change=None,
                        z_score=None,
                        severity=Severity.UNKNOWN,
                        direction=Direction.NONE,
                        unjudged=(
                            Unjudged.REPORTED_ONLY if reported_only else Unjudged.UNRELIABLE_HOST
                        ),
                        reason=(
                            REPORTED_ONLY_REASONS.get(metric, REPORTED_ONLY_REASON)
                            if reported_only
                            else UNRELIABLE_HOST_REASON
                        ),
                    )
                )

    for source in sources(suite):
        _emit(frames.get(source.name), source)
    return out


def _with_history(
    history: pd.DataFrame,
    verdicts: list[MetricVerdict],
    hosts: dict[str, HostFact],
) -> list[MetricVerdict]:
    """*verdicts* with a release-level history tail attached to the confirmed
    ones.

    Only the confirmed ones, because they are the only verdicts anything reads a
    history *for*: a confirmed step is what gets attributed to a pull request,
    and attributing it means weighing it against the series it stepped out of.
    Attaching the tail everywhere would grow ``report.json`` by a history per
    metric per night to no reader's benefit.

    Each tail ends at its own verdict's release rather than at the newest one —
    a night can re-benchmark an older release, and a verdict must not carry
    history from after the state it judged (see
    :func:`~k4bench.regression.history.history_tail`). The points are computed
    once for the series and sliced per verdict.
    """
    if not any(v.severity is Severity.CONFIRMED for v in verdicts):
        return verdicts
    points = release_points(history, verdicts, hosts=hosts)
    return [
        dataclasses.replace(
            v,
            history=history_tail(
                points, upto=release_key(v.run_date, v.run_id)
            ),
        )
        if v.severity is Severity.CONFIRMED else v
        for v in verdicts
    ]


def evaluate_group_series(
    *,
    suite: str,
    detector: str,
    platform: str,
    sample: str,
    frames: dict[str, pd.DataFrame | None],
    reliability: dict[str, bool | None],
    hosts: dict[str, HostFact] | None = None,
    predecessor: PredecessorRuns | None = None,
    machines: dict[str, str] | None = None,
) -> dict[SeriesId, list[MetricVerdict]]:
    """Run the step detector over every judged metric series of one run group
    of *suite*: each of its sources' (:func:`~k4bench.regression.catalog.sources`)
    judged metrics, per config, and per config and component where the source
    lists components. *frames* holds each source's frame by name. Region
    timings are not walked.

    Returns the **full verdict series** per :class:`SeriesId` — the nightly
    report takes each series' verdict for the report night, while the
    dashboard drill-down and the retrospective threshold validation consume
    the whole walk.

    *predecessor* (from :func:`predecessor_runs`) is the replaced platform or
    detector config this one succeeds: each series is walked with the
    predecessor's matching series in front of it, so a migration or version
    switch is judged like any other step. Only verdicts for this group's own
    runs are returned. Omitted — the normal case — each series is its own
    history alone.

    *hosts* (from :func:`~k4bench.regression.history.host_facts`) names the
    machine behind each run, and only reaches the history tails attached to
    confirmed verdicts; it never enters the judgement itself. Omitted, the tails
    simply carry no host. *machines* (from :func:`cpu_models`) does: a series
    re-anchors where its CPU model changes. Omitted, no change is seen.

    Every configuration is judged on what it measured. A night where the whole
    run group moved together therefore reports each config's own move, rather
    than one synthetic finding standing in for all of them.
    """
    out: dict[SeriesId, list[MetricVerdict]] = {}

    all_hosts = {**(predecessor.hosts if predecessor else {}), **(hosts or {})}

    def _walk(
        df: pd.DataFrame, metrics: dict[str, str], before_df: pd.DataFrame | None,
        component: str | None,
    ) -> None:
        labels = sorted(df["label"].dropna().unique())

        for metric, family in metrics.items():
            if metric not in df.columns:
                continue
            for label in labels:
                name = str(label)
                sid = SeriesId(detector, platform, sample, name, family, metric, component)
                own = _series_history(df, df["label"] == label, metric, reliability, machines)
                history = _continued_history(own, predecessor, before_df, name, metric, sid)
                verdicts = _with_history(
                    history, evaluate_series(history, series=sid), all_hosts,
                )
                own_runs = set(own["run_id"])
                verdicts = [
                    _with_endpoint_series(v, own_runs, predecessor)
                    for v in verdicts if v.run_id in own_runs
                ]
                if verdicts:
                    out[sid] = verdicts

    for source in sources(suite):
        df = frames.get(source.name)
        if df is None or df.empty:
            continue
        before_df = predecessor.frames.get(source.name) if predecessor is not None else None
        _walk(
            source.job_rows(df), source.judged,
            source.job_rows(before_df) if before_df is not None else None, None,
        )
        if not source.component_judged:
            continue
        before_components = (
            source.component_rows(before_df) if before_df is not None else None
        )
        for component, rows in source.component_rows(df).groupby(COMPONENT, sort=False):
            _walk(
                rows, source.component_judged,
                before_components[before_components[COMPONENT] == component]
                if before_components is not None else None,
                str(component),
            )

    return out


def _failed_config_verdicts(
    *,
    detector: str,
    platform: str,
    sample: str,
    results_df: pd.DataFrame,
    run_id: str,
    run_date: str,
    key: str | None = None,
) -> list[MetricVerdict]:
    """FAILURE verdicts for configs whose returncode is non-zero, missing, or
    invalid in tonight's run — same rule as the dashboard's ``_failed_labels``.
    Tonight's run is the one *key* names, by default the newest release filed
    under *run_id* (see :func:`~k4bench.analysis.loader.newest_run_key`). Each
    verdict's ``run_date`` is the release the run measured, *run_date* where
    the frame does not say."""
    if "returncode" not in results_df.columns:
        return []
    if key is None:
        key = newest_run_key([results_df], run_id)
    tonight = results_df[run_keys(results_df) == key]
    failed = tonight.loc[failed_config_mask(tonight)]
    verdicts = []
    normalized_rc = pd.to_numeric(failed["returncode"], errors="coerce")
    for index, row, raw_rc in zip(
        failed.index, failed.itertuples(index=False), normalized_rc, strict=True,
    ):
        rc = None if pd.isna(raw_rc) else float(raw_rc)
        if rc is None:
            reason = (
                "config recorded a missing or invalid returncode — "
                "its metrics were not judged"
            )
        else:
            reason = (
                f"config exited with returncode {int(rc)} — its metrics were not judged"
            )
        verdicts.append(MetricVerdict(
            detector=detector, platform=platform, sample=sample,
            label=str(row.label), metric_family="status", metric="returncode",
            sub_detector=None, run_id=run_id,
            run_date=_measured_release(failed.loc[[index]], run_date),
            value=rc, baseline_median=None, baseline_mad=None,
            pct_change=None, z_score=None,
            severity=Severity.FAILURE, direction=Direction.NONE,
            reason=reason,
        ))
    return verdicts


def _seed_map(results_df: pd.DataFrame | None) -> dict[str, int | None]:
    """``{run_id: random_seed}`` for every run in the window, ``None`` where a
    run recorded no seed (it drew a fresh one, or predates seed recording).
    Of two releases benchmarked on one date, the run of the newer one speaks
    for the date, as it does for the report night (see
    :func:`~k4bench.analysis.loader.newest_run_key`)."""
    if results_df is None or results_df.empty or "random_seed" not in results_df.columns:
        return {}
    ordered = (
        results_df.sort_values(["run_id", "x_date"], kind="stable")
        if "x_date" in results_df.columns else results_df
    )
    seen = ordered[["run_id", "random_seed"]].drop_duplicates("run_id", keep="last")
    out: dict[str, int | None] = {}
    for row in seen.itertuples(index=False):
        out[str(row.run_id)] = None if pd.isna(row.random_seed) else int(row.random_seed)
    return out


def _windows_spanning_a_seed_change(
    verdicts: list[MetricVerdict], results_df: pd.DataFrame | None,
) -> list[str]:
    """Notes for every confirmed change window that straddles a seed change.

    The changeover note below speaks on the one night the seed lands, but a
    two-strike confirmation trails its onset — the night that *reports* a step
    is generally not the night the seed moved, and by then the changeover note
    has fallen silent. A reader looking at eight confirmed regressions needs to
    know the events under them changed, on the night they are actually reading.

    The window is ``(last_accepted, onset]``, so every run *after* the accepted
    night up to and including the onset is a candidate for having introduced the
    new workload. One note per distinct window, not per metric carrying it.
    """
    seeds = _seed_map(results_df)
    if not seeds:
        return []
    notes: dict[tuple, str] = {}
    for v in verdicts:
        base, onset = v.last_accepted_run_id, v.onset_run_id
        if v.severity is not Severity.CONFIRMED or not base or not onset:
            continue
        if base not in seeds:
            continue
        before = seeds[base]
        changed = sorted(
            run_id for run_id, seed in seeds.items()
            if base < run_id <= onset and seed != before
        )
        if not changed:
            continue
        after = seeds[changed[0]]
        key = (base, onset, before, after)
        if key in notes:
            continue
        notes[key] = (
            f"the confirmed change window {base} → {onset} spans a ddsim seed "
            f"change on {changed[0]} ("
            + (f"seed {before}" if before is not None else "no recorded seed")
            + " → "
            + (f"seed {after}" if after is not None else "no recorded seed")
            + ") — the runs on either side simulated different events, so a step "
            "confirmed across this window may be the new event sample rather "
            "than a software change"
        )
    return [notes[k] for k in sorted(notes)]


def _random_seed_note(results_df: pd.DataFrame | None, tonight: str) -> str | None:
    """A note for the report when tonight simulated a different Monte-Carlo
    workload than the night before it, or none at all.

    Timing is a function of which events were simulated, so a changed seed can
    shift every series of the run group at once. The engine does not act on it
    — the series is judged across the change like any other, and a step that
    holds is confirmed with a bounded onset window — so this note is the only
    place the reader learns that the events themselves changed, and it is what
    keeps them from hunting for a code change that explains a group-wide move.
    """
    seeds = _seed_map(results_df)
    if len(seeds) < 2 or tonight not in seeds:
        return None
    previous = sorted(rid for rid in seeds if rid < tonight)
    if not previous:
        return None
    now, before = seeds[tonight], seeds[previous[-1]]
    if now == before:
        return None
    shift = (
        "this changes the simulated event workload, so a move shared by the "
        "whole run group may be the new event sample rather than the software"
    )
    # "No recorded seed", never "an unfixed seed": a run predating seed
    # recording and a run that deliberately drew a fresh one both land here,
    # and the note must not assert which of the two it was.
    if now is None:
        return (
            f"tonight recorded no ddsim seed, whereas {previous[-1]} used "
            f"seed {before} — {shift}"
        )
    return (
        f"tonight used ddsim seed {now}, whereas {previous[-1]} recorded "
        + (f"seed {before}" if before is not None else "none")
        + f" — {shift}"
    )


def _missing_config_failures(
    results_df: pd.DataFrame | None,
    run_id: str,
    configured_labels: list[str] | None = None,
    key: str | None = None,
) -> list[str]:
    """Configured result labels absent from tonight's run.

    New runs record the exact labels planned from their expanded benchmark
    configuration and resolved geometry.  Legacy runs lack that metadata, so
    they retain the historical-majority inference: a config that crashed
    before writing any results leaves no CSV at all, and a returncode check
    alone would miss it.

    Tonight's run is the one *key* names, by default the newest release filed
    under *run_id* (see :func:`~k4bench.analysis.loader.newest_run_key`).
    """
    have_results = (
        results_df is not None and {"run_id", "label"} <= set(results_df.columns)
    )
    if key is None:
        key = newest_run_key([results_df] if have_results else [], run_id)
    runs = run_keys(results_df) if have_results else None
    tonight_labels = (
        set(results_df.loc[runs == key, "label"])
        if have_results else set()
    )
    if configured_labels is not None:
        # A run that wrote no CSV at all is exactly the case the roster exists
        # for: every configured label is missing, so the empty frame is a
        # verdict, not a reason to give up.
        expected = set(configured_labels)
    else:
        if not have_results:
            return []
        n_runs = runs.nunique()
        if n_runs < 2:
            return []
        others = runs != key
        counts = (
            runs[others].groupby(results_df.loc[others, "label"]).nunique()
        )
        expected = set(counts[counts > (n_runs - 1) / 2].index)
    return [
        f"config '{label}' produced no results tonight"
        for label in sorted(expected - tonight_labels)
    ]


def _fetch_run_dirs(
    data_url: str,
    suite: str,
    cache_dir: str | None,
    detector: str,
    platform: str,
    sample: str,
    *,
    fetch_window_runs: int,
    as_of: str | None,
    reads: ReportReads,
) -> tuple[str, ...]:
    """One triple's trailing run window, cached locally, oldest → newest.
    Empty when it has no runs. Its dates come from :meth:`ReportReads.run_dates`.
    Only each run's records are fetched (:data:`~k4bench.artifacts.RECORDS`):
    the report and the blame step after it read nothing else, and the logs are
    most of a run's bytes.

    Read strictly: a stack listing or a run download the store does not answer
    raises (:class:`~k4bench.remote.IncompleteFetch`) rather than leaving that
    stack's nights out, since a window short of a night is a different
    baseline, judged as if it were the whole history. Runs that landed stay in
    the cache, so asking again fetches only the rest."""
    stacks_dates = reads.run_dates(data_url, suite, detector, platform, sample)
    pairs = sorted(
        (date, stack) for stack, dates in stacks_dates.items() for date in dates
        if as_of is None or date <= as_of
    )[-fetch_window_runs:]
    if not pairs:
        return ()
    window: dict[str, list[str]] = {}
    for date, stack in pairs:
        window.setdefault(stack, []).append(date)
    runs = fetch_runs_windowed(
        data_url, suite, detector, platform, sample, window, cache_root=cache_dir,
        strict=True, artifacts=RECORDS,
    )
    return tuple(r["run_dir"] for r in sorted(runs, key=lambda r: (r["date"], r["stack"])))


def _first_measured_night(run_dirs: tuple[str, ...]) -> str:
    """Where the series of *run_dirs* takes over from the one it continues: the
    date of its first run with a judgeable config, or of its newest run when
    none has one. Runs that failed before it measured nothing, and the continued
    series may still have run beside them."""
    judgeable = judgeable_config_keys(build_results_trend(run_dirs))
    return min(
        (key.partition("@")[0] for key, _ in judgeable),
        default=max(Path(d).name for d in run_dirs),
    )


def _continued_window(
    run_dirs: tuple[str, ...], fetch_window_runs: int,
) -> tuple[int, str] | None:
    """How many runs of the series *run_dirs* continue are still missing from a
    window of *fetch_window_runs*, and the last date one can have: the day before
    :func:`_first_measured_night`. ``None`` once *run_dirs* fill the window: runs
    from before it would leave a gap in the history the engine walks."""
    if not run_dirs or len(run_dirs) >= fetch_window_runs:
        return None
    first = _first_measured_night(run_dirs)
    missing = fetch_window_runs - sum(Path(d).name >= first for d in run_dirs)
    return missing, (pd.Timestamp(first) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _fetch_predecessor(
    data_url: str,
    suite: str,
    cache_dir: str | None,
    candidates: tuple[tuple[str, str], ...],
    sample: str,
    *,
    fetch_window_runs: int,
    as_of: str | None,
    reads: ReportReads | None = None,
) -> PredecessorRuns | None:
    """The trailing runs of the first predecessor candidate (see
    :func:`~k4bench.regression.lineage.predecessor_series`) that has any,
    downloaded on demand. A candidate whose tree does not exist has none; one
    the store does not answer for raises, through *reads*, since the series it
    continues would otherwise be judged from a shorter history."""
    reads = reads or ReportReads()
    for detector, platform in candidates:
        try:
            run_dirs = reads(
                partial(
                    _fetch_run_dirs, data_url, suite, cache_dir, detector, platform, sample,
                    fetch_window_runs=fetch_window_runs, as_of=as_of, reads=reads,
                ),
                f"{detector}/{platform}/{sample}",
            )
        except requests.HTTPError as exc:
            if not _is_absent(exc):
                raise
            continue
        if (runs := predecessor_runs(suite, detector, platform, run_dirs)) is not None:
            return runs
    return None


def build_group_report(
    data_url: str,
    suite: str,
    cache_dir: str | None,
    detector: str,
    platform: str,
    sample: str,
    *,
    fetch_window_runs: int = FETCH_WINDOW_RUNS,
    as_of: str | None = None,
    reads: ReportReads | None = None,
) -> RunGroupReport | None:
    """Build one triple of *suite*'s report from its trailing run window, or
    ``None`` when the triple has no runs at all.

    *as_of* (a ``YYYY-MM-DD`` night) truncates the run history to runs on or
    before that night before the trailing window is taken, reproducing the
    report that night's runs would have produced — the seam the historical
    backfill drives. ``None`` judges the full history (the nightly CI case).

    Every read goes through *reads* (:class:`ReportReads`), and one the store
    still does not answer raises: this triple, or the series it continues, is
    then not judged at all rather than judged on part of its history.
    """
    reads = reads or ReportReads()
    run_dirs = reads(
        partial(
            _fetch_run_dirs, data_url, suite, cache_dir, detector, platform, sample,
            fetch_window_runs=fetch_window_runs, as_of=as_of, reads=reads,
        ),
        f"{detector}/{platform}/{sample}",
    )
    if not run_dirs:
        return None
    predecessor = None
    candidates = predecessor_series(detector, platform, suite)
    if candidates and (before := _continued_window(run_dirs, fetch_window_runs)):
        missing, until = before
        predecessor = partial(
            _fetch_predecessor, data_url, suite, cache_dir, candidates, sample,
            fetch_window_runs=missing, as_of=until, reads=reads,
        )
    return group_report_from_run_dirs(
        suite, detector, platform, sample, run_dirs, predecessor=predecessor,
    )


def _group_report_from_frames(
    suite: str,
    detector: str,
    platform: str,
    sample: str,
    *,
    frames: dict[str, pd.DataFrame | None],
    reliability: dict[str, bool | None],
    tonight: str,
    hosts: dict[str, HostFact] | None = None,
    configured_labels: list[str] | None = None,
    predecessor: PredecessorRuns | None = None,
    machines: dict[str, str] | None = None,
    tonight_key: str | None = None,
) -> RunGroupReport | None:
    """Build one triple's report for *tonight* from already-parsed trend
    frames of *suite*'s sources, by name (already windowed to whatever trailing
    span "tonight" should be judged against), and a reliability map covering
    at least that window.

    Split out of :func:`group_report_from_run_dirs` so a triple's frames can be
    built once and judged for a given night: reliability is a per-run property
    independent of the surrounding window (see
    :func:`k4bench.results.reliability_evidence.run_reliability_map`) and the
    trend builders are pure per-run-dir functions.

    Tonight's run is the one *tonight_key* names
    (:func:`~k4bench.analysis.loader.run_key`), by default the newest release
    the frames hold under *tonight* (see
    :func:`~k4bench.analysis.loader.newest_run_key`).
    """
    results_df = frames[RESULTS]
    no_results = results_df is None or results_df.empty
    # With nothing loaded and no roster there is nothing to say about the
    # triple. A roster changes that: it names configs that were supposed to
    # produce results, so a night that produced none is a reportable failure.
    if all(df is None or df.empty for df in frames.values()) and not configured_labels:
        return None
    if tonight_key is None:
        tonight_key = newest_run_key(list(frames.values()), tonight)

    k4h_release = ""
    github_run_url = None
    geometry_path = ""
    if not no_results:
        tonight_rows = results_df[run_keys(results_df) == tonight_key]
        if not tonight_rows.empty:
            k4h_release = str(tonight_rows["k4h_release"].iloc[0])
            url = tonight_rows["github_run_url"].iloc[0]
            github_run_url = url if pd.notna(url) else None
            if "xml_path" in tonight_rows.columns:
                xml = tonight_rows["xml_path"].iloc[0]
                geometry_path = str(xml) if pd.notna(xml) and xml else ""

    group = RunGroupReport(
        detector=detector, platform=platform, sample=sample,
        k4h_release=k4h_release, run_date=tonight, run_id=tonight,
        reliable=reliability.get(tonight_key), github_run_url=github_run_url,
        geometry_path=geometry_path,
    )

    # A failed process can leave plausible partial metrics in its result CSV
    # and every other file it wrote; an event file can even outlive a missing
    # result CSV. Treat either config-night as a gap throughout the fetched
    # history: it must neither earn a verdict nor age into a baseline. The raw
    # frames remain the source for metadata and failure/missing-config
    # reporting below.
    judgeable = _judgeable(frames)

    series = evaluate_group_series(
        suite=suite, detector=detector, platform=platform, sample=sample,
        frames=judgeable, reliability=reliability, hosts=hosts,
        predecessor=predecessor, machines=machines,
    )
    # Only verdicts issued *for tonight's run* belong in tonight's report; a
    # series with no verdict for tonight simply was not judged tonight.
    # Tonight's verdict is selected by its run, not position: the engine orders
    # by release, so a re-benchmark of an *older* release sorts into that
    # release's group, before newer releases' verdicts.
    group.verdicts = [
        v
        for vs in series.values()
        for v in (next((v for v in reversed(vs) if _names_run(v, tonight_key)), None),)
        if v is not None
    ]

    config_failures = (
        _failed_config_verdicts(
            detector=detector, platform=platform, sample=sample,
            results_df=results_df, run_id=tonight, run_date=tonight, key=tonight_key,
        )
        if not no_results else []
    )

    group.verdicts.extend(_failed_display_verdicts(
        suite=suite, detector=detector, platform=platform, sample=sample,
        frames=frames, judgeable=judgeable,
        reliability=reliability, tonight=tonight, hosts=hosts,
        predecessor=predecessor, config_failures=config_failures,
        machines=machines, tonight_key=tonight_key,
    ))

    # Record values the normal engine skipped because the host was unreliable.
    already = {(v.label, v.metric, v.sub_detector) for v in group.verdicts}
    group.verdicts.extend(unjudged_value_verdicts(
        suite=suite, detector=detector, platform=platform, sample=sample,
        frames=judgeable, tonight=tonight, already=already, tonight_key=tonight_key,
    ))

    if reliability.get(tonight_key) is False:
        group.notes.append(
            "tonight's run failed the host reliability check — "
            "metrics were not judged (see the Machine Info tab)"
        )

    if seed_note := _random_seed_note(results_df, tonight):
        group.notes.append(seed_note)
    # A window continuing a replaced platform's or detector's history opens on
    # one of its runs, so its seeds have to be read alongside this group's.
    preceding = _preceding_rows(
        predecessor.frames.get(RESULTS) if predecessor is not None else None, "x_date",
        results_df, "x_date",
        same_platform=predecessor is not None and predecessor.platform == platform,
    )
    seed_frame = (
        pd.concat([preceding, results_df], ignore_index=True)
        if preceding is not None and not preceding.empty and results_df is not None
        else results_df
    )
    group.notes.extend(_windows_spanning_a_seed_change(group.verdicts, seed_frame))

    group.verdicts.extend(config_failures)
    group.job_failures.extend(
        _missing_config_failures(results_df, tonight, configured_labels, key=tonight_key)
    )

    return group


def _failed_display_verdicts(
    *,
    suite: str,
    detector: str,
    platform: str,
    sample: str,
    frames: dict[str, pd.DataFrame | None],
    judgeable: dict[str, pd.DataFrame | None],
    reliability: dict[str, bool | None],
    tonight: str,
    hosts: dict[str, HostFact] | None,
    predecessor: PredecessorRuns | None,
    config_failures: list[MetricVerdict],
    machines: dict[str, str] | None = None,
    tonight_key: str | None = None,
) -> list[MetricVerdict]:
    """Tonight's failed measurements as display-only FAILURE verdicts.

    Reuses the normal detector walk to attach the healthy-only baseline band
    and Δ to a failed measurement. This is a separate walk over judgeable
    history (*judgeable*, each source's frame without failed configs) plus only
    tonight's failed rows of *frames*: the raw value gets the same chart
    geometry as a healthy run but never enters real detector state,
    confirmation, or a later baseline. Only whole-job metrics get one: what a
    failed job's components recorded is a partial run's.

    Tonight's run is the one *tonight_key* names, by default the newest
    release *frames* hold under *tonight* (see
    :func:`~k4bench.analysis.loader.newest_run_key`).
    """
    if tonight_key is None:
        tonight_key = newest_run_key(list(frames.values()), tonight)
    failed_configs = failed_config_keys(frames[RESULTS])
    tonight_failed = {key for key in failed_configs if key[0] == tonight_key}
    if not tonight_failed:
        return []
    display_frames = {}
    for name, frame in frames.items():
        parts = [
            part for part in (judgeable[name], config_rows_for_keys(frame, tonight_failed))
            if part is not None and not part.empty
        ]
        display_frames[name] = pd.concat(parts, ignore_index=True) if parts else None
    display_reliability = {**reliability, tonight_key: True}
    display_series = evaluate_group_series(
        suite=suite, detector=detector, platform=platform, sample=sample,
        frames=display_frames, reliability=display_reliability, hosts=hosts,
        predecessor=predecessor, machines=machines,
    )
    failure_reason = {v.label: v.reason for v in config_failures}
    return [
        dataclasses.replace(
            verdict,
            severity=Severity.FAILURE,
            direction=Direction.NONE,
            reason=failure_reason[verdict.label],
            onset_run_id=None,
            onset_run_date=None,
            last_accepted_run_id=None,
            last_accepted_run_date=None,
            first_confirmed_run_id=None,
            reanchor_run_date=None,
            accepted_step=None,
            history=(),
            region_deltas=(),
            component_deltas=(),
            unjudged=None,
        )
        for verdicts in display_series.values()
        for verdict in verdicts
        if _names_run(verdict, tonight_key) and verdict.sub_detector is None
        and (tonight_key, verdict.label) in tonight_failed
    ]


def _decomposition_window(verdict: MetricVerdict) -> tuple:
    """The window a decomposition of a step — by region or by component — is
    computed and cached under.

    The configuration, then the window identity the whole attribution system
    shares (:func:`k4bench.blame.models.rank_group_key`): run ids join the key
    for a same-release window, whose two runs are the only thing telling it from
    another window inside that release, and nowhere else — a cross-release
    window pools whole releases, so two metrics that stepped across it have one
    answer between them and re-deriving that rule here is how this and the
    sidecar drift apart. Only the window is kept: this key is only ever compared
    within one run group.
    """
    return (verdict.label, *rank_group_key(verdict).window)


def _crosses_into_predecessor(verdict: MetricVerdict) -> bool:
    """Whether *verdict*'s window opens on a run of the platform or detector
    config its series continues (see :mod:`k4bench.regression.lineage`)."""
    return verdict.base_platform != verdict.onset_run_platform or verdict.spans_detector_switch


def _decomposable_configs(
    results_df: pd.DataFrame | None, reliability: dict[str, bool | None],
) -> set[tuple[str, str]]:
    """The config-nights a step's decomposition may read: the judgeable ones
    (:func:`~k4bench.analysis.loader.judgeable_config_keys`) of runs whose host
    was not unreliable. The step was judged without those runs, so its
    decomposition must not measure them."""
    return {
        key for key in judgeable_config_keys(results_df)
        if reliability.get(key[0]) is not False
    }


def _window_ends(
    run_dirs: tuple[str, ...],
    predecessor: PredecessorRuns | None,
    judgeable_configs: set[tuple[str, str]] | None,
    crossing: bool,
) -> tuple[Callable[[tuple, bool], Sequence[str]], set[tuple[str, str]] | None]:
    """Where a decomposition reads the two ends of a window
    (:func:`_decomposition_window`) of a group with *run_dirs*, and which
    config-nights are judgeable there.

    A window crossing into the *predecessor* platform or detector config (a
    series continuing its history; *crossing* says whether any does) reads its
    base end from the predecessor's run directories. Each end contributes only
    its own release's directories, so a release date both published under
    never pools two builds, and the two series meet at
    :func:`_first_measured_night`: this group's runs count from that night on,
    the predecessor's before it.
    """
    if predecessor is None or not crossing:
        return (lambda window, crosses: run_dirs), judgeable_configs
    first_run = _first_measured_night(run_dirs)
    own_dirs = [d for d in run_dirs if Path(d).name >= first_run]
    own_by_release = dirs_by_release(own_dirs)
    predecessor_by_release = dirs_by_release(predecessor.run_dirs)
    if judgeable_configs is not None:
        # Only the nights the base end reads: a key names no detector or
        # platform, so on a night both ran, the predecessor's clean run would
        # vouch for this group's contended one.
        judgeable_configs = judgeable_configs | {
            key for key in _decomposable_configs(
                predecessor.frames.get(RESULTS), predecessor.reliability,
            )
            if key[0].partition("@")[0] < first_run
        }

    def dirs_for(window: tuple, crosses: bool) -> Sequence[str]:
        if not crosses:
            return own_dirs
        base_dirs = [
            str(d) for d in predecessor_by_release.get(window[1], [])
            if d.name < first_run
        ]
        return base_dirs + [str(d) for d in own_by_release.get(window[2], [])]

    return dirs_for, judgeable_configs


def _with_region_deltas(
    group: RunGroupReport,
    run_dirs: tuple[str, ...],
    judgeable_configs: set[tuple[str, str]] | None = None,
    predecessor: PredecessorRuns | None = None,
) -> RunGroupReport:
    """*group* with each confirmed **timing** regression told where inside the
    detector its step landed (:mod:`k4bench.regression.regions`).

    Attached here rather than in the series walk because this is the one place
    that has both the finished verdicts and the run directories the region files
    live in — the same seam the host facts use.

    Deliberately narrow, because region files are per configuration and hold
    per-event arrays: only ``CONFIRMED`` verdicts, only the ``time`` family
    (region data is per-event time and says nothing about a memory step), only
    the two ends of that verdict's own window, and one computation per
    ``(label, window)`` however many metrics share it. On the overwhelming
    majority of nights nothing is confirmed and this does no I/O at all.

    The same read also yields the window's per-event wall times
    (:attr:`~k4bench.regression.models.MetricVerdict.event_profile`), which say
    whether the step is in the typical event or in a few long ones.

    Windows are identified by :func:`_decomposition_window`, so two of them
    inside one release keep their own decompositions instead of one answering
    for the other, and their ends are found by :func:`_window_ends`.
    """
    crossing: dict[tuple, bool] = {
        _decomposition_window(v): _crosses_into_predecessor(v)
        for v in group.verdicts
        if v.severity is Severity.CONFIRMED and v.metric_family == "time"
        and v.last_accepted_run_date and v.onset_run_date
    }
    if not crossing:
        return group
    dirs_for, judgeable_configs = _window_ends(
        run_dirs, predecessor, judgeable_configs, any(crossing.values()),
    )
    computed = {
        window: region_evidence(
            dirs_for(window, crosses), label=window[0],
            base_release=window[1], onset_release=window[2],
            base_run_id=window[3], onset_run_id=window[4],
            judgeable_configs=judgeable_configs,
        )
        for window, crosses in crossing.items()
    }
    verdicts = []
    for v in group.verdicts:
        deltas, profile = (
            computed.get(_decomposition_window(v), ((), None))
            if v.severity is Severity.CONFIRMED and v.metric_family == "time"
            else ((), None)
        )
        if deltas or profile is not None:
            v = dataclasses.replace(v, region_deltas=deltas, event_profile=profile)
        verdicts.append(v)
    group.verdicts = verdicts
    return group


def _with_component_deltas(
    group: RunGroupReport,
    run_dirs: tuple[str, ...],
    judgeable_configs: set[tuple[str, str]] | None = None,
    predecessor: PredecessorRuns | None = None,
) -> RunGroupReport:
    """*group* with each confirmed verdict of a reco job told which of its
    components the step moved (:mod:`k4bench.regression.components`).

    Narrow for the same reasons as :func:`_with_region_deltas`: only
    ``CONFIRMED`` verdicts of a metric that decomposes
    (:data:`~k4bench.regression.components.DECOMPOSED_AS`), only the two ends of
    the verdict's own window, found the same way, and one computation per cost
    and window however many verdicts share it. A job's verdict carries the
    largest :data:`~k4bench.regression.components.MAX_COMPONENTS` movements,
    and a component's verdict its own.
    """
    wanted: dict[tuple, bool] = {
        (quantity, *_decomposition_window(v)): _crosses_into_predecessor(v)
        for v in group.verdicts
        if v.severity is Severity.CONFIRMED and (quantity := decomposed_as(v))
        and v.last_accepted_run_date and v.onset_run_date
    }
    if not wanted:
        return group
    dirs_for, judgeable_configs = _window_ends(
        run_dirs, predecessor, judgeable_configs, any(wanted.values()),
    )
    computed = {
        key: component_deltas(
            dirs_for(key[1:], crosses), label=key[1], quantity=key[0],
            base_release=key[2], onset_release=key[3],
            base_run_id=key[4], onset_run_id=key[5],
            judgeable_configs=judgeable_configs,
        )
        for key, crosses in wanted.items()
    }
    verdicts = []
    for v in group.verdicts:
        deltas = (
            computed.get((decomposed_as(v), *_decomposition_window(v)), ())
            if v.severity is Severity.CONFIRMED else ()
        )
        deltas = (
            tuple(d for d in deltas if d.component == v.sub_detector)
            if v.sub_detector is not None else deltas[:MAX_COMPONENTS]
        )
        if deltas:
            v = dataclasses.replace(v, component_deltas=deltas)
        verdicts.append(v)
    group.verdicts = verdicts
    return group


#: How each suite's confirmed steps are taken apart: a simulated detector's by
#: region, a reco job's by component.
_DECOMPOSITIONS = {SIM: _with_region_deltas, RECO: _with_component_deltas}


def group_report_from_run_dirs(
    suite: str,
    detector: str,
    platform: str,
    sample: str,
    run_dirs: tuple[str, ...],
    *,
    predecessor: Callable[[], PredecessorRuns | None] | None = None,
) -> RunGroupReport | None:
    """Build one triple's report from already-local run directories of
    *suite* (ordered oldest → newest; each directory's name is its nightly
    date), judging what the suite's sources say it is judged on.

    *predecessor* loads the platform or detector config this one replaced,
    whose series this group's continue; it never contributes a verdict, a
    release, a failure or a timing. A caller gives it while *run_dirs* do not
    fill the window themselves (:data:`FETCH_WINDOW_RUNS`), counting its
    unreliable nights as well.
    """
    if not run_dirs:
        return None
    # Tonight is the newest date's run, and of two releases benchmarked on that
    # date the newer: the other re-measured a release the series already holds.
    newest = max(Path(d).name for d in run_dirs)
    tonight_dir = max(
        (Path(d) for d in run_dirs if Path(d).name == newest), key=run_dir_identity,
    )
    tonight, tonight_release = run_dir_identity(tonight_dir)
    tonight_meta = parse_run_dir(tonight_dir)
    frames = _frames(suite, run_dirs)
    results_df = frames[RESULTS]
    machine_df = build_machine_info_trend(run_dirs)
    reliability = run_reliability_map(results_df, machine_df)
    before = predecessor() if predecessor is not None else None
    group = _group_report_from_frames(
        suite, detector, platform, sample,
        frames=frames, reliability=reliability, tonight=tonight,
        hosts=host_facts(machine_df),
        configured_labels=tonight_meta["configured_labels"],
        predecessor=before,
        machines=cpu_models(machine_df),
        tonight_key=run_key(tonight, tonight_release),
    )
    if group is None:
        return None
    # A night that wrote no result CSV has no provenance in its (absent) rows;
    # run_info still names the stack that failed, the CI run that ran it and
    # the geometry it loaded. The CI run is what ties the night to its batch
    # (_same_batch, report_covers_run): without it a fan-out whose every job
    # failed before writing a CSV reads as one that uploaded nothing.
    if not group.k4h_release:
        group.k4h_release = tonight_meta["k4h_release"] or ""
    if not group.github_run_url:
        group.github_run_url = tonight_meta["github_run_url"] or None
    if not group.geometry_path:
        group.geometry_path = tonight_meta["xml_path"] or ""
    group.history_run_urls = tuple(
        url
        for d in run_dirs
        if Path(d).name == tonight and Path(d) != tonight_dir
        and (url := parse_run_dir(Path(d))["github_run_url"])
    )
    return _DECOMPOSITIONS[suite](
        group, run_dirs, _decomposable_configs(results_df, reliability), predecessor=before,
    )


def _newest_date(stacks_dates: dict[str, list[str]], as_of: str | None) -> str | None:
    """The newest run date of a listing, on or before *as_of*."""
    return max(
        (d for dates in stacks_dates.values() for d in dates if as_of is None or d <= as_of),
        default=None,
    )


def _retired_by(
    data_url: str, suite: str, triple: tuple[str, str, str],
    discovered: set[tuple[str, str, str]], *, as_of: str | None, reads: ReportReads,
) -> tuple[str, str, str, str] | None:
    """The successor that retired *triple*, with that successor's newest run
    date, or ``None`` when nothing did.

    A successor whose newest run is more than :data:`MISSING_RUN_GRACE_DAYS`
    newer than *triple*'s newest makes the report night as much older, so
    :func:`_finalize_report` would drop *triple*'s group whatever it held:
    replaced, or stale. That holds unless *triple*'s run belongs to tonight's
    batch, and a batch's jobs start within a day of each other, not a week.
    Its runs are then not read for their own report, only, through the
    successor, as the series it continues.

    *triple*'s own listing is read through *reads*, and its failure raises as
    a read of *triple* would. A successor's listing that is not answered
    decides nothing: *triple* is then read.
    """
    detector, platform, sample = triple
    successors = [
        (d, p, sample) for d, p in successor_series(detector, platform, suite)
        if (d, p, sample) in discovered
    ]
    if not successors:
        return None
    own = _newest_date(
        reads(partial(reads.run_dates, data_url, suite, *triple), "/".join(triple)), as_of,
    )
    if own is None:
        return None
    for successor in successors:
        try:
            listed = reads(
                partial(reads.run_dates, data_url, suite, *successor), "/".join(successor),
            )
        except requests.RequestException:
            continue
        newest = _newest_date(listed, as_of)
        if newest is not None and (
            pd.Timestamp(newest) - pd.Timestamp(own)
        ).days > MISSING_RUN_GRACE_DAYS:
            return (*successor, newest)
    return None


def build_nightly_report(
    data_url: str,
    suite: str,
    cache_dir: str | None = None,
    *,
    fetch_window_runs: int = FETCH_WINDOW_RUNS,
    as_of: str | None = None,
    night: str | None = None,
    reads: ReportReads | None = None,
) -> NightlyReport:
    """Build *suite*'s cross-detector report for the most recent nightly.

    The report night is the newest run date seen across all triples. A triple
    dated earlier is still reported normally when its CI run says it came from
    the report night's own batch, whatever the gap between the two dates (see
    :func:`_same_batch`); for a night whose runs carry no CI run at all, a lag
    of up to :data:`SAME_BATCH_LAG_DAYS` stands in for that. Anything else gets
    a *missing run* job failure (a hard crash uploads nothing, so absence is
    itself the failure signal) — unless it is stale by more than
    :data:`MISSING_RUN_GRACE_DAYS`, in which case it is treated as retired and
    dropped.

    *as_of* truncates every triple's history to runs on or before that night
    (see :func:`build_group_report`), making the report night the newest run
    ≤ *as_of* — the historical-backfill seam. *night* reports a night newer
    than every run found, as one missing run per triple (see
    :func:`_finalize_report`) — the outage seam.

    Every read goes through *reads* (:class:`ReportReads`; a fresh one when
    ``None``): strict, retried, and bounded in time for the whole report.
    Discovery — which triples exist — comes first and raises when the store
    still does not answer, failing the whole report: a triple discovery missed
    could not even be named as not judged. A triple whose own runs cannot be
    read, whose report cannot be built from them, or that was not reached
    before reads stopped is reported as not judged
    (:attr:`RunGroupReport.unread`) and the rest of the report stands.

    A triple a successor retired (:func:`_retired_by`) is not read for a
    report of its own, which would only be dropped: its runs are read, if at
    all, as the series the successor continues.
    """
    reads = reads or ReportReads()
    triples: list[tuple[str, str, str]] = []
    for detector in reads(partial(list_detectors, data_url, suite), suite):
        for platform in reads(
            partial(list_platforms, data_url, suite, detector), detector,
        ):
            stack_samples = reads(
                partial(scan_stack_samples, data_url, suite, detector, platform, strict=True),
                f"{detector}/{platform}",
            )
            triples += [
                (detector, platform, sample)
                for sample in sorted({s for ss in stack_samples.values() for s in ss})
            ]

    groups: list[RunGroupReport] = []
    discovered = set(triples)
    retired: set[tuple[str, str, str]] = set()
    for detector, platform, sample in triples:
        started = _clock()
        try:
            if by := _retired_by(
                data_url, suite, (detector, platform, sample), discovered,
                as_of=as_of, reads=reads,
            ):
                _log.info(
                    "build_nightly_report: not reading %s/%s/%s — retired by %s/%s/%s, "
                    "which last ran %s", detector, platform, sample, *by,
                )
                retired.add((detector, platform, sample))
                continue
            group = build_group_report(
                data_url, suite, cache_dir, detector, platform, sample,
                fetch_window_runs=fetch_window_runs, as_of=as_of, reads=reads,
            )
        except ReadsStopped as exc:
            _log.warning("build_nightly_report: not reading %s/%s/%s — %s",
                         detector, platform, sample, exc)
            group = _unread_group(detector, platform, sample, exc)
        except Exception as exc:
            _log.exception(
                "build_nightly_report: not judging %s/%s/%s", detector, platform, sample,
            )
            if isinstance(exc, requests.RequestException):
                reads.triple_failed()
            group = _unread_group(detector, platform, sample, exc)
        else:
            reads.triple_read()
            _log.info(
                "build_nightly_report: read %s/%s/%s in %.0f s",
                detector, platform, sample, _clock() - started,
            )
        if group is not None:
            groups.append(group)

    return _finalize_report(groups, suite, night=night, retired=retired)


def build_nightly_report_local(
    data_dir: str,
    suite: str,
    *,
    fetch_window_runs: int = FETCH_WINDOW_RUNS,
    as_of: str | None = None,
    night: str | None = None,
) -> NightlyReport:
    """Like :func:`build_nightly_report`, but over a local directory tree with
    the same layout as EOS (:mod:`k4bench.layout`)
    (used by the integration test and for offline dry-runs; no network).
    *as_of* truncates each sample's runs the same way, and *night* reports an
    outage night the same way."""
    root = Path(data_dir)
    groups: list[RunGroupReport] = []

    def _window(
        run_paths: list[Path], runs: int = fetch_window_runs, until: str | None = as_of,
    ) -> tuple[str, ...]:
        # Ordered by date, then release directory, as the remote window is.
        return tuple(
            str(p) for p in sorted(run_paths, key=lambda p: (p.name, p.parent.parent.name))
            if until is None or p.name <= until
        )[-runs:]

    # Every series first: a successor continues its predecessor's runs, which
    # can live under another platform or another detector config.
    # Each sample's run dirs are collected across all stacks.
    per_series: dict[tuple[str, str], dict[str, list[Path]]] = {}
    for run in iter_run_dirs(root, suite):
        per_sample = per_series.setdefault((run.detector, run.platform), {})
        per_sample.setdefault(run.sample, []).append(run.path)

    def _predecessor(
        candidates: tuple[tuple[str, str], ...], sample: str, missing: int, until: str,
    ) -> PredecessorRuns | None:
        for candidate in candidates:
            run_dirs = _window(per_series.get(candidate, {}).get(sample, []), missing, until)
            if (runs := predecessor_runs(suite, *candidate, run_dirs)) is not None:
                return runs
        return None

    for (detector, platform), per_sample in per_series.items():
        candidates = predecessor_series(detector, platform, suite)
        for sample, run_paths in sorted(per_sample.items()):
            run_dirs = _window(run_paths)
            before = _continued_window(run_dirs, fetch_window_runs) if candidates else None
            group = group_report_from_run_dirs(
                suite, detector, platform, sample, run_dirs,
                predecessor=partial(_predecessor, candidates, sample, *before)
                if before else None,
            )
            if group is not None:
                groups.append(group)
    return _finalize_report(groups, suite, night=night)


def _batch_key(run_url: str) -> str:
    """The workflow run a CI run URL names, as a comparable key.

    ``nightly_benchmark.sh`` builds the URL from ``GITHUB_RUN_ID``, so the run
    id is what actually names the batch and the rest of the URL is presentation
    — which drifts: a trailing slash, an ``/attempts/2`` suffix on a re-run.
    Keeping the repository prefix keeps two repositories' run 900 apart; an
    unrecognised shape is compared whole, since guessing would be worse.
    """
    prefix, marker, rest = run_url.partition("/actions/runs/")
    if not marker:
        return run_url.rstrip("/")
    return f"{prefix.rstrip('/')}{marker}{rest.strip('/').split('/')[0]}"


def _batch_keys(groups: list[RunGroupReport], report_night: str) -> set[str]:
    """The CI runs that produced the report night's own measurements.

    Every triple of one nightly is benchmarked by the same workflow run —
    ``nightly.yml`` fans out over detectors with ``uses:``, and a reusable
    workflow runs inside its caller's run — so ``github_run_url`` identifies the
    *batch*, not the job. Empty for a night whose runs predate the field, which
    is what makes it a fallback rather than a requirement.
    """
    return {
        _batch_key(g.github_run_url) for g in groups
        if g.run_date == report_night and g.github_run_url
    }


def _same_batch(group: RunGroupReport, batch: set[str], age_days: int) -> bool:
    """Whether *group*'s run belongs to the report night's batch despite being
    dated earlier.

    A batch that starts near midnight splits across two dates — each job is
    stamped when it starts — so a lagging run is routinely one of tonight's own
    measurements. It is equally routinely a triple whose job crashed and
    uploaded nothing, and the two are indistinguishable by date. The CI run
    tells them apart exactly: same run, same batch — however far apart the two
    dates are, since a job that queues long enough starts whenever it starts.

    Once the report night names a CI run, a lagging run that names none cannot
    be from it: the jobs of one batch all run the same workflow, so they all
    record it or none do. Such a run is older data, and saying *missing* about
    it is the answer that can be checked. Only a report night with no CI run at
    all falls back to :data:`SAME_BATCH_LAG_DAYS`.
    """
    if batch:
        url = group.github_run_url
        return bool(url and _batch_key(url) in batch)
    return age_days <= SAME_BATCH_LAG_DAYS


def report_covers_run(report: NightlyReport, run_id: str) -> bool:
    """Whether *run_id*'s benchmark jobs produced any of this report's runs.

    The question a nightly's report job has to answer before publishing: a
    fan-out where every job failed uploads nothing, and the newest run on EOS
    is then still the previous night's — a report built from it would republish
    and re-mail verdicts that night already sent. One group naming the run is
    enough, whatever its date: a batch is stamped per job start, so its own
    runs can straddle midnight.

    Compares run ids rather than URLs, so a re-run's ``/attempts/2`` suffix
    still matches (see :func:`_batch_key`).
    """
    if not run_id:
        return False
    keys = {_batch_key(g.github_run_url) for g in report.groups if g.github_run_url}
    return any(k.rpartition("/actions/runs/")[2] == run_id for k in keys)


def report_holds_run_as_history(report: NightlyReport, run_id: str) -> bool:
    """Whether *run_id*'s benchmark jobs uploaded runs this report holds only
    as history: older releases filed under a date that also holds a newer
    release's run, which is that night's (see
    :attr:`~k4bench.regression.models.RunGroupReport.history_run_urls`).

    A pinned dispatch of an older release on a night the nightly already
    benchmarked a newer one ends here. Its runs enter their own release's
    history, and the night stays the nightly's to report.
    """
    if not run_id:
        return False
    keys = {_batch_key(url) for g in report.groups for url in g.history_run_urls}
    return any(k.rpartition("/actions/runs/")[2] == run_id for k in keys)


class Coverage(str, Enum):
    """What a report says about a benchmark fan-out (:func:`fanout_coverage`).

    ``COVERED`` — the fan-out uploaded a run judged by this report.
    ``HISTORY_ONLY`` — every triple was read and the fan-out appears only in
                  the history of older releases filed on the same night.
    ``ABSENT``  — every triple was read and none came from it: it uploaded
                  nothing, which is tonight's outage.
    ``UNKNOWN`` — an unread triple could hold a run to judge for this fan-out.
    """

    COVERED = "covered"
    HISTORY_ONLY = "history_only"
    ABSENT = "absent"
    UNKNOWN = "unknown"


def fanout_coverage(report: NightlyReport, run_id: str) -> Coverage:
    """Whether *report* covers the fan-out *run_id*, and whether it can tell.

    An unread triple carries no CI run (:attr:`RunGroupReport.unread`), so
    :func:`report_covers_run` alone would read a fan-out whose every upload
    sits in an unreadable tree as one that uploaded nothing.
    """
    if report_covers_run(report, run_id):
        return Coverage.COVERED
    if any(g.unread for g in report.groups):
        return Coverage.UNKNOWN
    if report_holds_run_as_history(report, run_id):
        return Coverage.HISTORY_ONLY
    return Coverage.ABSENT


def _finalize_report(
    groups: list[RunGroupReport], suite: str, *, night: str | None = None,
    retired: Collection[tuple[str, str, str]] = (),
) -> NightlyReport:
    """Resolve the report night and turn stale triples into missing-run
    failures (or drop them as retired past the grace period).

    Triples that ran in the report night's own batch are reported as they are
    even when dated earlier (see :func:`_same_batch`): they belong to this
    night, and their verdicts are this night's news.

    *night* names the night to report when it is newer than every run found —
    a night whose benchmarking uploaded nothing, whose news is exactly that.
    Every triple is then a missing run, and the lag fallback of
    :func:`_same_batch` is off: with no run of its own the night names no CI
    run, and adopting last night's runs into a batch that produced nothing
    would report their verdicts a second time under tonight's date. A *night*
    that is not newer is ignored; a report covers the runs it holds.

    A triple the report could not read (:attr:`RunGroupReport.unread`) holds
    no run, so it takes no part in choosing the night and is never stale: it
    is dated on the report night it was not judged for, and dropped only when
    it is replaced. With no run read at all and no *night*, that date is
    empty, as the report's is. A successor counts as having run once the store
    lists it, read or not, so an old series whose tree cannot be read is not
    reported as not judged in place of being retired. The *retired* triples
    the report did not read (see :func:`_retired_by`) were listed, so they
    count as having run too."""
    reported = {(g.detector, g.platform, g.sample) for g in groups} | set(retired)

    def replaced(g: RunGroupReport) -> bool:
        return any(
            (detector, platform, g.sample) in reported
            for detector, platform in successor_series(g.detector, g.platform, suite)
        )

    unread = [g for g in groups if g.unread and not replaced(g)]
    runs = [g for g in groups if not g.unread]
    forced = False
    report_night = ""
    if runs:
        newest = max(g.run_date for g in runs)
        forced = night is not None and night > newest
        report_night = night if forced else newest
        night_ts = pd.Timestamp(report_night)
        batch = _batch_keys(runs, report_night)
        kept: list[RunGroupReport] = []
        for g in runs:
            if g.run_date == report_night:
                kept.append(g)
                continue
            age_days = (night_ts - pd.Timestamp(g.run_date)).days
            if not forced and _same_batch(g, batch, age_days):
                # Say which of the two answers this is. A CI run match is a
                # fact about where the measurement came from; the date fallback
                # is an assumption, and a report that blurs them is claiming
                # more than it knows.
                g.notes.append(
                    f"run is dated {g.run_date}, this report {report_night} — "
                    + (
                        "same CI run as tonight's other jobs, and a job is "
                        "dated when it starts, so this batch crossed midnight"
                        if batch else
                        "this run records no CI run, and is taken as part of "
                        "tonight's batch because a batch that starts near "
                        "midnight splits across two dates"
                    )
                )
                kept.append(g)
                continue
            if replaced(g):
                # Its successor has run, so nothing expects this series to.
                # Before that night a backfill still reports a night it missed.
                _log.info(
                    "_finalize_report: dropping %s/%s/%s — replaced by a platform "
                    "or detector config that has run (last run %s)",
                    g.detector, g.platform, g.sample, g.run_date,
                )
                continue
            if age_days > MISSING_RUN_GRACE_DAYS:
                _log.info(
                    "_finalize_report: dropping stale triple %s/%s/%s "
                    "(last run %s)", g.detector, g.platform, g.sample, g.run_date,
                )
                continue
            # Stale night's verdicts are not tonight's news — keep only the
            # hard signal that tonight's run is missing. The reliability flag
            # and the CI runs describe the group's own (old) night, not the
            # report night: a link to them points a reader of tonight's
            # failure at a job that succeeded.
            g.verdicts = []
            g.notes = []
            g.reliable = None
            g.github_run_url = None
            g.history_run_urls = ()
            g.job_failures = [
                f"{MISSING_RUN_FAILURE} {report_night} (latest is {g.run_date})"
            ]
            kept.append(g)
        runs = kept
    elif unread and night is not None:
        forced, report_night = True, night
    for g in unread:
        g.run_date = g.run_id = report_night
    kept_ids = {id(g) for g in (*runs, *unread)}
    groups = [g for g in groups if id(g) in kept_ids]

    return NightlyReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        groups=groups,
        night=night if forced else "",
        suite=suite,
    )
