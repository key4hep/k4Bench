"""Dataclasses and enums for the nightly regression report.

The severity and direction axes are kept separate rather than cross-producted
into one enum: severity says *how much attention* a metric deserves, direction
says *which way* it moved. Neither carries a good/bad judgment — direction is
a plain sign, not an evaluation, since a step in either direction can equally
be an optimization, a deliberate change, or a bug.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from k4bench.layout import SIM

#: Opening words of the job failure a report records for a triple that uploaded
#: no run for the report night. Part of the report's wire format — reports are
#: read back by whatever dashboard is deployed, so the writer
#: (``report_builder._finalize_report``) and the readers
#: (:attr:`RunGroupReport.missing_run`) share this one constant rather than
#: each spelling the sentence out.
MISSING_RUN_FAILURE = "no run uploaded for"

#: Opening words of the job failure a report records for a triple it could not
#: judge at all: its runs could not be read from the store, or its report could
#: not be built from what was read. Distinct from :data:`MISSING_RUN_FAILURE` —
#: the runs may well be there — and from a benchmark failure, which is a
#: statement about the run. Part of the report's wire format like that one; the
#: reader is :attr:`RunGroupReport.unread`.
UNREAD_FAILURE = "not judged:"


class Severity(str, Enum):
    """How much attention a metric verdict deserves.

    ``OK``        — inside the baseline's normal variation.
    ``WATCH``     — first night crossing both detection gates; shown in the
                    report but not alerted on (see the two-strike rule in
                    :mod:`k4bench.regression.engine`).
    ``CONFIRMED`` — crossed both gates on two consecutive reliable nights.
    ``FAILURE``   — hard job failure (non-zero returncode / missing run);
                    bypasses confirmation and always alerts immediately.
    ``UNKNOWN``   — not judged; never a flag. See :class:`Unjudged` for why.
    """

    OK = "OK"
    WATCH = "WATCH"
    CONFIRMED = "CONFIRMED"
    FAILURE = "FAILURE"
    UNKNOWN = "UNKNOWN"


class Direction(str, Enum):
    """Which way a flagged metric moved. ``NONE`` for OK/UNKNOWN/FAILURE.

    Purely the mechanical sign of the change — ``UP``/``DOWN`` make no claim
    about whether the move is desirable. A metric going down is not an
    "improvement" any more than one going up is a "regression" in the
    colloquial sense: either can be a deliberate change, an optimization, or
    a bug, and the report leaves that call to a human.
    """

    NONE = "NONE"
    UP = "UP"
    DOWN = "DOWN"


class Unjudged(str, Enum):
    """Why a metric carries no verdict.

    ``Severity.UNKNOWN`` says only that nothing was judged; it does not say why,
    and the three causes call for different words in the report.
    ``REPORTED_ONLY`` is a property of the metric and is the same number every
    night, while the other two are properties of the night — a summary that
    adds them together describes neither. ``MACHINE_CHANGE`` is a property of
    the night too: the series moved to another CPU there.
    """

    INSUFFICIENT_HISTORY = "insufficient_history"
    UNRELIABLE_HOST = "unreliable_host"
    REPORTED_ONLY = "reported_only"
    #: The first release measured on a different CPU model: it sets the level
    #: the series is judged against from then on.
    MACHINE_CHANGE = "machine_change"


#: Reason text stored by the two report-builder paths. Reports without the
#: machine-readable cause still carry these strings, which
#: :func:`unjudged_cause` uses as a compatibility fallback.
UNRELIABLE_HOST_REASON = "unreliable host — value recorded but not judged"
REPORTED_ONLY_REASON = (
    "recorded but not judged — reports the same measurement as an "
    "already-judged metric"
)
_INSUFFICIENT_HISTORY_FRAGMENT = "reliable baseline runs"


@dataclass(frozen=True)
class SeriesId:
    """Identity of one metric history: the axes that must never be pooled.

    A ``(detector, platform, sample)`` triple is one independent run group
    (different platforms/samples have independent baselines); ``label`` is the
    benchmark config within the run, ``metric`` the column evaluated, and
    ``sub_detector`` the region name for region-level metrics only.
    ``metric_family`` selects the practical-effect floor in the engine.
    """

    detector: str
    platform: str
    sample: str
    label: str
    metric_family: str
    metric: str
    sub_detector: str | None = None


@dataclass(frozen=True)
class HostFact:
    """The machine a release's nights were benchmarked on.

    Recorded alongside the measurement because a benchmark host is part of what
    produced the number: a step that lands exactly where the runs moved to a
    different machine — or to the same machine with a different core count — has
    an explanation that no code change competes with. The nightly reliability
    check already rejects a *contended* host, but a perfectly healthy host that
    is simply a different one is invisible to it, and that is the case this
    carries.

    ``cpu_cores`` is the logical core count, ``None`` when the run recorded no
    machine info.
    """

    name: str
    cpu_cores: int | None = None


@dataclass(frozen=True)
class HostLevel:
    """What one machine measured for a release: the median of its nights.

    A release measured on two machines has one level but can hide two, and
    "the step appeared when the fleet changed" is only a claim about the fleet if
    the machine that measured both sides moved too. Keeping each machine's own
    level is what lets a reader tell a step one host reproduced from one only a
    newly added host produced.

    ``value`` is never ``None``: a machine with no finite level for the release
    is simply not listed, so "no measurement" has one representation.
    """

    host: HostFact
    value: float


#: The shape of the container nodenames written into legacy reports: 12 or 64
#: lowercase hexadecimal characters, the short and long forms Docker and Podman
#: use. Shape alone cannot identify a container — these are also valid, if very
#: unusual, hostnames — so callers must combine it with contextual evidence.
_LEGACY_CONTAINER_ID = re.compile(r"^[0-9a-f]{12}$|^[0-9a-f]{64}$")


def looks_like_container_id(raw: str) -> bool:
    """Whether *raw* has the nodename shape of a Docker/Podman container.

    This is a shape test, not an identity test. A bare hexadecimal string is a
    valid hostname too, so it must never be discarded on this evidence alone.
    The blame evidence combines two such changing names with an unchanged known
    core count before treating them as legacy container IDs.
    """
    return _LEGACY_CONTAINER_ID.fullmatch(raw) is not None


@dataclass(frozen=True)
class RegionDelta:
    """How much one sub-detector region's per-event time moved across a change
    window.

    A run-level step is a single number, and a single number names no mechanism:
    "ALLEGRO got 21% slower" and "the HCAL barrel got 14× slower while everything
    else stood still" are the same measurement, but only the second can be
    matched against a diff. The region timing that answers this is recorded by
    the ``k4BenchRegionTimingAction`` plugin on every run; this is that
    decomposition, computed across the two releases the change entered between.

    ``base``/``onset`` are the per-event median times (seconds) on each end of
    the window, ``None`` when that end recorded nothing for the region — a region
    that only appears on one side is a real event (a detector added or removed)
    and must stay distinguishable from one that stayed flat. ``delta`` is the
    signed move, and is what the regions are ranked by.
    """

    region: str
    base: float | None
    onset: float | None
    delta: float


@dataclass(frozen=True)
class ComponentDelta:
    """How one component of a reco job — an algorithm or a service — moved
    across a change window.

    A confirmed step is one number for the whole job, or for one of its
    components; this is the job taken apart. The k4Bench auditor records each
    component's own cost (``_components.json``) and the memory pass the heap
    each one holds (``_heap.json``), so the decomposition names the algorithm
    whose own cost moved and the stack package it is defined in.

    ``base``/``onset`` are the component's cost at each end of the window — in
    what the verdict's metric measures: its own time per event, in initialize,
    over the whole job, or the heap it holds — each the median of that end's
    nights, and ``None`` where that end did not record the component. ``delta``
    is the signed move, and is what the components are ranked by.

    ``package`` is the stack package whose install holds the component's
    library, empty when it could not be placed. It is where the component is
    *defined*, not necessarily the code its time is spent in: a service
    building the geometry spends it in DD4hep, a reader in podio and ROOT.
    ``instructions_change`` is the relative change of the instructions the
    component retired over the same span — the work it did, which the host does
    not move — and ``None`` where they were not counted at both ends, and for a
    memory step.
    """

    component: str
    base: float | None
    onset: float | None
    delta: float
    package: str = ""
    instructions_change: float | None = None


@dataclass(frozen=True)
class LongEvent:
    """One of the longest events at one end of a change window.

    ``event`` is the event's number within its job, ``seconds`` its wall time,
    and ``region``/``region_seconds`` the detector region that took the largest
    share of it — empty and ``None`` when the run recorded no region for it.
    """

    event: int
    seconds: float
    region: str = ""
    region_seconds: float | None = None


@dataclass(frozen=True)
class EventSample:
    """The per-event wall times at one end of a change window, summarised.

    Read from the per-event records of the region-timing plugin, warm-up event
    excluded. A window end measured on several nights is summarised night by
    night and the nights' figures are combined by their median, the way the
    engine combines a release's nights; ``nights`` says how many there were.

    ``stepping_mean`` is the mean per-event time spent in Geant4 stepping,
    summed over *every* region the plugin charges (``unattributed`` included),
    so ``mean - stepping_mean`` is the per-event time outside stepping.
    ``mean_without_longest`` is the mean once the single longest event is left
    out. ``longest`` lists the longest events, longest first; with a fixed
    random seed the same event numbers recur on every night of one release.
    """

    nights: int
    n_events: int
    mean: float
    median: float
    stepping_mean: float | None = None
    mean_without_longest: float | None = None
    longest: tuple[LongEvent, ...] = ()


@dataclass(frozen=True)
class MatchedEvent:
    """One event number's wall time at both ends of a window — ``None`` where
    that end did not simulate it. With a fixed random seed an event is
    simulated identically until the geometry or physics it meets changes, so
    one event number taking a very different time at the two ends is an event
    whose simulation changed."""

    event: int
    base: float | None
    onset: float | None


@dataclass(frozen=True)
class EventProfile:
    """How the distribution of per-event times differs between the two ends of
    a timing step's window.

    A mean over a few hundred events is a statistic about its slowest events
    as much as about the typical one: a single event that takes tens of seconds
    moves the mean of a thousand half-second events by several percent. This is
    what tells a step in the typical event from one carried by a handful of
    events, and a step inside detector stepping from one outside it.

    ``matched`` follows every event among either end's longest to the other
    end, longest first.
    """

    base: EventSample
    onset: EventSample
    matched: tuple[MatchedEvent, ...] = ()


@dataclass(frozen=True)
class ReleasePoint:
    """One Key4hep release in a metric's recent history.

    The unit is the **release**, not the night, because that is the unit the
    engine judges on: nights sharing a ``run_date`` are repeat measurements of
    one software state, and rendering them as separate data points would show a
    stable metric wobbling under a stack that never changed.

    ``value`` is the median of the release's *judged* nights — the same values
    the engine's own release-median rule reads — falling back to whatever the
    release recorded when none of its nights could be judged. ``n_runs`` and
    ``n_judged`` are what makes that fallback readable rather than misleading:
    ``n_judged=0`` says the level shown was never assessed (an unreliable host,
    or a series still warming up), which is a different fact from a release that
    was measured and found flat. A release that recorded nothing at all is not a
    point here — a gap in the tail is a gap, never a zero.

    ``severity``/``direction`` are the engine's own read of the release (its
    worst night, and which way that night moved), so a history tail carries not
    just the levels but which of them were flagged at the time — the difference
    between a series that has stepped once and one that trips every other week.

    ``hosts`` names the machines that produced the release's nights (see
    :class:`HostFact`) — normally one, and more only when a release was measured
    on several. ``host_levels`` is each of those machines' own level, chosen by
    the same judged-first rule as ``value`` and listed in ``hosts`` order; it is
    empty on reports written before it existed.
    """

    run_date: str
    value: float | None
    n_runs: int = 0
    n_judged: int = 0
    severity: Severity = Severity.UNKNOWN
    direction: Direction = Direction.NONE
    hosts: tuple[HostFact, ...] = ()
    #: The platform that measured this release when it is not the verdict's own
    #: — a series continuing a replaced platform's history (see
    #: :mod:`k4bench.regression.lineage`). ``None`` means the verdict's platform.
    platform: str | None = None
    host_levels: tuple[HostLevel, ...] = ()
    #: The detector config that measured this release when it is not the
    #: verdict's own — a series continuing a replaced geometry version's
    #: history. ``None`` means the verdict's detector.
    detector: str | None = None


@dataclass(frozen=True, slots=True)
class AcceptedStep:
    """The confirmed change a series' baseline is settling after.

    Every field means what the :class:`MetricVerdict` field of the same name
    means on a verdict that confirms the change. ``value`` is the median the
    confirming release measured, ``baseline_median`` the level before it, so
    the size stays known once the baseline has moved onto the new level."""

    direction: Direction
    value: float
    baseline_median: float
    pct_change: float | None
    first_confirmed_run_id: str
    onset_run_id: str
    onset_run_date: str
    last_accepted_run_id: str | None = None
    last_accepted_run_date: str | None = None
    last_accepted_platform: str | None = None
    onset_platform: str | None = None
    last_accepted_detector: str | None = None
    onset_detector: str | None = None


@dataclass(frozen=True, slots=True)
class MetricVerdict:
    """The engine's judgement of one metric on one night.

    ``run_id`` is the nightly run directory name; ``run_date`` is the *Key4hep
    release* the run measured, not the date it ran. The two differ often — the
    nightly build does not publish every day, so consecutive runs frequently
    re-measure one release. Anything correlating a verdict with the software
    stack must key on ``run_date``.

    ``onset_*`` and ``last_accepted_*`` bound the window a ``CONFIRMED`` change
    entered in, and are ``None`` on every other severity. Confirmation is a
    two-strike rule, so the night a change is *reported* is one reliable night
    after the night it first *appeared*: ``onset_*`` identifies that first
    night, and ``last_accepted_*`` the newest night before it whose value ruled
    that change out — one within baseline variation, or one that tripped the
    opposite way and so sat even further from the changed level. The change
    therefore landed in ``(last_accepted, onset]`` — the interval to search for
    a cause. ``last_accepted_*`` is ``None`` when no such night exists (a
    change confirmed before the series ever settled), which makes the window
    open-ended rather than empty. A change confirmed late, once the baseline
    narrowed onto a level the series had already reached, has its onset on the
    first night at that level instead of the WATCH night (see
    :func:`~k4bench.regression.engine.evaluate_series`).

    ``first_confirmed_run_id`` names the night a ``CONFIRMED`` change was
    first confirmed for its release (``None`` on every other severity). It
    equals ``run_id`` on that first night; on a later night of the same
    release re-confirming the change it points back — letting the report and
    email render a repeat as a repeat rather than fresh news.

    ``value`` is the number that was measured, and every statistic beside it —
    ``baseline_median``, ``baseline_mad``, ``pct_change``, ``z_score`` —
    describes that same series, so the whole verdict is on one basis and a
    reader never has to guess which.

    Slotted because a nightly report holds thousands of verdicts and the
    dashboard keeps parsed reports in memory: it cuts a parsed report to about
    a third of its size.
    """

    detector: str
    platform: str
    sample: str
    label: str
    metric_family: str
    metric: str
    sub_detector: str | None
    run_id: str
    run_date: str
    value: float | None
    baseline_median: float | None
    baseline_mad: float | None
    pct_change: float | None
    z_score: float | None
    severity: Severity
    direction: Direction
    reason: str
    onset_run_id: str | None = None
    onset_run_date: str | None = None
    last_accepted_run_id: str | None = None
    last_accepted_run_date: str | None = None
    first_confirmed_run_id: str | None = None
    #: A bounded, release-level tail of this metric's own history, oldest first
    #: and ending at this verdict's release (see
    #: :mod:`k4bench.regression.history`). Carried on ``CONFIRMED`` verdicts
    #: only: it exists so a reader — the blame ranker above all — can weigh a
    #: step against the series it stepped out of, and every other severity is
    #: either not attributed or not a step. Empty everywhere else, and empty on
    #: reports written before the field existed.
    history: tuple[ReleasePoint, ...] = ()
    #: Where inside the detector this step landed (see :class:`RegionDelta`),
    #: largest movement first. Carried on ``CONFIRMED`` *timing* verdicts only —
    #: region data is per-event time, so it explains a time step and says nothing
    #: about a memory one — and empty when the run recorded no region timing.
    region_deltas: tuple[RegionDelta, ...] = ()
    #: The per-event times at the two ends of this step's window (see
    #: :class:`EventProfile`). Carried where :attr:`region_deltas` is — on
    #: ``CONFIRMED`` timing verdicts whose window ends both recorded per-event
    #: region timing — and ``None`` everywhere else, including every report
    #: written before the field existed.
    event_profile: EventProfile | None = None
    #: Which components of a reco job this step moved (see
    #: :class:`ComponentDelta`), largest movement first — only the verdict's own
    #: component for a component's verdict. Carried on ``CONFIRMED`` verdicts of
    #: a job that recorded its components at both ends of the window, and empty
    #: everywhere else, including every report written before the field existed.
    component_deltas: tuple[ComponentDelta, ...] = ()
    #: Why this verdict is ``UNKNOWN`` — ``None`` on every judged severity, and
    #: on reports that predate the field. Read it through
    #: :func:`unjudged_cause`, never directly: the reader has to cope with
    #: reports written without it.
    unjudged: Unjudged | None = None
    #: The release whose confirmed change this series' baseline is re-anchoring
    #: onto, or ``None`` when the baseline is settled.
    #:
    #: After a confirmed change the engine re-seats the baseline on the new
    #: level, and for the ~week that takes the series is judged against a
    #: provisional baseline. Such a night reads ``OK`` — it has not moved again —
    #: which is not the same as "did not move". Only the ``reason`` text carried
    #: that difference before, so consumers reading fields saw a settled series;
    #: :func:`k4bench.blame.evidence.disqualified_as_control` needs it to decide
    #: which configurations are offered to the ranker as controls.
    #:
    #: ``None`` on reports written before this field existed.
    reanchor_run_date: str | None = None
    #: The change behind :attr:`reanchor_run_date` — how far the series moved
    #: and the window it entered in — or ``None`` when the baseline is settled,
    #: is re-anchoring after a change of machine, or the report predates the
    #: field. A reader asking what happened in that window needs it: tonight's
    #: own percentage is measured against the new level and is close to zero.
    accepted_step: AcceptedStep | None = None
    #: The platform the window's base run (``last_accepted_run_id``) and onset
    #: run (``onset_run_id``) were measured on, when that is not this verdict's
    #: own platform — a series continuing a replaced platform's history (see
    #: :mod:`k4bench.regression.lineage`) can open a window on the old platform.
    #: Provenance for that end lives under the old platform. ``None`` means the
    #: verdict's own platform, and on every report written before these existed.
    last_accepted_platform: str | None = None
    onset_platform: str | None = None
    #: The detector config each window end was measured on, when that is not
    #: this verdict's own — a series continuing a replaced geometry version's
    #: history (see :mod:`k4bench.regression.lineage`). A window whose ends
    #: differ here spans the version switch: the geometry changed across it, so
    #: no upstream change is needed to explain the step. ``None`` means the
    #: verdict's own detector, and on every report written before these existed.
    last_accepted_detector: str | None = None
    onset_detector: str | None = None

    @property
    def base_platform(self) -> str:
        """The platform the window's base run was measured on."""
        return self.last_accepted_platform or self.platform

    @property
    def onset_run_platform(self) -> str:
        """The platform the window's onset run was measured on."""
        return self.onset_platform or self.platform

    @property
    def base_detector(self) -> str:
        """The detector config the window's base run was measured on."""
        return self.last_accepted_detector or self.detector

    @property
    def onset_run_detector(self) -> str:
        """The detector config the window's onset run was measured on."""
        return self.onset_detector or self.detector

    @property
    def spans_detector_switch(self) -> bool:
        """Whether the window's two ends were measured on different detector
        configs — a geometry version bump inside the window."""
        return self.base_detector != self.onset_run_detector

    @property
    def flagged(self) -> bool:
        """True for anything worth a row in the report (not OK/UNKNOWN)."""
        return self.severity in (Severity.WATCH, Severity.CONFIRMED, Severity.FAILURE)

    @property
    def is_reconfirmed(self) -> bool:
        """True when a *later* nightly measurement of the **same** Key4hep
        release re-confirms a change already confirmed for that release.

        The engine resets its confirmation state at a release boundary, so a
        ``first_confirmed_run_id`` that both exists and differs from this
        night's ``run_id`` can only mean the same release was measured again —
        never a different release still tripping the old baseline. A legacy
        verdict with no ``first_confirmed_run_id`` is therefore *not*
        reconfirmed (it is treated as New)."""
        return (
            self.severity is Severity.CONFIRMED
            and bool(self.first_confirmed_run_id)
            and self.first_confirmed_run_id != self.run_id
        )

    @property
    def is_new_confirmation(self) -> bool:
        """True for the first confirmation of a change for the release currently
        being measured — a confirmed verdict that is not a same-release
        reconfirmation (see :attr:`is_reconfirmed`)."""
        return self.severity is Severity.CONFIRMED and not self.is_reconfirmed


def unjudged_cause(verdict: MetricVerdict) -> Unjudged | None:
    """Why *verdict* is ``UNKNOWN``, or ``None`` if judged or unplaceable.

    Reports can predate the machine-readable field, so a stored cause is
    preferred and the reason text is read only when there is none. An
    unplaceable ``UNKNOWN`` is reported as plainly not judged rather than
    guessed at.
    """
    if verdict.severity is not Severity.UNKNOWN:
        return None
    if verdict.unjudged is not None:
        return verdict.unjudged
    reason = verdict.reason or ""
    if reason == UNRELIABLE_HOST_REASON:
        return Unjudged.UNRELIABLE_HOST
    if reason == REPORTED_ONLY_REASON:
        return Unjudged.REPORTED_ONLY
    if _INSUFFICIENT_HISTORY_FRAGMENT in reason:
        return Unjudged.INSUFFICIENT_HISTORY
    return None


@dataclass
class RunGroupReport:
    """All verdicts for one ``(detector, platform, sample)`` triple for the night.

    ``job_failures`` carries hard, group-level problems that have no metric
    series to attach to (e.g. no run uploaded for tonight at all, a config
    that produced no results, or runs the report could not read). ``notes``
    carries non-alertable context (e.g. tonight's run failed the reliability
    check, so metrics were not judged).
    ``reliable`` is tonight's host-reliability tri-state (the same per-run
    verdict as :func:`k4bench.results.reliability_evidence.run_reliability_map`;
    ``None`` = no evidence), persisted so report consumers — e.g. the
    dashboard's Overview tab — can apply the standard unreliable-run filter
    without re-downloading run data. ``github_run_url`` is tonight's
    benchmarking job's own CI run (from ``run_info.json``), distinct from
    whatever CI run generated the report itself.
    """

    detector: str
    platform: str
    sample: str
    k4h_release: str
    run_date: str
    run_id: str
    verdicts: list[MetricVerdict] = field(default_factory=list)
    job_failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    reliable: bool | None = None
    github_run_url: str | None = None
    #: The compact geometry file this group's runs loaded, relative to the k4geo
    #: checkout (``FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml``).
    #: Carried so attribution can state which candidate pull requests touch the
    #: geometry this run actually reads rather than inferring it from path names.
    #: Empty for every run benchmarked before it was recorded, which means
    #: *unknown* — never "this run loads no geometry".
    geometry_path: str = ""
    #: The CI runs of the other runs filed under tonight's date: older releases
    #: benchmarked that night (a pinned dispatch, an old nightly re-run), which
    #: enter the history of their own release and are never tonight's run.
    #: Written to ``report.json`` only when there are any.
    history_run_urls: tuple[str, ...] = ()

    def _select(self, severity: Severity) -> list[MetricVerdict]:
        return [v for v in self.verdicts if v.severity is severity]

    @property
    def regressions(self) -> list[MetricVerdict]:
        """Confirmed regressions — a "regression" here means any confirmed
        step beyond the baseline, either direction; nothing is judged good or
        bad, only that it moved beyond the baseline twice in a row."""
        return self._select(Severity.CONFIRMED)

    @property
    def new_regressions(self) -> list[MetricVerdict]:
        """Confirmed regressions first confirmed for the release being measured
        (see :attr:`MetricVerdict.is_new_confirmation`)."""
        return [v for v in self.verdicts if v.is_new_confirmation]

    @property
    def reconfirmed_regressions(self) -> list[MetricVerdict]:
        """Confirmed regressions that are a later measurement of the *same*
        release re-confirming an earlier confirmation (see
        :attr:`MetricVerdict.is_reconfirmed`)."""
        return [v for v in self.verdicts if v.is_reconfirmed]

    @property
    def watches(self) -> list[MetricVerdict]:
        return self._select(Severity.WATCH)

    @property
    def failures(self) -> list[MetricVerdict]:
        """Canonical config failures, one status verdict per failed config.

        A failed config may also carry metric-shaped FAILURE rows so trend
        views can show its recorded values with their healthy-only baseline.
        When the canonical ``returncode`` row exists, those display rows must
        not multiply failure counts or email entries.
        """
        failed = self._select(Severity.FAILURE)
        status = [v for v in failed if v.metric == "returncode"]
        return status or failed

    @property
    def failed_labels(self) -> set[str]:
        """The configurations that failed: every label with a hard-failure verdict."""
        return {v.label for v in self._select(Severity.FAILURE)}

    @property
    def state(self) -> Severity:
        """The group's worst state: a failure, else a confirmed regression, else
        a watch, else ``OK`` when anything was judged and ``UNKNOWN`` when
        nothing was."""
        if self.job_failures:
            return Severity.FAILURE
        present = {v.severity for v in self.verdicts}
        return next(
            (s for s in (Severity.FAILURE, Severity.CONFIRMED, Severity.WATCH, Severity.OK)
             if s in present),
            Severity.UNKNOWN,
        )

    @property
    def missing_run(self) -> bool:
        """Whether this group stands in for a run that never arrived.

        The report keeps such a triple at its *last* run date, stripped of
        verdicts and carrying only the missing-run failure (see
        ``k4bench.regression.report_builder._finalize_report``). A consumer has
        to tell it apart from a group that is merely dated earlier because its
        job started before midnight — that one really ran for this report and
        keeps everything. The dates alone cannot: both are older than the
        report night.
        """
        return any(f.startswith(MISSING_RUN_FAILURE) for f in self.job_failures)

    @property
    def unread(self) -> bool:
        """Whether this group stands in for a triple the report could not read.

        Such a group holds no run: no release, no verdict, no reliability, only
        the failure saying why (``UNREAD_FAILURE``), dated on the report night it
        was not judged for (see
        ``k4bench.regression.report_builder._finalize_report``). Like a
        :attr:`missing_run` placeholder it describes no measurement, which is
        what a consumer counting runs has to know; unlike one, it says nothing
        about whether the triple ran.
        """
        return any(f.startswith(UNREAD_FAILURE) for f in self.job_failures)


@dataclass
class NightlyReport:
    """One night's verdicts across every run group of one suite's run tree."""

    generated_at: str
    groups: list[RunGroupReport] = field(default_factory=list)
    #: The night this report covers when that is *not* the newest run it holds
    #: — a night whose benchmarking uploaded nothing at all, reported as one
    #: missing run per triple. Empty on every report whose night is its own
    #: newest run, which is every healthy night.
    night: str = ""
    #: The suite whose runs were judged (:data:`k4bench.layout.SUITES`). Every
    #: report written before suites existed judged the sim suite's.
    suite: str = SIM

    @property
    def regressions(self) -> list[MetricVerdict]:
        """Confirmed regressions across all groups, either direction."""
        return [v for g in self.groups for v in g.regressions]

    @property
    def new_regressions(self) -> list[MetricVerdict]:
        """New confirmations across all groups (first confirmation for the
        release being measured)."""
        return [v for g in self.groups for v in g.new_regressions]

    @property
    def reconfirmed_regressions(self) -> list[MetricVerdict]:
        """Same-release reconfirmations across all groups."""
        return [v for g in self.groups for v in g.reconfirmed_regressions]

    @property
    def watches(self) -> list[MetricVerdict]:
        return [v for g in self.groups for v in g.watches]

    @property
    def failures(self) -> list[MetricVerdict]:
        """Per-config hard failures across all groups."""
        return [v for g in self.groups for v in g.failures]

    @property
    def job_failures(self) -> list[tuple[RunGroupReport, str]]:
        """Group-level hard failures (e.g. missing run), with their group."""
        return [(g, msg) for g in self.groups for msg in g.job_failures]

    @property
    def has_alertable(self) -> bool:
        """True when the night warrants an alert email: any confirmed
        regression or any hard failure. WATCHes never alert."""
        return bool(self.regressions or self.failures or self.job_failures)

    @property
    def report_night(self) -> str:
        """The nightly date this report covers.

        The newest run across the groups, except on a night that produced no
        run of its own: ``night`` then names the night and every group is a
        missing run (see
        ``k4bench.regression.report_builder._finalize_report``).
        """
        return self.night or max((g.run_date for g in self.groups), default="")

    def by_detector(self) -> dict[str, list[RunGroupReport]]:
        """Group the run groups by detector (a detector can have several
        ``(platform, sample)`` groups), preserving insertion order."""
        out: dict[str, list[RunGroupReport]] = {}
        for g in self.groups:
            out.setdefault(g.detector, []).append(g)
        return out
