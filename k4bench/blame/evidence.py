"""The evidence about a regression that is not a diff.

Both blame passes answer a causal question, and a diff on its own cannot answer
one. A change of +21% is only *evidence of a change* if the series it came out
of does not move 21% by itself; a pull request only *reaches* a regression if
the configurations that avoided the regression are ones its diff cannot reach;
and a step that lands exactly where the benchmark host changed, or across a
release boundary where no tracked package moved at all, has an explanation that
no pull request competes with.

This module owns those three kinds of evidence as data:

* :class:`MetricHistory` — the metric's own recent releases, with what the
  engine made of each, which machine produced it, and how much of the software
  stack moved entering it.
* :class:`ScopeOutcome` — the benchmark configurations that measured the same
  window and did *not* confirm a step: the negative evidence that bounds a
  cause's reach.
* the derived readings over both, so that "the step persisted", "this series
  trips every other release" and "the host changed here" are computed once,
  identically, for whichever pass is asking.

Nothing here renders anything (that is :mod:`k4bench.blame.prompt`) and nothing
here talks to a model. What it does own is the *meaning* of the evidence, so
that the per-configuration ranker and the cross-configuration reviewer cannot
quietly come to different readings of the same night.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

from k4bench.provenance.diff import CHANGED, diff_stacks
from k4bench.provenance.stack import StackSnapshot

from k4bench.regression.models import (
    HostFact,
    HostLevel,
    MetricVerdict,
    NightlyReport,
    ReleasePoint,
    Severity,
    Unjudged,
    looks_like_container_id,
    unjudged_cause,
)


@dataclass(frozen=True, order=True)
class ExternalChange:
    """A measured environment change, never a pull-request candidate."""

    scope: str
    name: str
    before: str
    after: str
    kind: str


def external_changes(
    base: StackSnapshot | None, head: StackSnapshot | None, *, scope: str,
) -> tuple[ExternalChange, ...]:
    """Known version changes of loaded pins, configured Geant4 data and OS.

    A package observed on only one side supplies no evidence of its previous
    version. Missing instrumentation never means that nothing was loaded.
    """
    if base is None or head is None:
        return ()
    return tuple(sorted(
        ExternalChange(scope, c.name, c.base_value or "—", c.head_value or "—", c.kind)
        for c in diff_stacks(base, head)
        if c.kind != "head" and (c.status == CHANGED or c.kind == "dataset") and c.loaded is True
    ))


# ── The metric's own history ──────────────────────────────────────────────────

#: How far a release's level may sit from the onset level and still count as
#: "the step is still there", as a fraction of the step itself. Half the step is
#: deliberately generous: the question this answers is whether the new level
#: *held*, not whether it held to a percent, and a release drifting a third of
#: the way back is still much closer to the step than to the baseline.
_PERSISTENCE_TOLERANCE = 0.5


def _legacy_container_cores(hosts: tuple[HostFact, ...]) -> int | None:
    """The shared known core count when *hosts* look like rotating legacy
    container identities, else ``None``.

    A hexadecimal hostname is valid and is therefore preserved everywhere.
    Only a whole release whose names all have the legacy container-id shape and
    whose host facts agree on a concrete core count supplies enough context to
    suppress a spurious host-change claim.
    """
    if not hosts or any(not looks_like_container_id(host.name) for host in hosts):
        return None
    cores = {host.cpu_cores for host in hosts}
    if len(cores) != 1 or None in cores:
        return None
    return next(iter(cores))


@dataclass(frozen=True)
class HostReading:
    """What the machines that measured the onset release say about the step.

    ``kind`` is one of:

    * ``"reproduced"`` — a machine that measured both the release before the
      onset and the onset release moved with the step, and no machine at the
      onset stayed at the old level. Switching machines does not explain it.
    * ``"confined"`` — a machine that measured both releases stayed at the old
      level, and the new level came only from machines new to the series here.
      A machine effect is a live explanation.
    * ``"mixed"`` — the onset release has machines at both levels and neither
      case above applies. Identical software gave both levels, so the machines
      settle nothing.

    ``moved`` and ``stayed`` are the machines that measured both releases and
    moved with the step or stayed at the old level; ``at_new`` and ``at_old``
    are the onset release's machines at each level. All four keep the onset
    release's order.

    ``before`` and ``onset`` are every machine's own level in the release before
    the onset and in the onset release, and ``old_level`` the baseline each was
    placed against: the measurements the reading was made from.
    """

    kind: str  # "reproduced" | "confined" | "mixed"
    moved: tuple[HostFact, ...] = ()
    stayed: tuple[HostFact, ...] = ()
    at_new: tuple[HostFact, ...] = ()
    at_old: tuple[HostFact, ...] = ()
    before: tuple[HostLevel, ...] = ()
    onset: tuple[HostLevel, ...] = ()
    old_level: float | None = None


@dataclass(frozen=True)
class HistoryPoint:
    """One release of a metric's history, as the prompts meet it.

    A flattening of :class:`~k4bench.regression.models.ReleasePoint` — enums as
    plain words, plus the one fact the report cannot know — in the same spirit as
    :class:`~k4bench.blame.attribute.RegressionFact` flattening a verdict: the
    blame side reads this evidence, it does not re-judge it.

    ``packages_changed`` counts the tracked packages that moved *entering* this
    release, and is ``None`` when that boundary's provenance could not be read.
    The distinction is the whole point of the field: ``0`` says the software was
    identical and the measurement still moved — the strongest evidence a step is
    noise that this suite can produce — while ``None`` says nobody looked, which
    is no evidence at all. Collapsing them would turn an unread boundary into a
    proof of innocence.
    """

    release: str
    value: float | None
    n_runs: int = 0
    n_judged: int = 0
    severity: str = Severity.UNKNOWN.value
    direction: str = "NONE"
    hosts: tuple[HostFact, ...] = ()
    packages_changed: int | None = None
    #: The replaced build platform that measured this release, when it is not
    #: the series' own (see :attr:`~k4bench.regression.models.ReleasePoint.platform`).
    platform: str | None = None
    #: Each machine's own level for this release (see
    #: :attr:`~k4bench.regression.models.ReleasePoint.host_levels`); empty on
    #: reports written before it was recorded.
    host_levels: tuple[HostLevel, ...] = ()
    #: The replaced detector config that measured this release, when it is not
    #: the series' own (see :attr:`~k4bench.regression.models.ReleasePoint.detector`).
    detector: str | None = None

    @property
    def flagged(self) -> bool:
        """Whether the engine flagged this release (watched or confirmed)."""
        return self.severity in (Severity.WATCH.value, Severity.CONFIRMED.value)

    @property
    def judged(self) -> bool:
        """Whether any night of this release was actually assessed. A release
        that was only recorded — an unreliable host, a series still warming up —
        carries a level but no verdict, and must not be read as a flat one."""
        return self.n_judged > 0


@dataclass(frozen=True)
class MetricHistory:
    """A confirmed metric's recent releases, and the window inside them.

    The tail is oldest-first and ends at the release the verdict was issued for,
    so ``onset_release`` is normally *inside* it with a release or two after —
    which is what makes the two decisive questions answerable: was this series
    quiet before the step (or does it do this regularly), and did the new level
    hold afterwards (or did it fall straight back).

    ``baseline_median``/``baseline_mad`` are the engine's own baseline for this
    verdict — the scaled MAD, so :attr:`noise_band` is directly comparable to the
    step. They come from the verdict rather than being recomputed here: a second
    opinion on the baseline would be a second detector, and this module is not
    one.
    """

    points: tuple[HistoryPoint, ...] = ()
    baseline_median: float | None = None
    baseline_mad: float | None = None
    base_release: str | None = None
    onset_release: str = ""

    @property
    def noise_band(self) -> float | None:
        """The baseline's scaled MAD as a fraction of its median — "this series
        normally sits within ±X%".

        The number that decides whether a step is remarkable: +2% against a
        ±0.1% band and +2% against a ±3% band are the same percentage and
        opposite evidence. ``None`` when there is no baseline to divide by, or
        when the baseline is exactly zero.
        """
        if not self.baseline_median or self.baseline_mad is None:
            return None
        if not math.isfinite(self.baseline_median) or not math.isfinite(self.baseline_mad):
            return None
        return abs(self.baseline_mad / self.baseline_median)

    def pct_of_baseline(self, value: float | None) -> float | None:
        """*value* as a fractional change against the baseline median."""
        if value is None or not self.baseline_median:
            return None
        if not math.isfinite(value) or not math.isfinite(self.baseline_median):
            return None
        return (value - self.baseline_median) / self.baseline_median

    @property
    def before_window(self) -> tuple[HistoryPoint, ...]:
        """The releases at or before the window's older end — the series as it
        was before this step. The end itself is the newest release whose value
        ruled the step out, which is one within normal variation or one that
        moved the opposite way. Empty when the window is open-ended, since then
        nothing here is known to predate the change."""
        if not self.base_release:
            return ()
        if (base := self.base_index) is not None:
            return self.points[:base + 1]
        onset = self.onset_index
        return tuple(
            p for p in self.points[:onset] if p.release <= self.base_release
        )

    @property
    def after_onset(self) -> tuple[HistoryPoint, ...]:
        """The releases measured *after* the step appeared — the persistence
        evidence, and the only part of the tail that can distinguish a change
        that landed from a night that misbehaved."""
        if not self.onset_release:
            return ()
        return tuple(p for p in self.points if p.release > self.onset_release)

    @property
    def measured_after_onset(self) -> bool:
        """Whether any release after the onset was judged with a level — what
        separates "too fresh to say" from a persistence that could not be read
        for another reason."""
        return any(p.judged and p.value is not None for p in self.after_onset)

    @property
    def onset_index(self) -> int | None:
        """The position of the onset in :attr:`points`. The last match: a
        release a replaced detector config also measured is two points, and the
        onset is the successor's."""
        return next(
            (i for i in reversed(range(len(self.points)))
             if self.points[i].release == self.onset_release),
            None,
        )

    @property
    def base_index(self) -> int | None:
        """The position of the window base in :attr:`points`: the last point of
        ``base_release`` before the onset. A detector switch within one release
        is two points of that release, the replaced config's first — the base —
        and the successor's last, the onset."""
        if not self.base_release:
            return None
        onset = self.onset_index
        end = len(self.points) if onset is None else onset
        return next(
            (i for i in reversed(range(end))
             if self.points[i].release == self.base_release),
            None,
        )

    @property
    def onset_point(self) -> HistoryPoint | None:
        onset = self.onset_index
        return None if onset is None else self.points[onset]

    @property
    def prior_flags(self) -> int:
        """How many releases before this window the engine already flagged.

        A series that has tripped three times in the last two months is telling
        you about itself, not about the pull requests in this one window."""
        return sum(1 for p in self.before_window if p.flagged)

    @property
    def _quiet_boundaries(self) -> list[tuple[HistoryPoint, HistoryPoint]]:
        """Adjacent ``(earlier, later)`` pairs whose boundary is known to have
        moved no tracked package, and whose ends were both judged.

        **Adjacent** is the whole point. A release nobody could judge is a break
        in the evidence, not a gap to reach across: pairing the release before it
        with the release after would attribute a two-boundary move to the single
        boundary the later release happens to record, and could call it "with no
        stack change" while packages moved in between. Both ends must also be
        judged, since an unread level is not a measurement of anything."""
        pairs = []
        for earlier, later in zip(self.points, self.points[1:]):
            if (
                later.packages_changed == 0
                # A boundary where the build platform or the geometry changed
                # is not identical software, whatever the package list says.
                and earlier.platform == later.platform
                and earlier.detector == later.detector
                and earlier.judged and later.judged
                and earlier.value is not None and later.value is not None
            ):
                pairs.append((earlier, later))
        return pairs

    @property
    def quiet_boundaries(self) -> int:
        """How many release boundaries in the tail moved **no tracked package**
        with the metric measured on both sides.

        The count behind :attr:`quiet_boundary_move`: it says how much evidence
        that number rests on, which is the difference between one lucky quiet
        night and a series demonstrably wobbling under identical software."""
        return len(self._quiet_boundaries)

    @property
    def quiet_boundary_move(self) -> float | None:
        """The largest move this metric made across a release boundary where
        **no tracked package changed**, as a fraction of the baseline.

        The most useful number this module produces, because it is not a
        statistical model of the noise — it is the noise, measured on this
        series, by this suite: identical software on both sides, so whatever the
        metric did there it did on its own. A step of the same size as this
        number is not evidence of anything. ``None`` when the tail holds no such
        boundary, which is the ordinary case and must not be read as a quiet one.
        """
        if not self.baseline_median:
            return None
        moves = [
            abs(later.value - earlier.value) / abs(self.baseline_median)
            for earlier, later in self._quiet_boundaries
        ]
        return max(moves) if moves else None

    @property
    def persistence(self) -> str:
        """What the releases after onset did with the new level.

        ``"persisted"`` — they stayed at it; ``"moved_further"`` — most are at
        least half the step from the baseline in its direction, but not near the
        onset's level, so some went well beyond it and the step can be a smaller
        part of a later change or of noise; ``"returned"`` — they came back to
        the baseline or went past it, which is what a fluke looks like once the noise passes;
        ``"unknown"`` — the step is too fresh to say, the ordinary case on the
        night a regression is first confirmed, and never to be read as any of
        the others.
        """
        onset = self.onset_point
        after = [p for p in self.after_onset if p.judged and p.value is not None]
        if onset is None or onset.value is None or not after:
            return "unknown"
        if self.baseline_median is None:
            return "unknown"
        step = onset.value - self.baseline_median
        if step == 0 or not math.isfinite(step):
            return "unknown"
        # Each release's departure from the baseline, in units of the step.
        departures = [(p.value - self.baseline_median) / step for p in after]
        if 2 * sum(abs(d - 1) <= _PERSISTENCE_TOLERANCE for d in departures) >= len(after):
            return "persisted"
        if 2 * sum(d >= 1 - _PERSISTENCE_TOLERANCE for d in departures) >= len(after):
            return "moved_further"
        return "returned"

    @property
    def _onset_and_previous(self) -> tuple[HistoryPoint, HistoryPoint] | None:
        """The onset release and the release immediately before it in the tail,
        or ``None`` when the onset is not in the tail or opens it."""
        onset = self.onset_point
        if onset is None:
            return None
        at = self.points.index(onset)
        if at == 0:
            return None
        return onset, self.points[at - 1]

    @property
    def _machine_step(self) -> float | None:
        """The step as the onset release's machines measured it, signed, or
        ``None`` when it has no direction or no size.

        Its direction is the one the engine flagged at the onset release, else
        the sign of that release's departure from the baseline. Its size is the
        largest departure any onset machine measured in that direction — the new
        level as one machine actually measured it — and never less than the
        release's own departure.

        Not the release's level alone: that is the median of every night of the
        release, so when machines disagree it sits between them, and when the
        machine that carries the new level ran only a minority of the nights it
        sits at the old level, leaving a step of no size to place anything
        against."""
        onset = self.onset_point
        if onset is None or onset.value is None or self.baseline_median is None:
            return None
        release_step = onset.value - self.baseline_median
        if not math.isfinite(release_step):
            return None
        sign = {"UP": 1.0, "DOWN": -1.0}.get(onset.direction)
        if sign is None:
            if release_step == 0:
                return None
            sign = math.copysign(1.0, release_step)
        size = max(
            [release_step * sign] + [
                (level.value - self.baseline_median) * sign
                for level in onset.host_levels if math.isfinite(level.value)
            ]
        )
        return sign * size if size > 0 else None

    def _level_side(self, value: float) -> str | None:
        """``"old"`` when *value* lies within half the step of the baseline,
        ``"new"`` when it departed from the baseline by more than that in the
        step's direction, else ``None``.

        A machine is placed by its own departure from the old level, never by
        its distance to the onset release's level, and against the step its
        machines measured (:attr:`_machine_step`).

        The two bands meet at half the step, so a value exactly there belongs
        to neither and no value can belong to both. A value that departed the
        other way belongs to neither as well: it is at neither level."""
        step = self._machine_step
        if step is None or not math.isfinite(value):
            return None
        tolerance = abs(step) * _PERSISTENCE_TOLERANCE
        departure = value - self.baseline_median
        if abs(departure) < tolerance:
            return "old"
        if departure * step > 0 and abs(departure) > tolerance:
            return "new"
        return None

    @property
    def host_change_at_onset(self) -> tuple[HostFact, HostFact] | None:
        """``(before, at onset)`` when the benchmark moved to a different
        machine exactly at the onset release, else ``None``.

        Only an exact coincidence is reported, and only against the release
        **immediately** before the onset. A host that changed three releases
        earlier is not an explanation for a step that appeared now, and offering
        it as one would hand the model a second story to prefer over the diff
        whenever the fleet was ever touched. If that immediately preceding
        release recorded no host, nothing is claimed: "we do not know what ran
        the release before" is not evidence that the machine changed, and the
        model would read it as exactly that.

        The two releases' machines must be **disjoint**. A machine that measured
        both releases carries the software change and the machine change apart
        from each other, so an onset measured on the old machine and a new one
        is not a change of machine; what those machines measured is
        :attr:`host_reading`'s question.
        """
        pair = self._onset_and_previous
        if pair is None:
            return None
        onset, previous = pair
        if not onset.hosts or not previous.hosts:
            return None
        if set(previous.hosts) & set(onset.hosts):
            return None
        # Old containerised runs recorded a new container id as the hostname on
        # every night. Two adjacent groups of such ids with the same known core
        # count are evidence of one unchanged machine, not a host swap. Keeping
        # the names until this comparison avoids erasing a legitimate bare-hex
        # hostname merely because it has the same shape.
        previous_container_cores = _legacy_container_cores(previous.hosts)
        onset_container_cores = _legacy_container_cores(onset.hosts)
        if (
            previous_container_cores is not None
            and previous_container_cores == onset_container_cores
        ):
            return None
        return previous.hosts[0], onset.hosts[0]

    @property
    def host_reading(self) -> HostReading | None:
        """What each machine's own level says about the step, or ``None``.

        Read from the per-machine levels of the onset release and the release
        immediately before it. Every machine is placed at the new level, the old
        level or neither by its own departure from the baseline
        (:meth:`_level_side`); a machine at neither, or a release without
        per-machine levels, leaves the reading ``None`` rather than a guess —
        this evidence is allowed to say it does not know.

        Both releases must have been judged. A release nobody could judge still
        records per-machine levels, but the engine refused to read them, and an
        unread level is not a measurement to compare against. Every machine must
        also carry a name: two unnamed machines compare equal without being
        known to be one machine, so they cannot testify that a machine measured
        both sides.

        Every machine at the onset counts, not only those that measured both
        releases: a newly added machine still at the old level on identical
        software is already evidence against "the step reproduced".
        """
        pair = self._onset_and_previous
        if pair is None:
            return None
        onset, previous = pair
        if not (onset.judged and previous.judged):
            return None
        if not onset.host_levels or not previous.host_levels:
            return None
        if any(
            not level.host.name for level in (*onset.host_levels, *previous.host_levels)
        ):
            return None
        now = {level.host: self._level_side(level.value) for level in onset.host_levels}
        before = {
            level.host: self._level_side(level.value) for level in previous.host_levels
        }
        if None in now.values() or None in before.values():
            return None
        common = [host for host in now if host in before]
        moved = tuple(h for h in common if before[h] == "old" and now[h] == "new")
        stayed = tuple(h for h in common if before[h] == "old" and now[h] == "old")
        at_new = tuple(h for h in now if now[h] == "new")
        at_old = tuple(h for h in now if now[h] == "old")
        if moved and not at_old:
            kind = "reproduced"
        elif stayed and at_new and not set(at_new) & set(common):
            kind = "confined"
        elif at_new and at_old:
            kind = "mixed"
        else:
            return None
        return HostReading(
            kind=kind, moved=moved, stayed=stayed, at_new=at_new, at_old=at_old,
            before=previous.host_levels, onset=onset.host_levels,
            old_level=self.baseline_median,
        )

    @property
    def host_spread(self) -> tuple[float, int] | None:
        """``(largest spread, releases)``: how far apart this series' machines
        measured it on identical software, as a fraction of the baseline, and
        how many releases that rests on — or ``None`` when no judged release in
        the tail was measured on two or more named machines.

        Machines benchmarking one release ran the same software, so what they
        disagree by is what switching machines alone does to this metric: the
        measured answer to "could the host explain this step", per series,
        where a fleet-wide rule would be right for one metric and wrong for
        another."""
        if not self.baseline_median:
            return None
        spreads = []
        for point in self.points:
            levels = [
                level.value for level in point.host_levels
                if level.host.name and math.isfinite(level.value)
            ]
            if not point.judged or len(levels) < 2:
                continue
            spreads.append((max(levels) - min(levels)) / abs(self.baseline_median))
        if not spreads:
            return None
        return max(spreads), len(spreads)

    @property
    def new_host_seen_at_old_level(self) -> tuple[HostFact, str] | None:
        """``(machine, release)`` when the host change at onset
        (:attr:`host_change_at_onset`) has counter-evidence in the tail: a
        machine that measured the new level at onset had already measured this
        series at the old level, in *release* — the newest such sighting.

        Only judged releases and named machines count, for the reasons
        :attr:`host_reading` gives.

        ``None`` when there is no host change to answer, or no such sighting."""
        if self.host_change_at_onset is None:
            return None
        onset, _ = self._onset_and_previous
        if not onset.judged:
            return None
        at_new = [
            level.host for level in onset.host_levels
            if level.host.name and self._level_side(level.value) == "new"
        ]
        for point in reversed(self.points[: self.points.index(onset)]):
            if not point.judged:
                continue
            for level in point.host_levels:
                if level.host in at_new and self._level_side(level.value) == "old":
                    return level.host, point.release
        return None


def history_from_verdict(
    verdict: MetricVerdict,
    *,
    packages_changed: dict[str, int | None] | None = None,
) -> MetricHistory | None:
    """The blame-side view of *verdict*'s history, or ``None`` when it carries
    none.

    *packages_changed* maps a release to the number of tracked packages that
    moved entering it; a release missing from it keeps ``None`` — unread, not
    unchanged. Reports written before the history field existed simply produce
    ``None`` here, and every caller already renders a regression without one.
    """
    if not verdict.history:
        return None
    changed = packages_changed or {}
    return MetricHistory(
        points=tuple(
            _point(p, changed.get(p.run_date)) for p in verdict.history
        ),
        baseline_median=verdict.baseline_median,
        baseline_mad=verdict.baseline_mad,
        base_release=verdict.last_accepted_run_date,
        onset_release=verdict.onset_run_date or "",
    )


def _point(point: ReleasePoint, packages_changed: int | None) -> HistoryPoint:
    return HistoryPoint(
        release=point.run_date,
        value=point.value,
        n_runs=point.n_runs,
        n_judged=point.n_judged,
        severity=point.severity.value,
        direction=point.direction.value,
        hosts=point.hosts,
        packages_changed=packages_changed,
        platform=point.platform,
        host_levels=point.host_levels,
        detector=point.detector,
    )


# ── What else measured the same window ────────────────────────────────────────

#: Metric names listed for a configuration that moved without confirming. A
#: handful names the pattern; the rest would only pad the prompt.
MAX_WATCHED_METRICS = 6


@dataclass(frozen=True)
class ScopeOutcome:
    """A benchmark configuration that measured the same window and did **not**
    confirm a step.

    The negative evidence, and the reason both passes want it. Identity runs
    down to ``label`` — the benchmark configuration — not just the run group,
    because the sharpest control this suite produces is *within* a group:
    ``baseline`` stepping while ``no_HCAL`` stayed flat, same detector,
    same sample, same platform, same night, places the cost inside the HCAL.
    Stopping at the group would delete exactly that comparison, since the group
    also holds the regression it is the control for.

    ``status`` is ``"watch"`` when the configuration has movement that has not
    confirmed and ``"clean"`` when nothing it measured was flagged — a
    distinction worth keeping, because "IDEA moved but did not confirm" and
    "IDEA did not move" point at different mechanisms. A configuration that did
    not run, failed, ran unreliably, stepped in this very window, or has not
    settled since a step of its own is *not* represented here at all: absence
    of evidence must never be rendered as evidence of absence.

    ``unjudged`` counts the metrics this configuration recorded but could not
    judge. Reported-only metrics are excluded because they duplicate another
    measurement and are never intended to be judged. The remaining metrics are
    not flat; they are unread, so the prompt states them. A configuration whose
    every metric is unjudged never becomes an outcome at all, and one with
    partial coverage is offered as the partial evidence it is.

    ``max_shift`` is how far this configuration's worst-displaced
    **non-confirming** judged metric sits from its own baseline, signed. A
    confirmed move outside the window does not disqualify the configuration as
    evidence about this window, but its percentage belongs to that other window
    and is deliberately excluded here. ``clean`` means nothing was flagged, and
    the engine only flags a move past
    :data:`~k4bench.regression.engine.EFFECT_FLOOR` (5% for a timing metric), so
    a configuration that moved 4.7% is ``clean`` and not flat. Without the number
    a page of them reads as a suite that held still — worst exactly when
    everything drifts together under the floor, which is when this evidence is
    weighed most. ``None`` when no judged metric has a finite relative shift.
    """

    detector: str
    platform: str
    sample: str
    label: str
    status: str  # "watch" | "clean"
    watched: tuple[str, ...] = ()  # metric names, when status == "watch"
    unjudged: int = 0  # non-duplicate metrics recorded but not judged
    #: Signed ``pct_change`` of the judged metric furthest from its baseline.
    max_shift: float | None = None


def steps_in_window(
    verdict: MetricVerdict, window: tuple[str | None, str],
    *, base_run: str | None = None, onset_run: str | None = None,
) -> bool:
    """Does *verdict* place a confirmed step inside this window?

    Onset, not the whole ``(base, onset)`` pair: the base is *inferred* per
    metric series — the last release that metric was settled on — so the same
    step can be reported against different bases by different metrics, and
    requiring both to match would read a configuration that stepped on exactly
    this release as one that never moved. Anything that stepped strictly inside
    the window is ours too; a step onsetting after it left this window flat and
    is still a control for it. An unplaceable onset counts as inside, because a
    step nobody can date is not evidence of flatness.

    A same-release window is the empty release interval ``(D, D]``, which would
    read the very step that formed it as one that happened elsewhere. There
    *base_run* / *onset_run* decide instead — an onset on that release whose run
    is in ``(base_run, onset_run]``; an onset with no run id cannot be placed
    and counts as inside."""
    if verdict.severity is not Severity.CONFIRMED:
        return False
    base, onset = window
    at = verdict.onset_run_date
    if at is None:
        return True
    if base == onset and base_run is not None and onset_run is not None:
        if at != onset:
            return False
        run = verdict.onset_run_id
        return run is None or base_run < run <= onset_run
    return at <= onset and (base is None or at > base)


def earlier_step(verdict: MetricVerdict) -> MetricVerdict | None:
    """The confirmed step *verdict*'s series is settling after
    (:attr:`~k4bench.regression.models.MetricVerdict.accepted_step`), stated as
    the verdict that confirmed it — or ``None`` when it is settling after none.

    Tonight's verdict compares the series with the level it stepped *to*, so it
    says nothing about the window the step entered in. This one does, and
    :func:`steps_in_window` places it like any other confirmed step."""
    step = verdict.accepted_step
    if step is None:
        return None
    return replace(
        verdict,
        severity=Severity.CONFIRMED, z_score=None, baseline_mad=None,
        reason=f"confirmed on {step.first_confirmed_run_id}",
        reanchor_run_date=None, accepted_step=None,
        history=(), region_deltas=(), event_profile=None, component_deltas=(),
        **{f.name: getattr(step, f.name) for f in fields(step)},
    )


def disqualified_as_control(
    verdict: MetricVerdict, window: tuple[str | None, str],
    *, base_run: str | None = None, onset_run: str | None = None,
) -> bool:
    """True when *verdict* cannot testify that its configuration held still
    across *window*.

    Only ever removes a configuration from the negative evidence, so it can be
    broad where :func:`steps_in_window` — which also picks pull-request comment
    rows — has to be exact.

    Two ways to fail: a confirmed step inside the window, or a baseline still
    re-anchoring after a step of the series' own
    (:attr:`~k4bench.regression.models.MetricVerdict.reanchor_run_date`). The
    second reads ``OK`` because it has not moved *again*, which offered as "did
    not move" argues the step was confined when the evidence says nothing of the
    kind.

    No date check on the re-anchor: a series that stepped last week is not a
    clean control for a window this week either.
    """
    return (
        steps_in_window(verdict, window, base_run=base_run, onset_run=onset_run)
        or verdict.reanchor_run_date is not None
    )


def outcomes_for_window(
    report: NightlyReport,
    *,
    base_release: str | None,
    onset_release: str,
    stacks: set[str],
    regressed_scopes: set[tuple[str, str, str]],
    base_run: str | None = None,
    onset_run: str | None = None,
) -> tuple[ScopeOutcome, ...]:
    """The benchmark configurations that measured this window and did **not**
    confirm.

    "ALLEGRO moved and IDEA did not" is only readable if the *did not* is
    stated, and so is the sharper within-detector version — "baseline moved and
    no_HCAL did not" — which is why a configuration, not a run group, is the
    unit here. Excluding a whole group because one of its configurations
    regressed would delete exactly the control the prompt asks the model to reason
    from: the baseline that stepped and the detector-removal run that did not live
    in the *same* group.

    A configuration counts only when it genuinely produced a clean measurement to
    compare against — it ran one of *stacks* (the releases the regressed rows were
    measured on), its host was judged reliable, its group had no job failure, it
    recorded no metric failure of its own, it neither confirmed a step inside this
    window nor is still settling onto a step of its own
    (:func:`disqualified_as_control`), and at least one of its metrics could
    actually be judged. Everything else is silence from a run that did not
    happen or cannot be read, and silence
    must never be rendered as evidence of absence: ``reliable is None`` means *no
    evidence either way*, so it is treated like an unreliable run rather than like
    a clean one, and an unjudged metric (``UNKNOWN``) is unread rather than flat
    — it never contributes to the clean verdict. Non-duplicate unjudged metrics
    are counted onto the outcome so the prompt can state the coverage gap.

    *regressed_scopes* only orders the result: the like-for-like controls — same
    detector, same sample, same platform as something that did regress — come
    first, because a caller that has to cut the list must keep those.
    *base_run* / *onset_run* name a same-release window's two runs
    (:func:`steps_in_window`).
    """
    window = (base_release, onset_release)
    outcomes: list[ScopeOutcome] = []
    for group in report.groups:
        if group.reliable is not True or group.job_failures:
            continue  # a run that cannot be trusted is not a clean result
        # The comparison that matters is against the *same measurement* the
        # regressed rows came from — the release this night ran, which is
        # generally long past the window's onset (a step that entered on
        # 2026-06-25 is still being re-measured on 2026-06-27). Comparing
        # against the onset release instead would find nothing, since no group
        # in tonight's report measured it. A group that ran a different release
        # than the regressed rows is not a like-for-like control.
        if group.k4h_release not in stacks:
            continue
        by_label: dict[str, list[MetricVerdict]] = {}
        for verdict in group.verdicts:
            by_label.setdefault(verdict.label, []).append(verdict)
        for label, verdicts in by_label.items():
            if any(
                disqualified_as_control(v, window, base_run=base_run, onset_run=onset_run)
                for v in verdicts
            ):
                continue  # stepped in this window, or has not settled since its own step
            if any(v.severity is Severity.FAILURE for v in verdicts):
                continue  # a configuration that partly failed did not run clean
            all_unjudged = sum(
                1 for v in verdicts if v.severity is Severity.UNKNOWN
            )
            if all_unjudged == len(verdicts):
                # Nothing here was judged at all — the configuration ran, but
                # every metric is unread. "No evidence" rendered as "did not
                # move" is the false control this whole function is written to
                # avoid.
                continue
            unjudged = sum(
                1
                for v in verdicts
                if v.severity is Severity.UNKNOWN
                and unjudged_cause(v) is not Unjudged.REPORTED_ONLY
            )
            watched = tuple(sorted(
                {v.metric for v in verdicts if v.severity is Severity.WATCH}
            ))[:MAX_WATCHED_METRICS]
            shifts = [
                v.pct_change for v in verdicts
                if v.severity in (Severity.OK, Severity.WATCH)
                and v.pct_change is not None
                and math.isfinite(v.pct_change)
            ]
            outcomes.append(ScopeOutcome(
                detector=group.detector, platform=group.platform,
                sample=group.sample, label=label,
                status="watch" if watched else "clean", watched=watched,
                unjudged=unjudged,
                max_shift=max(shifts, key=abs) if shifts else None,
            ))
    return tuple(sorted(
        outcomes,
        key=lambda o: (
            (o.detector, o.platform, o.sample) not in regressed_scopes,
            o.detector, o.sample, o.platform, o.label,
        ),
    ))
