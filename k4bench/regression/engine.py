"""Statistical step-change detector for nightly benchmark metrics.

Detection is deliberately conservative — the goal is a report developers trust,
so every gate errs toward *not* flagging:

1. **Baseline**: the trailing :data:`BASELINE_WINDOW_RUNS` *reliable* runs
   strictly before the night under test. Runs failing the conservative host
   reliability check (:mod:`k4bench.results.reliability`) never enter the
   baseline and are never themselves evaluated — contention is not a
   regression. Configs identified as failed are likewise removed by the report
   assembly before a metric series reaches this engine, so their partial
   measurements are gaps rather than baseline points. Below
   :data:`MIN_BASELINE_RUNS` reliable points the verdict is ``UNKNOWN``, never a
   flag (no evidence ⇒ no verdict).
2. **Robust statistics**: the baseline center/spread are the median and the
   normal-consistent MAD (:data:`MAD_NORMAL_CONSISTENCY` × MAD), not
   mean/stddev, so one contaminated night that slipped past the reliability
   filter cannot distort the threshold.
3. **Robust z-gate**: flag only beyond :data:`Z_THRESHOLD` (the
   Iglewicz–Hoaglin robust-outlier threshold).
4. **Practical-effect floor** (:data:`EFFECT_FLOOR`), ANDed with the z-gate: a
   metric that is normally rock-steady has a tiny MAD, so the z-gate alone
   would trip on practically irrelevant wobbles.
5. **Two-strike confirmation**: the first night crossing both gates is
   ``WATCH``; only when the *next* reliable night repeats it in the same
   direction does it become ``CONFIRMED``. This is the single
   highest-leverage lever against false positives (the pattern used by
   Chromium's and Firefox's perf-CI bots) — more effective than tightening
   the z-gate, which just trades false positives for missed regressions.
   The confirming night may belong to the same Key4hep release as the WATCH
   night (the nightly stack does not publish daily, so consecutive runs
   often re-measure one release): a second run of the same binary tripping
   the same way is independent evidence that rules out a one-night machine
   fluke.
6. **Change-point re-anchoring at release boundaries**: the unit of change
   is the *release*; nights are repeat measurements of it. All nights
   sharing a ``run_date`` (the release date) are judged against one frozen
   baseline snapshot, and a confirmation is sticky for the rest of its
   release — every later night of the release tripping the same way is also
   ``CONFIRMED``, with the same onset window, because the regression is a
   property of the release and every re-measurement of it should say so.
   Sticky, but not unconditional: the confirmed state holds only while the
   *median* of the release's judged nights still clears the gates. One quiet
   night cannot outvote the two that confirmed, but once quiet nights drag
   the release median back inside the band, the confirming nights are best
   explained as noise — the confirmation is revoked, and the baseline is
   never re-anchored onto a fluke level.
   Only when the walk *leaves* a release that confirmed a change is the
   baseline re-anchored on that release's values: the confirmed level
   becomes the new accepted one, so an *expected* regression (say, a
   deliberate physics change) alerts once per release transition instead of
   being re-judged against the pre-change median for weeks. While the new
   segment is short, judging continues against its median with the
   pre-change spread as the noise proxy, so a second change arriving right
   away is still caught. The state is recomputed from the history on every
   walk, so there is no state file to manage.
7. **No good/bad judgment**: a confirmed change is reported as ``UP`` or
   ``DOWN`` — a plain sign, not an evaluation. Faster is not "improved" any
   more than slower is "regressed" in the colloquial sense: either can be a
   deliberate change, an optimization, or a bug, and the report leaves that
   call to a human instead of asserting one.
8. **A change of machine is a change-point**: an optional ``machine`` column
   names the CPU model each night ran on. Timings move with the hardware, so
   the first release measured on a different model is not judged: like a
   release that confirmed a change, it re-anchors the baseline on its own
   values, the previous spread (scaled to the new level) stands in for the
   noise while the new segment is short, and judging resumes with the next
   release. A step in that one release is absorbed into the new level, the
   price of not blaming the software for the hardware. A move is taken to be
   lasting: a series alternating between CPU models would re-anchor at every
   alternation and never be judged, so the runners one benchmark can land on
   must all report the same model. A night naming no model counts as the
   series' current one, and an unreliable night, or one without a value,
   leaves the series where it is.
9. **The event sample is not engine state**: which Monte-Carlo events a run
   simulated — a fresh draw, or a fixed ddsim seed — is recorded on the run
   (and headlined in the report when it changes) but never acts on the walk.
   A history is one continuous series across a seed change: the level it
   lands on is judged against the baseline like any other, and the two-strike
   rule plus the release-median gate decide whether it holds. Nothing is
   left unjudged and no baseline is re-anchored on the changeover, so a
   change arriving in the same window keeps a bounded onset window to
   attribute it with.

A platform or detector config that succeeds another continues its series: the
report assembly puts the predecessor's nights in front of the history this engine
walks (see :mod:`k4bench.regression.lineage`), so a migration or a geometry
version switch is judged like any other step.

Every series reaching this engine is a measurement: what a configuration
recorded, judged against its own history. A night where every configuration of
a run group moved together is reported once per configuration, because that is
what was measured — collapsing the repetition is a rendering concern, not a
judging one.

Known v1 limitations (deliberate):

- Slow drift (a creeping regression too small to trip step detection) is out
  of scope — "Phase 5 (not built)". Gathering a track record on the
  step detector comes first; Mann-Kendall/EWMA can be layered on later.
"""

from __future__ import annotations

import math
from collections import deque
from itertools import groupby

import numpy as np
import pandas as pd

from k4bench.regression.models import (
    AcceptedStep,
    Direction,
    MetricVerdict,
    SeriesId,
    Severity,
    Unjudged,
)

#: Trailing window of reliable runs forming the baseline. Two weeks of
#: nightlies: long enough for a stable median/MAD, short enough that a
#: confirmed step ages into the accepted baseline within ~a week. The window
#: counts *measurements*, not releases — a release benchmarked on several
#: nights occupies several slots, so the window spans fewer distinct
#: releases. That is statistically fine: repeat measurements of accepted
#: software are legitimate baseline samples.
BASELINE_WINDOW_RUNS = 14

#: Minimum reliable baseline points before any verdict is issued. Below this
#: the MAD is too unstable to trust and the verdict stays ``UNKNOWN``.
MIN_BASELINE_RUNS = 7

#: Robust z-score gate. 3.5 is the Iglewicz–Hoaglin recommended threshold for
#: MAD-based outlier detection on modest sample sizes.
Z_THRESHOLD = 3.5

#: Scale factor making the MAD a consistent estimator of the standard
#: deviation under normality (1/Φ⁻¹(3/4)).
MAD_NORMAL_CONSISTENCY = 1.4826

#: Minimum practical effect per metric family, ANDed with the z-gate. Values
#: are fractions of the baseline median. A component's metrics — one part of
#: a job, such as one reco algorithm — get a wider floor: smaller numbers,
#: noisier. Its initialisation wider still: a component's own initialize spread
#: 2–3% night to night on the reco runs of 2026-10-18..24, against 0.3–1.7% for
#: its time per event.
EFFECT_FLOOR: dict[str, float] = {
    "time":           0.05,
    "memory":         0.05,
    "component_time": 0.08,
    "component_init": 0.10,
}

#: Additional *absolute* change floor per family, ANDed with the relative
#: floor. Motivated by the retrospective run over the real EOS history
#: (2026-05-23 → 2026-07-10): sub-detector regions with median times of tens
#: of microseconds routinely wobble ±30–50 % from timer granularity alone,
#: and dominated the false flags. Requiring the *change itself* to exceed
#: 10 ms/event keeps those quiet while still catching a tiny component that
#: genuinely blows up (unlike a gate on the baseline median, which would
#: blind the detector to exactly that case). On the reco runs the same floor
#: leaves about 180 of 850 algorithms judgeable at all; most take under a
#: millisecond per event. A component's initialisation is a one-off cost, so
#: its floor is a second. The time/memory entries are prophylactic no-ops at
#: current scales (run/event times ≫ 10 ms, RSS baselines ≈ 6 GB), guarding
#: hypothetical micro-configs.
ABS_DELTA_FLOOR: dict[str, float] = {
    "component_time": 0.010,   # seconds/event
    "component_init": 1.0,     # seconds
    "time":           0.010,   # seconds
    "memory":         16.0,    # MB
}


#: Trailing reliable measurements the night-to-night noise floor
#: (:func:`night_to_night_spread`) is read from. Unlike the baseline window it is
#: never cleared by a re-anchor. Seven values give six differences, so one step
#: among them cannot move their median.
NOISE_WINDOW_RUNS = MIN_BASELINE_RUNS


def night_to_night_spread(values) -> float:
    """How much *values* move from one measurement to the next, as a standard
    deviation: the scaled median absolute successive difference.

    A single step between two levels is one large difference among small ones,
    so it barely registers here, while a baseline window straddling the step
    would read it as spread. A series that hops between levels every few nights
    has large differences throughout, and this is what stops such a series from
    being judged against the spread of whichever level it last settled on.
    ``0.0`` below three values.
    """
    x = np.asarray(values, dtype=float)
    if len(x) < 3:
        return 0.0
    return _successive_difference_spread(np.diff(x))


def _successive_difference_spread(diffs) -> float:
    """Scaled median absolute difference between successive measurements, as a
    per-measurement standard deviation (a difference of two draws has √2 times
    the spread of one)."""
    return MAD_NORMAL_CONSISTENCY * float(np.median(np.abs(diffs))) / math.sqrt(2)


#: Same-release differences (so at least four runs) below which
#: :func:`same_release_spread` gives no estimate. Deliberately stricter
#: than :func:`night_to_night_spread`, which accepts three values (two
#: differences): with fewer pairs one noisy repeat decides the median.
MIN_SAME_RELEASE_DIFFERENCES = 3


def same_release_spread(
    values, releases, max_differences: int = BASELINE_WINDOW_RUNS,
) -> tuple[float, float, int] | None:
    """Run-to-run variability of a chronological series with Key4hep stack
    changes excluded: only differences between consecutive runs of one release.

    Nights sharing a release re-measure the same Key4hep stack (see gate 5
    above), so a step between releases, which may be a genuine stack change,
    never enters. This is *not* pure measurement noise: consecutive runs of one
    release are routinely benchmarked by different k4Bench commits (see
    :mod:`k4bench.blame.builder`), so a harness, plugin or configuration change
    between them counts here too. A noise-only estimate would additionally need
    pairs with identical benchmark provenance. The latest *max_differences* are
    kept and scaled like :func:`night_to_night_spread`.

    *values* and *releases* are parallel and already in run order, restricted
    to the runs that should count (reliable, finite). Returns ``(spread,
    median of the values the differences came from, number of differences)``,
    or ``None`` below :data:`MIN_SAME_RELEASE_DIFFERENCES`.
    """
    x = np.asarray(values, dtype=float)
    rel = list(releases)
    pairs = [k for k in range(1, len(x)) if rel[k] == rel[k - 1]]
    pairs = pairs[-max_differences:]
    if len(pairs) < MIN_SAME_RELEASE_DIFFERENCES:
        return None
    later = np.asarray(pairs)
    diffs = x[later] - x[later - 1]
    used = np.unique(np.concatenate([later, later - 1]))
    return _successive_difference_spread(diffs), float(np.median(x[used])), len(pairs)


def recent_movement(values, window: int = NOISE_WINDOW_RUNS) -> tuple[float, float] | None:
    """``(night_to_night_spread, median)`` of the last *window* values of a
    series in run order, or ``None`` below three values.

    A descriptive reading of recent all-run movement: across releases, so
    unlike :func:`same_release_spread` it also contains Key4hep stack
    changes. It is not the noise floor :func:`evaluate_series` applied
    to the newest values — the walk reads its window before adding the release
    under judgement, whereas this includes that release.
    """
    x = np.asarray(values, dtype=float)[-window:]
    if len(x) < 3:
        return None
    return night_to_night_spread(x), float(np.median(x))


def robust_baseline(values: np.ndarray) -> tuple[float, float]:
    """Return ``(median, scaled_mad)`` of *values*.

    The MAD is scaled by :data:`MAD_NORMAL_CONSISTENCY` so the z-scores built
    from it are comparable to classical standard scores under normality.
    """
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return med, MAD_NORMAL_CONSISTENCY * mad


def robust_change(x: float, med: float, mad: float) -> tuple[float | None, float]:
    """Return ``(pct_change, z_score)`` of *x* against baseline ``(med, mad)``.

    Shared by the confirmation walk below and by
    :mod:`k4bench.regression.report_builder`'s one-shot region-contributor
    lookup, so both use exactly the same robust-statistics math.
    """
    delta = x - med
    pct_change = delta / med if med != 0 else None
    if mad > 0:
        z = delta / mad
    else:
        # A perfectly flat baseline: any deviation is infinitely surprising
        # statistically; the practical-effect floor alone decides.
        z = 0.0 if delta == 0 else math.copysign(math.inf, delta)
    return pct_change, z


def _fmt_date(value) -> str:
    """Render a run date as ``YYYY-MM-DD`` (empty string when unknown)."""
    ts = pd.to_datetime(value, errors="coerce")
    return "" if pd.isna(ts) else ts.strftime("%Y-%m-%d")


#: The other way a metric can move. A night that tripped one way is evidence
#: that a change the other way had not entered yet.
_OPPOSITE = {Direction.UP: Direction.DOWN, Direction.DOWN: Direction.UP}


def _identity(row) -> tuple[str, str]:
    """``(run_id, run_date)`` of *row* — the run directory and the release it
    measured. Kept as one value so the pair can never drift apart."""
    return str(row.run_id), _fmt_date(row.run_date)


def release_key(run_date, run_id) -> str:
    """The release a night measured: its date, or its run id when the date is
    unknown.

    The walk below groups on this, and so does every consumer that has to line
    a night up with the software state it measured (see
    :mod:`k4bench.regression.history`). One definition, because a night placed
    in one release here and another release there would compare a metric
    against a baseline it was never judged under. A row with no usable date
    keys on its run id and therefore forms a single-night group of its own,
    which is what makes the degradation explicit rather than silently pooling
    every undated night together.
    """
    return _fmt_date(run_date) or str(run_id)


def with_current_machine(history: pd.DataFrame) -> pd.DataFrame:
    """*history* (sorted in night order) with a night naming no CPU model in
    its optional ``machine`` column given the model of the night before.

    Absence is no evidence of another machine, so such a night belongs to the
    segment it sits in rather than splitting its release; nights before the
    first one naming a model keep none.
    """
    if "machine" not in history.columns:
        return history
    named = history["machine"].map(lambda m: isinstance(m, str) and bool(m))
    return history.assign(machine=history["machine"].where(named).ffill())


def evaluate_series(
    history: pd.DataFrame,
    *,
    series: SeriesId,
) -> list[MetricVerdict]:
    """Chronologically evaluate one metric history and return its verdict series.

    *history* holds the full ordered history of one series (one
    :class:`SeriesId`), with columns:

    - ``run_id`` — run identifier (the nightly date directory name),
    - ``run_date`` — datetime-like, defines the evaluation order,
    - ``value`` — the metric value (missing and non-finite rows are skipped),
    - ``reliable`` — the per-run reliability tri-state
      (``True``/``False``/``None``). Only ``False`` excludes a run: an
      *unknown* verdict (no machine info) is not evidence of contention, and
      excluding it would starve baselines on histories without machine info —
      the same policy as the dashboard's reliability filter.

    The unit of change is the **release**: nights sharing a ``run_date`` are
    repeat measurements of one software state, and all engine state transitions
    happen at those boundaries. Rows whose release date is
    unknown fall back to their run date and therefore form single-night
    groups, where the walk degrades to a plain night-by-night pass. Within a
    release, every judged night is compared against one baseline snapshot
    ``(median, MAD)`` frozen on entering the release from state accumulated
    under earlier releases only — so every report night of one release
    agrees on what the release was judged against. The two-strike pending
    state still moves night by night (a WATCH set by an earlier night of the
    same release confirms on a later one — a second run of the same binary
    is independent evidence against a machine fluke; a clean night clears an
    unconfirmed WATCH). Unreliable runs are skipped entirely — they neither
    confirm nor reset a pending WATCH, since there is no evidence either way
    for that night. Optional ``platform`` and ``detector`` columns mark rows a
    continued history took from a replaced platform or detector config; a
    pending WATCH never carries across a change of either, and a replaced
    detector config's nights of a release split it into a segment of their own. Returns the full verdict series (the dashboard
    drill-down shades from it); callers wanting "tonight's" verdict take the
    last element.

    A confirmation is **sticky while the release's evidence supports it**:
    once a change is confirmed in a direction, every later night of the
    release tripping the same way is also ``CONFIRMED`` and carries the
    *same* ``onset_*``/``last_accepted_*`` window (the regression is a
    property of the release, and every night re-measuring it reports it
    identically — identical windows also keep the blame sidecar's per-window
    dedup stable). A single OK night inside the release does not clear the
    confirmed state — it is reported OK with a note that the release median
    still sits beyond the baseline. But retention is decided by that median:
    when enough quiet nights pull the median of the release's judged values
    back inside the gates, the confirmation is revoked (the confirming
    nights were more likely noise), a later trip starts a fresh two-strike
    cycle, and the release triggers no boundary re-anchor.

    Leaving a release that confirmed a change is the **change-point**: the
    baseline window is re-anchored there (cleared and re-seeded with all of
    the release's reliable judged values), so an expected/accepted change
    alerts on the release that introduced it and on every re-measurement of
    that release, then falls quiet from the next release on. While the new
    segment is still short (< :data:`MIN_BASELINE_RUNS` points) the walk
    keeps judging — against the growing segment's median, with the
    *pre-change* scaled MAD as the spread proxy (the noise level changes far
    less than the level itself) — so a second change arriving right after a
    confirmed one is still caught rather than falling into a blind window.
    A release that confirmed nothing simply appends its judged values to the
    baseline in night order and carries any still-pending WATCH forward.

    Each ``CONFIRMED`` verdict also carries the window the change entered in:
    ``onset_*`` (the WATCH night — where it first appeared, one reliable night
    before it was confirmed) and ``last_accepted_*`` (the newest night before
    that whose value ruled this change out). Because confirmation trails
    onset, the confirmed night is the wrong place to look for a cause; the
    change landed in ``(last_accepted, onset]``. Both ends may fall inside
    one release (first night OK, later nights confirm): such a same-release
    window proves the stack did not move between them. An unreliable night
    inside the window is skipped, not judged, so it never narrows the
    window — it is spanned by it.

    The base end is read per direction: a night is evidence against a change
    *this* way if it sat within baseline variation, and equally if it tripped
    the *other* way — a value on the far side of the baseline is further still
    from where a change this way would have put it. So an unrelated one-night
    swing upward does not push the base of a later downward step back past it,
    and the sibling metrics of one run group, which usually step together,
    keep agreeing on one window instead of fanning out over their own noise.

    A change can be **confirmed late**: a step too small to clear the gates
    while the baseline window still holds an older level clears them once
    that level has aged out and the spread has narrowed, with nothing new in
    the measurement. The nights before the WATCH then sat at the changed level
    too, and the base the walk tracked is one of them. So when the base,
    judged against the snapshot that confirmed the change, trips the same
    way, the window is moved back over every preceding night already at the
    changed level — closer to it than to the baseline median, or tripping the
    same way — and based on the newest night before them that was not. The
    move never crosses a re-anchor: a segment at the changed level from its
    start is based on the re-anchor's seed night, and one that never settled
    stays open-ended.
    """
    floor = EFFECT_FLOOR[series.metric_family]
    abs_delta_floor = ABS_DELTA_FLOOR.get(series.metric_family, 0.0)

    df = with_current_machine(history.sort_values(["run_date", "run_id"], kind="stable"))
    # A night with nothing to judge touches no state: not the baseline, not
    # `pending`, not which machine the series is on. The CPU model it named
    # still stands for later nights naming none, so it is dropped after the
    # fill above.
    values = pd.to_numeric(df["value"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    unreliable = df["reliable"].map(lambda reliable: reliable is False).to_numpy(dtype=bool)
    df = df.assign(value=values)[np.isfinite(values) & ~unreliable]
    baseline: deque[float] = deque(maxlen=BASELINE_WINDOW_RUNS)
    #: The newest reliable values in night order, re-anchor or not: what the
    #: noise floor is read from.
    recent: deque[float] = deque(maxlen=NOISE_WINDOW_RUNS)
    pending: Direction | None = None
    pending_run: tuple[str, str] | None = None   # the WATCH night's identity (the onset)
    #: Per direction, the newest reliable judged night that measured the series
    #: as *not* having moved that way — the base end of a window confirmed in
    #: that direction. A night within baseline variation testifies for both
    #: directions; a night that tripped testifies for the opposite one, since
    #: its value sits on the far side of the baseline and is therefore even
    #: further from the level a change this way would have put it at. Keeping
    #: the two ends apart is what stops an unrelated trip one way from
    #: widening the window of a change the other way.
    last_absent: dict[Direction, tuple[str, str] | None] = {
        Direction.UP: None, Direction.DOWN: None,
    }
    anchor_date: str | None = None      # date of the last confirmed change-point
    anchor_mad: float = 0.0             # pre-change spread, proxy while re-anchoring
    #: The confirmed change behind ``anchor_date``; ``None`` when a change of
    #: machine moved the baseline.
    accepted_step: AcceptedStep | None = None
    #: Every reliable judged night since the last re-anchor, in night order, as
    #: ``(identity, value)``: what a late confirmation's window is moved back
    #: over.
    judged_nights: list[tuple[tuple[str, str], float]] = []
    #: The re-anchor's seed night, bounding a window moved back to the start of
    #: ``judged_nights``; ``None`` before any re-anchor.
    segment_base: tuple[str, str] | None = None
    verdicts: list[MetricVerdict] = []

    def _tripped_way(value: float, med: float, mad: float) -> Direction | None:
        """The way *value* clears both gates against ``(med, mad)``, if it does."""
        delta = value - med
        pct_change, z = robust_change(value, med, mad)
        # No fraction exists of a zero baseline: any change from it is beyond
        # the relative floor, and the absolute floor decides.
        effect = abs(pct_change) if pct_change is not None else math.inf
        if abs(z) > Z_THRESHOLD and effect > floor and abs(delta) >= abs_delta_floor:
            return Direction.UP if delta > 0 else Direction.DOWN
        return None

    def _late_window(
        onset: tuple[str, str], base: tuple[str, str] | None,
        direction: Direction, x: float, med: float, mad: float,
    ) -> tuple[tuple[str, str], tuple[str, str] | None] | None:
        """``(onset, base)`` of a change confirmed late tonight at *x*, or
        ``None`` when the base the walk tracked does not trip against the
        confirming snapshot ``(med, mad)``."""
        ids = [identity for identity, _ in judged_nights]
        if base not in ids or onset not in ids:
            return None
        if _tripped_way(judged_nights[ids.index(base)][1], med, mad) is not direction:
            return None
        k = ids.index(onset)
        # The changed level: the WATCH night and every night that kept it
        # pending through tonight, all of which tripped this way.
        new_level = float(np.median([v for _, v in judged_nights[k:]] + [x]))
        midpoint = (med + new_level) / 2

        def changed(value: float) -> bool:
            beyond = value < midpoint if direction is Direction.DOWN else value > midpoint
            return beyond or _tripped_way(value, med, mad) is direction

        while k > 0 and changed(judged_nights[k - 1][1]):
            k -= 1
        return judged_nights[k][0], judged_nights[k - 1][0] if k > 0 else segment_base

    def _verdict(row, **kw) -> MetricVerdict:
        run_id, run_date = _identity(row)
        return MetricVerdict(
            detector=series.detector,
            platform=series.platform,
            sample=series.sample,
            label=series.label,
            metric_family=series.metric_family,
            metric=series.metric,
            sub_detector=series.sub_detector,
            run_id=run_id,
            run_date=run_date,
            **kw,
        )

    # Group the sorted rows by release: nights sharing one are repeat
    # measurements of one software state and must all be judged against the
    # same snapshot. A row with no usable date keys on its run_id, so it forms
    # a single-night group and the walk stays night-by-night for it. A
    # replaced detector config's nights of a release the successor also
    # measured are another geometry, so they form a segment of their own: the
    # successor's nights neither share their median nor re-anchor on them.
    # A change of machine splits a release too: its nights on the new machine
    # measure a different level.
    def _segment_key(row) -> tuple[str, str | None, str | None]:
        detector = getattr(row, "detector", None)
        machine = getattr(row, "machine", None)
        return (
            release_key(row.run_date, row.run_id),
            detector if isinstance(detector, str) and detector else None,
            machine if isinstance(machine, str) and machine else None,
        )

    # Which platform and detector config measured the previous row, for a
    # history that continues a replaced one's (optional ``platform`` and
    # ``detector`` columns; empty on the series' own rows).
    previous_source: object = object()
    #: The CPU model of the newest segment that named one (optional ``machine``
    #: column), and whether the series moved off it without a reliable night
    #: on the new model yet to anchor on. A segment naming no model ran on this
    #: one as far as the history knows: absence is no evidence of another
    #: machine, so it neither starts a move nor is judged against the model
    #: before a pending one.
    current_machine: str | None = None
    anchor_due = False
    #: Wording for the reason of nights judged against a provisional baseline.
    anchor_cause = ""
    moved_from: str | None = None

    for (release_date, _, machine), group in groupby(
        df.itertuples(index=False), key=_segment_key,
    ):
        # The baseline cannot move inside a release (judged values enter it at
        # the boundary below), so its window is resolved once, here.
        window = np.asarray(baseline, dtype=float)
        if machine is not None:
            if current_machine is not None and machine != current_machine:
                anchor_due = True
                moved_from = current_machine
                pending = pending_run = None  # two strikes come from one machine
            current_machine = machine
        anchoring = anchor_due

        # Per-release state, reset at every boundary.
        # snapshot: (med, mad, reanchoring, n_base)
        snapshot: tuple[float, float, bool, int] | None = None
        warming: bool | None = None       # decided once, at the first reliable night
        release_windows: dict[Direction, tuple] = {}  # direction -> (window, first-confirmed night)
        release_values: list[float] = []  # reliable judged values, night order
        release_last_reliable: tuple[str, str] | None = None
        #: The release's newest night that measured the level it confirmed —
        #: a ``CONFIRMED`` night, so its value is the changed one. This is
        #: what the re-anchor below seeds the directional bounds with: a
        #: confirmed release may also hold nights that dipped back or flapped
        #: the other way, and those sat at the *old* level, so neither of them
        #: is evidence about the level the re-anchor is about to accept.
        release_last_at_new_level: tuple[str, str] | None = None

        for row in group:
            source = tuple(
                marker if isinstance(marker, str) and marker else None
                for marker in (getattr(row, "platform", None), getattr(row, "detector", None))
            )
            if source != previous_source:
                # Two strikes must come from one series: a WATCH the replaced
                # platform or detector set on its last night would otherwise
                # confirm on the successor's first and open the window before
                # the switch.
                pending = pending_run = None
                previous_source = source
            x = float(row.value)

            if anchoring:
                # The first reliable nights on another machine set its level;
                # nothing here measures the software against the old one.
                verdicts.append(_verdict(
                    row,
                    value=x, baseline_median=None, baseline_mad=None,
                    pct_change=None, z_score=None,
                    severity=Severity.UNKNOWN, direction=Direction.NONE,
                    unjudged=Unjudged.MACHINE_CHANGE,
                    reason=(
                        f"first release measured on {current_machine} (previously "
                        f"{moved_from}) — sets the level later nights are "
                        f"judged against, not judged itself"
                    ),
                ))
                release_values.append(x)
                release_last_reliable = _identity(row)
                continue

            if warming is None:
                # Decided once per release, at its first reliable night, from
                # state that predates the release entirely.
                warming = len(window) < MIN_BASELINE_RUNS and anchor_date is None
            if warming:
                # Warm-up covers the whole release: judging a later night of
                # this release against a window already containing its earlier
                # nights would break the frozen-snapshot invariant (and with a
                # short history, same-release values could dominate the median
                # and mask a step). The values enter the baseline only at the
                # boundary; judging starts with the next release.
                verdicts.append(_verdict(
                    row,
                    value=x, baseline_median=None, baseline_mad=None,
                    pct_change=None, z_score=None,
                    severity=Severity.UNKNOWN, direction=Direction.NONE,
                    unjudged=Unjudged.INSUFFICIENT_HISTORY,
                    reason=(
                        f"only {len(window)} reliable baseline runs "
                        f"(<{MIN_BASELINE_RUNS}) — not judged"
                    ),
                ))
                release_values.append(x)
                continue

            if snapshot is None:
                # First judged night of the release: freeze the snapshot every
                # night of this release is judged against, built from state
                # accumulated under earlier releases only.
                reanchoring = len(window) < MIN_BASELINE_RUNS
                if reanchoring:
                    # Short post-change segment: its median is already the best
                    # center, but its MAD is too unstable to trust — inherit
                    # the pre-change spread instead, so a second change right
                    # after a confirmed one is still detectable (no blind
                    # window).
                    med = float(np.median(window))
                    mad = anchor_mad
                else:
                    med, mad = robust_baseline(window)
                # Never narrower than the series actually moves night to
                # night. A window's spread only describes the level it holds,
                # and a re-anchor keeps the previous level's spread in force; a
                # series that keeps hopping between levels would otherwise
                # confirm every hop against the quiet of the last one.
                mad = max(mad, night_to_night_spread(recent))
                snapshot = (med, mad, reanchoring, len(window))

            med, mad, reanchoring, n_base = snapshot
            delta = x - med
            pct_change, z = robust_change(x, med, mad)
            tripped = _tripped_way(x, med, mad) is not None

            # Balance-of-evidence gate: both *retaining* an existing
            # confirmation and *creating* a new one require the median of the
            # release's judged nights (tonight included) to clear the gates in
            # that direction. Confirmation took two agreeing nights, so one
            # quiet night cannot outvote it — but once quiet nights hold the
            # release median inside the band, the better explanation for the
            # tripping nights is noise: an existing confirmation is revoked
            # for the rest of the release (a later trip starts a fresh
            # two-strike cycle, and no boundary re-anchor happens — the
            # baseline is never re-seated on a fluke level), and a would-be
            # new confirmation stays a WATCH until the median supports it.
            revised_first: tuple[str, str] | None = None
            release_median = None
            median_delta = 0.0
            median_trips = False
            if release_windows or tripped:
                release_median = float(np.median(np.asarray(release_values + [x])))
                median_delta = release_median - med
                median_trips = _tripped_way(release_median, med, mad) is not None

            def _median_supports(d: Direction) -> bool:
                right_way = median_delta > 0 if d is Direction.UP else median_delta < 0
                return median_trips and right_way

            for d in list(release_windows):
                if not _median_supports(d):
                    _, revised_first = release_windows.pop(d)

            window: tuple | None = None
            first_confirmed: tuple[str, str] | None = None
            if not tripped:
                severity, direction = Severity.OK, Direction.NONE
                pending = pending_run = None  # a clean night clears an unconfirmed WATCH
                last_absent[Direction.UP] = last_absent[Direction.DOWN] = _identity(row)
                reason = "within baseline variation"
                if reanchoring:
                    reason += (f" (re-anchoring after {anchor_cause} on "
                               f"{anchor_date}, {n_base}/{MIN_BASELINE_RUNS} runs "
                               f"at the new level)")
                if release_windows:
                    _, retained_first = next(iter(release_windows.values()))
                    m_chg = (
                        f"{(release_median - med) / med:+.1%}"
                        if med != 0
                        else f"{release_median - med:+.3f} (abs)"
                    )
                    reason += (f" — but this release's median is still {m_chg} vs "
                               f"baseline (change confirmed {retained_first[0]}); "
                               f"tonight's value looks like noise")
                elif revised_first is not None:
                    reason += (f" — confirmation revised: this release's median is "
                               f"back within baseline (was confirmed "
                               f"{revised_first[0]})")
            else:
                direction = Direction.UP if delta > 0 else Direction.DOWN
                last_absent[_OPPOSITE[direction]] = _identity(row)
                if direction in release_windows:
                    # The release already confirmed a change this way: every
                    # further night re-measuring it reports the same verdict
                    # with the same window (the regression belongs to the
                    # release, not to the night that confirmed it first). This
                    # night also invalidates any opposite-direction pending
                    # WATCH — two strikes must be consecutive reliable nights,
                    # and this night sits between them.
                    severity = Severity.CONFIRMED
                    window, first_confirmed = release_windows[direction]
                    pending = pending_run = None
                elif pending is direction:
                    if _median_supports(direction):
                        severity = Severity.CONFIRMED
                        # The change appeared on the WATCH night, one reliable
                        # night before this one, and was last absent on
                        # `last_accepted` — so it entered in `(last_accepted,
                        # onset]`. `last_accepted` stays None if the series
                        # never settled, leaving the window open-ended rather
                        # than falsely tight.
                        onset = (
                            pending_run
                            if pending_run is not None
                            else _identity(row)
                        )
                        # Unless the confirmation came late, with the base
                        # already at the changed level (see the docstring).
                        window = _late_window(
                            onset, last_absent[direction], direction, x, med, mad,
                        ) or (onset, last_absent[direction])
                        first_confirmed = _identity(row)
                        release_windows[direction] = (window, first_confirmed)
                        pending = pending_run = None
                    else:
                        # Two consecutive measurements trip, but the release
                        # as a whole does not yet support the step. Keep the
                        # original WATCH pending so another agreeing night can
                        # confirm it with the correct onset once the release
                        # median also clears the gates.
                        severity = Severity.WATCH
                else:
                    severity = Severity.WATCH
                    pending, pending_run = direction, _identity(row)
                change = (
                    f"{pct_change:+.1%}" if pct_change is not None
                    else f"{delta:+.3f} (abs)"
                )
                z_txt = "inf" if math.isinf(z) else f"{z:.1f}"
                reason = f"{change} vs baseline median {med:.4g} (robust z={z_txt})"
                if first_confirmed is not None and first_confirmed != _identity(row):
                    # A re-measurement of an already-confirmed change reads as
                    # a repeat, not fresh news.
                    reason += (f" — repeat: first confirmed for this release "
                               f"on {first_confirmed[0]}")

            onset_run_id = onset_run_date = last_accepted_run_id = last_accepted_run_date = None
            if window is not None:
                onset_run_id, onset_run_date = window[0]
                if window[1] is not None:
                    last_accepted_run_id, last_accepted_run_date = window[1]

            verdicts.append(_verdict(
                row,
                value=x, baseline_median=med, baseline_mad=mad,
                pct_change=pct_change, z_score=z,
                severity=severity, direction=direction, reason=reason,
                onset_run_id=onset_run_id, onset_run_date=onset_run_date,
                last_accepted_run_id=last_accepted_run_id,
                last_accepted_run_date=last_accepted_run_date,
                first_confirmed_run_id=(
                    first_confirmed[0] if first_confirmed is not None else None
                ),
                # Provisional baseline, as a field rather than only in `reason`.
                # Set on every severity judged against it: a series settling onto
                # a new level is not a control whatever tonight's verdict says.
                reanchor_run_date=anchor_date if reanchoring else None,
                accepted_step=accepted_step if reanchoring else None,
            ))
            release_values.append(x)
            release_last_reliable = _identity(row)
            judged_nights.append((_identity(row), x))
            if severity is Severity.CONFIRMED:
                release_last_at_new_level = _identity(row)

        # Release boundary: the only place baseline state moves for judged
        # nights.
        if anchoring and release_values:
            # A machine change-point: the new machine's level is the baseline
            # from here on. The previous level's spread, relative to it, is the
            # interim noise estimate. A history still warming up when it moved
            # simply restarts its warm-up on the new machine.
            if len(window) >= MIN_BASELINE_RUNS:
                old_med, old_mad = robust_baseline(window)
                old_mad = max(old_mad, night_to_night_spread(recent))
                new_med = float(np.median(np.asarray(release_values)))
                scale = new_med / old_med if old_med > 0 and new_med > 0 else 1.0
                anchor_mad = old_mad * scale
                anchor_date = release_date
                anchor_cause = f"the move to {current_machine}"
            else:
                anchor_date = None
            accepted_step = None
            baseline.clear()
            baseline.extend(release_values)
            # The noise floor reads successive differences, and the hop between
            # machines is not noise.
            recent.clear()
            recent.extend(release_values)
            last_absent[Direction.UP] = last_absent[Direction.DOWN] = release_last_reliable
            segment_base = release_last_reliable
            judged_nights.clear()
            anchor_due = False
            continue
        recent.extend(release_values)
        if release_windows and snapshot is not None:
            # A change-point: the new level is the normal one from here on.
            # Re-anchor the window on the release's values so the old median
            # stops being the yardstick, and carry the spread this release was
            # judged against as the interim noise estimate — a confirmation
            # always has one, since a window can only be opened by a judged
            # night, and the level moves far more than the noise does.
            anchor_mad = snapshot[1]
            # Only a direction the release median supports keeps its window, so
            # there is exactly one.
            (step_direction, ((step_onset, step_base), confirmed_by)), = release_windows.items()
            old_level = snapshot[0]
            new_level = float(np.median(np.asarray(release_values)))
            accepted_step = AcceptedStep(
                direction=step_direction,
                value=new_level,
                baseline_median=old_level,
                pct_change=robust_change(new_level, old_level, anchor_mad)[0],
                first_confirmed_run_id=confirmed_by[0],
                onset_run_id=step_onset[0],
                onset_run_date=step_onset[1],
                last_accepted_run_id=step_base[0] if step_base is not None else None,
                last_accepted_run_date=step_base[1] if step_base is not None else None,
            )
            baseline.clear()
            baseline.extend(release_values)
            anchor_date = release_date
            anchor_cause = "confirmed change"
            pending = pending_run = None
            # Re-anchoring redefines the accepted level as the post-change
            # one, so both bounds restart from the newest night measured *at*
            # that level. Carrying a pre-change night forward would blame an
            # already-accepted change; clearing them would leave a second step
            # that confirms before any OK night — the case the re-anchor
            # exists to keep catching — with no lower bound at all. A release
            # that confirmed always has such a night, so the fallback is only
            # a guard.
            last_absent[Direction.UP] = last_absent[Direction.DOWN] = (
                release_last_at_new_level or release_last_reliable
            )
            # Nights before the re-anchor measured an accepted level, so a late
            # window is never moved back past it.
            segment_base = last_absent[Direction.UP]
            judged_nights.clear()
        else:
            # No confirmation: the release's judged values age into the
            # baseline in night order (a WATCH value included — one outlier
            # cannot move a 14-point median), and a still-pending WATCH
            # carries into the next release.
            baseline.extend(release_values)

    return verdicts
