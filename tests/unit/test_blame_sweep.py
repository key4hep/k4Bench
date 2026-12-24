"""Unit tests for :mod:`k4bench.blame.sweep` — every configuration of a scope,
read as one picture.

The fixtures are reduced from the 2026-09-25 night: ILD_FCCee_v02's sweep, where
nineteen configurations stepped in mean event time while their median and
trimmed mean held; ILD_FCCee_v01's, where two configurations stepped in opposite
directions on a baseline that did not move; and ALLEGRO_o2_v01's, where every
configuration's VmPeak stepped and removing the silicon wrapper shrank it.
"""

from __future__ import annotations

import dataclasses

import pytest

from k4bench.blame.sweep import (
    ELSEWHERE,
    OK,
    SETTLING,
    STEPPED,
    UNJUDGED,
    WATCH,
    same_step_elsewhere,
    scope_sweep,
    time_shape,
    window_sweeps,
)
from k4bench.blame.summary import family_reading_lines
from k4bench.regression.models import (
    AcceptedStep,
    Direction,
    EventProfile,
    EventSample,
    MetricVerdict,
    NightlyReport,
    RegionDelta,
    RunGroupReport,
    Severity,
    Unjudged,
)

_PLAT = "x86_64-el9-gcc16-opt"
_WINDOW = ("2026-09-23", "2026-09-24")


def _v(label, metric, pct, severity=Severity.OK, *, detector="ILD_FCCee_v02",
       onset="2026-09-24", base="2026-09-23", value=None, baseline=None, **kw):
    confirmed = severity is Severity.CONFIRMED
    return MetricVerdict(
        detector=detector, platform=_PLAT, sample="single_e-_10GeV",
        label=label, metric_family="memory" if "mb" in metric else "time",
        metric=metric, sub_detector=None, run_id="2026-09-25",
        run_date="2026-09-24",
        value=value if value is not None else 1.0 + (pct or 0.0),
        baseline_median=baseline if baseline is not None else 1.0,
        baseline_mad=0.01, pct_change=pct, z_score=5.0,
        severity=severity,
        direction=Direction.NONE if not confirmed else (
            Direction.UP if (pct or 0) > 0 else Direction.DOWN
        ),
        reason="",
        onset_run_id=onset if confirmed else None,
        onset_run_date=onset if confirmed else None,
        last_accepted_run_id=base if confirmed else None,
        last_accepted_run_date=base if confirmed else None,
        **kw,
    )


def _timing(label, mean, median, trimmed, wall, stepped=False, **kw):
    """One configuration's four time metrics; *stepped* confirms mean and wall."""
    s = Severity.CONFIRMED if stepped else Severity.OK
    return [
        _v(label, "mean_time_s", mean, s, **kw),
        _v(label, "median_time_s", median, **kw),
        _v(label, "trimmed_mean_time_s", trimmed, **kw),
        _v(label, "wall_time_s", wall, s, **kw),
    ]


def _group(verdicts, *, detector="ILD_FCCee_v02", reliable=True, **kw):
    return RunGroupReport(
        detector=detector, platform=_PLAT, sample="single_e-_10GeV",
        k4h_release="key4hep-2026-09-24", run_date="2026-09-25",
        run_id="2026-09-25", verdicts=list(verdicts), reliable=reliable,
        geometry_path=f"FCCee/ILD_FCCee/compact/{detector}/{detector}.xml", **kw,
    )


def _ild_v02():
    return scope_sweep(_group([
        *_timing("baseline", -0.072, -0.012, -0.013, -0.071, stepped=True),
        *_timing("no_ScreenSol", -0.120, -0.011, -0.018, -0.115, stepped=True),
        *_timing("no_TPC", +0.108, -0.007, -0.005, +0.100, stepped=True),
        *_timing("no_Gold_STL", +0.061, +0.003, -0.005, +0.055, stepped=True),
        *_timing("no_LumiCal", -0.090, -0.011, -0.010, -0.085, stepped=True),
        *_timing("no_Vertex", -0.031, -0.012, -0.016, -0.029),
        *_timing("no_VertexBarrel", -0.018, -0.016, -0.015, -0.018),
        *_timing("no_InnerTrackers", -0.010, -0.020, -0.019, -0.009),
        *_timing("no_EcalBarrel", -0.011, -0.004, -0.013, -0.010),
        _v("baseline", "peak_vmem_mb", 0.001),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])


def test_a_step_the_median_and_trimmed_mean_did_not_follow_is_carried_by_long_events():
    reading = _ild_v02().reading("time")
    assert reading.lead == "mean_time_s"
    assert dict(reading.shapes)["baseline"].kind == "tail"
    assert set(reading.tail) == {
        "baseline", "no_ScreenSol", "no_TPC", "no_Gold_STL", "no_LumiCal",
    }


def test_the_pattern_names_the_opposite_rows_and_the_configurations_without_the_step():
    reading = _ild_v02().reading("time")
    assert reading.stepped[0] == "no_ScreenSol"  # largest move first
    assert (reading.down, reading.up) == (3, 2)
    assert set(reading.opposite) == {"no_TPC", "no_Gold_STL"}
    # Under a third of the typical step (median of |9.0, 7.2, 12.0, 10.8, 6.1|
    # is 9.0%): the step is absent there.
    assert set(reading.absent) == {"no_VertexBarrel", "no_InnerTrackers", "no_EcalBarrel"}
    assert reading.unconfirmed == ("no_Vertex",)
    assert reading.isolated is False
    assert dict(reading.smaller) == {"no_Vertex": pytest.approx(0.031 / 0.072)}
    assert dict(reading.larger) == {"no_ScreenSol": pytest.approx(0.120 / 0.072)}


def test_isolated_opposite_rows_on_a_flat_baseline_are_named_as_such():
    # ILD_FCCee_v01 on 09-25: 36 configurations within ±3%, two outliers.
    sweep = scope_sweep(_group([
        *_timing("baseline", +0.016, -0.008, +0.011, +0.012),
        *_timing("no_HcalEndcap", -0.112, -0.013, -0.002, -0.107, stepped=True),
        *_timing("no_CompSol", +0.111, +0.009, +0.016, +0.107, stepped=True),
        *(v for i in range(10) for v in _timing(f"no_X{i}", 0.01 * (i % 3), 0.0, 0.0, 0.0)),
    ], detector="ILD_FCCee_v01"), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("time")
    assert reading.isolated is True
    assert set(reading.opposite) == set(reading.stepped) == {"no_HcalEndcap", "no_CompSol"}
    assert "baseline" in reading.absent
    assert reading.tail == ("no_HcalEndcap", "no_CompSol")


def test_a_baseline_that_moved_without_confirming_is_not_a_flat_one():
    # ALLEGRO_o2_v01 Z→bb: the baseline's wall time moved -5.8% (watched) and two
    # configurations confirmed — the whole sweep moved, nothing is isolated.
    sweep = scope_sweep(_group([
        _v("baseline", "wall_time_s", -0.058, Severity.WATCH),
        _v("no_LumiCalCooling", "wall_time_s", -0.086, Severity.CONFIRMED),
        _v("no_HCalBarrel", "wall_time_s", -0.070, Severity.CONFIRMED),
        _v("no_Vertex", "wall_time_s", -0.041),
    ], detector="ALLEGRO_o2_v01"), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("time")
    assert reading.lead == "wall_time_s"
    assert reading.isolated is False
    assert reading.baseline.status == WATCH
    assert set(reading.unconfirmed) == {"baseline", "no_Vertex"}


def test_a_move_against_the_steps_is_not_counted_as_unconfirmed_agreement():
    sweep = scope_sweep(_group([
        _v("no_ECAL", "wall_time_s", +0.09, Severity.CONFIRMED),
        _v("no_HCAL", "wall_time_s", +0.08, Severity.CONFIRMED),
        _v("no_Vertex", "wall_time_s", +0.04),
        _v("baseline", "wall_time_s", -0.045),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("time")
    assert reading.unconfirmed == ("no_Vertex",)
    assert reading.against == ("baseline",)
    assert reading.absent == ()
    text = "\n".join(family_reading_lines(sweep, "time"))
    assert "in the opposite direction, without confirming: baseline." in text


def test_a_memory_step_localised_by_its_size_against_the_baseline():
    # 09-25 ALLEGRO_o2_v01: -760 MB on the baseline, -315 MB without SiWrB,
    # -496 MB without SiWrD. Configurations differ in size, so the comparison is
    # in MB, never in percent (no_EMEC_turbine's -19.5% is the same -760 MB).
    def mem(label, pct, mb, base, stepped=True):
        return _v(label, "peak_vmem_mb", pct,
                  Severity.CONFIRMED if stepped else Severity.OK,
                  detector="ALLEGRO_o2_v01", value=base + mb, baseline=base)
    sweep = scope_sweep(_group([
        mem("baseline", -0.117, -760.0, 6620.0),
        mem("no_EMEC_turbine", -0.195, -760.0, 3900.0),
        mem("no_SiWrB", -0.049, -315.0, 6420.0, stepped=False),
        mem("no_SiWrD", -0.082, -496.0, 6050.0),
    ], detector="ALLEGRO_o2_v01"), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("memory")
    assert reading.lead == "peak_vmem_mb"
    assert dict(reading.smaller) == {
        "no_SiWrB": pytest.approx(315 / 760), "no_SiWrD": pytest.approx(496 / 760),
    }
    assert reading.larger == ()


def test_unknown_is_never_flat():
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", -0.07, Severity.CONFIRMED),
        _v("no_A", "mean_time_s", None, Severity.UNKNOWN,
           unjudged=Unjudged.INSUFFICIENT_HISTORY),
        _v("no_B", "mean_time_s", -0.01, reanchor_run_date="2026-09-10"),
        _v("no_C", "mean_time_s", -0.08, Severity.CONFIRMED,
           onset="2026-09-10", base="2026-09-08"),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    statuses = {row.label: row.cell("mean_time_s").status for row in sweep.rows}
    assert statuses == {
        "baseline": STEPPED, "no_A": UNJUDGED, "no_B": SETTLING, "no_C": ELSEWHERE,
    }
    reading = sweep.reading("time")
    # None of the three can say "the step is absent here". Two were judged and
    # only excluded from this window's comparison; one was not judged at all.
    assert reading.absent == () and reading.judged == 1
    assert dict(reading.unjudged) == {"no_A": "insufficient_history"}
    assert dict(reading.excluded) == {"no_B": SETTLING, "no_C": ELSEWHERE}


def test_a_wall_step_the_mean_event_time_did_not_follow_is_outside_the_event_loop():
    # ALLEGRO_o2_v01 no_EMEC_turbine on 09-25: wall -5.6%, mean -1.6% — a much
    # smaller geometry builds faster; the events did not change.
    sweep = scope_sweep(_group([
        _v("no_EMEC_turbine", "wall_time_s", -0.056, Severity.CONFIRMED),
        _v("no_EMEC_turbine", "mean_time_s", -0.016),
        _v("no_EMEC_turbine", "median_time_s", -0.013),
        _v("no_EMEC_turbine", "trimmed_mean_time_s", -0.015),
    ], detector="ALLEGRO_o2_v01"), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert time_shape(sweep.row("no_EMEC_turbine")).kind == "outside"


def test_a_step_the_typical_event_followed_is_typical():
    sweep = scope_sweep(_group(
        _timing("no_LumiCalCooling", -0.071, -0.077, -0.068, -0.086, stepped=True),
        detector="ALLEGRO_o2_v01",
    ), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert time_shape(sweep.row("no_LumiCalCooling")).kind == "typical"


def test_no_shape_is_claimed_without_a_judged_typical_view():
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", -0.07, Severity.CONFIRMED),
        _v("baseline", "median_time_s", None, Severity.UNKNOWN,
           unjudged=Unjudged.INSUFFICIENT_HISTORY),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert time_shape(sweep.row("baseline")) is None


def test_a_typical_event_seen_through_one_view_is_not_called_any_shape():
    # Only the median was judged: "the median and trimmed mean followed" (or did
    # not) would claim a view nobody read.
    for median in (-0.090, -0.001):
        sweep = scope_sweep(_group([
            _v("baseline", "mean_time_s", -0.100, Severity.CONFIRMED),
            _v("baseline", "median_time_s", median),
            _v("baseline", "trimmed_mean_time_s", None, Severity.UNKNOWN,
               unjudged=Unjudged.INSUFFICIENT_HISTORY),
        ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
        assert time_shape(sweep.row("baseline")) is None


def test_the_lead_is_what_the_baseline_stepped_in_else_what_stepped_most():
    # k4geo#607's ALLEGRO_o1_v03 single_e- (2026-06-27): the mean confirmed on
    # one configuration, the wall time on most of the sweep and the baseline.
    def sweep(baseline_wall):
        return scope_sweep(_group([
            _v("baseline", "wall_time_s", 0.101, baseline_wall),
            _v("baseline", "mean_time_s", 0.062),
            _v("no_A", "mean_time_s", 0.121, Severity.CONFIRMED),
            *(v for i in range(3) for v in (
                _v(f"no_W{i}", "wall_time_s", 0.09, Severity.CONFIRMED),
                _v(f"no_W{i}", "mean_time_s", 0.05),
            )),
        ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])

    assert sweep(Severity.CONFIRMED).lead_metric("time") == "wall_time_s"
    # Without the baseline, the metric most configurations stepped in leads.
    assert sweep(Severity.OK).lead_metric("time") == "wall_time_s"
    reading = sweep(Severity.OK).reading("time")
    assert reading.stepped == ("no_W0", "no_W1", "no_W2")
    assert reading.also == (("mean_time_s", ("no_A",)),)


def test_a_tie_in_how_often_metrics_stepped_goes_to_column_order():
    sweep = scope_sweep(_group([
        _v("no_A", "mean_time_s", 0.12, Severity.CONFIRMED),
        _v("no_B", "wall_time_s", 0.09, Severity.CONFIRMED),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert sweep.lead_metric("time") == "mean_time_s"


def test_the_event_profile_of_the_stepped_time_verdict_reaches_the_row():
    profile = EventProfile(
        base=EventSample(nights=1, n_events=999, mean=0.5277, median=0.4302,
                         stepping_mean=0.5248, mean_without_longest=0.4927),
        onset=EventSample(nights=2, n_events=999, mean=0.4939, median=0.4279,
                          stepping_mean=0.4909, mean_without_longest=0.4855),
    )
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", -0.072, Severity.CONFIRMED, event_profile=profile),
        _v("baseline", "median_time_s", -0.012),
        _v("baseline", "trimmed_mean_time_s", -0.013),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    shape = time_shape(sweep.row("baseline"))
    assert shape.profile is profile
    assert shape.mean_move == pytest.approx(-0.0641, abs=1e-4)
    assert shape.move_without_longest == pytest.approx(-0.0146, abs=1e-4)
    # Geant4 stepping carries the whole move: the time outside it held.
    assert shape.stepping_share == pytest.approx(1.0, abs=0.01)


def test_window_sweeps_keep_an_unread_scope_as_unread():
    report = NightlyReport(generated_at="x", groups=[
        _group([_v("baseline", "mean_time_s", -0.07, Severity.CONFIRMED)]),
        _group([_v("baseline", "mean_time_s", 0.2)], detector="ILD_FCCee_v01",
               reliable=False),
        _group([_v("baseline", "mean_time_s", 0.0)], detector="SiD",
               job_failures=["no run uploaded for SiD"]),
    ])
    report.groups.append(RunGroupReport(
        detector="IDEA_o2_v01", platform=_PLAT, sample="single_e-_10GeV",
        k4h_release="key4hep-2026-09-20", run_date="2026-09-25", run_id="2026-09-25",
        reliable=True,
    ))
    sweeps = window_sweeps(
        report, base_release=_WINDOW[0], onset_release=_WINDOW[1],
        stacks={"key4hep-2026-09-24"},
    )
    by_detector = {sweep.detector: sweep for sweep in sweeps}
    # Another release measured another window; a missing run measured nothing.
    assert set(by_detector) == {"ILD_FCCee_v01", "ILD_FCCee_v02"}
    assert "reliability check" in by_detector["ILD_FCCee_v01"].unread
    assert by_detector["ILD_FCCee_v02"].unread == ""


def test_a_same_release_window_is_read_by_its_runs():
    # Base and onset are one release, so ``(D, D]`` alone is empty and would
    # read the step that formed the window as one from elsewhere. The runs
    # decide: an onset run inside ``(base_run, onset_run]`` is this window's.
    day = "2026-09-24"

    def runs(label, base_run, onset_run):
        return [
            dataclasses.replace(v, last_accepted_run_id=base_run, onset_run_id=onset_run)
            if v.severity is Severity.CONFIRMED else v
            for v in _timing(label, +0.20, +0.18, +0.19, +0.20, stepped=True,
                             onset=day, base=day)
        ]

    group = _group([
        *runs("baseline", "2026-09-24-r1", "2026-09-24-r2"),
        *runs("no_TPC", "2026-09-24-r2", "2026-09-24-r3"),
    ])
    sweep = scope_sweep(group, base_release=day, onset_release=day,
                        base_run="2026-09-24-r1", onset_run="2026-09-24-r2")
    assert sweep.reading("time").stepped == ("baseline",)
    assert sweep.row("no_TPC").cell("mean_time_s").status == ELSEWHERE
    # Without the runs the same window has no inside at all.
    blind = scope_sweep(group, base_release=day, onset_release=day)
    assert blind.reading("time").stepped == ()


def test_a_failed_configuration_costs_itself_and_not_the_sweep():
    group = _group([_v("baseline", "mean_time_s", -0.07, Severity.CONFIRMED)],
                   job_failures=["config no_TPC produced no results"])
    sweep = scope_sweep(group, base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert sweep.unread == ""
    assert sweep.failures == ("config no_TPC produced no results",)
    assert sweep.reading("time").stepped == ("baseline",)


def test_an_ok_cell_keeps_its_move_and_a_failed_configuration_reads_failed():
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", 0.02),
        _v("no_A", "mean_time_s", 0.0, Severity.FAILURE),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert sweep.row("baseline").cell("mean_time_s").status == OK
    assert sweep.row("baseline").cell("mean_time_s").pct == 0.02
    assert all(c.status == "failed" for c in sweep.row("no_A").cells)


# ── One metric per reading ────────────────────────────────────────────────────
# A family is read on its lead metric alone. A configuration where another
# metric of the family stepped is kept apart, never counted, sized or pointed
# as a step of the lead.

def _mixed():
    # The baseline stepped in mean event time only, no_ECAL in wall time only,
    # no_HCAL in neither.
    return scope_sweep(_group([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED),
        _v("baseline", "median_time_s", +0.005),
        _v("baseline", "trimmed_mean_time_s", +0.006),
        _v("baseline", "wall_time_s", +0.020),
        _v("no_ECAL", "mean_time_s", +0.010),
        _v("no_ECAL", "median_time_s", +0.002),
        _v("no_ECAL", "trimmed_mean_time_s", +0.003),
        _v("no_ECAL", "wall_time_s", +0.120, Severity.CONFIRMED),
        *_timing("no_HCAL", +0.005, +0.001, +0.002, +0.004),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])


def test_a_configuration_that_stepped_in_another_metric_is_not_a_step_of_the_lead():
    reading = _mixed().reading("time")
    assert reading.lead == "mean_time_s"
    assert reading.stepped == ("baseline",)
    assert (reading.judged, reading.up, reading.down) == (3, 1, 0)
    assert reading.also == (("wall_time_s", ("no_ECAL",)),)
    # In the lead metric no_ECAL is without the step, which is what it measured.
    assert set(reading.absent) == {"no_ECAL", "no_HCAL"}
    assert reading.unconfirmed == ()
    assert [label for label, _s in reading.shapes] == ["baseline"]
    assert dict(reading.shapes)["baseline"].lead == "mean_time_s"


def test_a_lead_metric_nobody_judged_keeps_the_row_out_of_the_lead_counts():
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED),
        _v("no_X", "mean_time_s", None, Severity.UNKNOWN,
           unjudged=Unjudged.INSUFFICIENT_HISTORY),
        _v("no_X", "wall_time_s", +0.090, Severity.CONFIRMED),
        _v("no_Y", "mean_time_s", +0.002),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("time")
    assert reading.stepped == ("baseline",)
    assert reading.judged == 2
    assert dict(reading.unjudged) == {"no_X": "insufficient_history"}
    assert reading.also == (("wall_time_s", ("no_X",)),)
    assert reading.absent == ("no_Y",)


def test_directions_are_the_lead_metrics_own():
    # The baseline's events got slower while its job got faster (a quicker
    # initialisation); no_B's wall time fell with its events unmoved.
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED),
        _v("baseline", "wall_time_s", -0.060, Severity.CONFIRMED),
        _v("no_A", "mean_time_s", +0.090, Severity.CONFIRMED),
        _v("no_A", "wall_time_s", +0.080, Severity.CONFIRMED),
        _v("no_B", "mean_time_s", +0.005),
        _v("no_B", "wall_time_s", -0.090, Severity.CONFIRMED),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("time")
    assert (reading.up, reading.down) == (2, 0)
    assert reading.opposite == ()
    assert reading.stepped == ("baseline", "no_A")
    assert reading.also == (("wall_time_s", ("no_B",)),)


def test_metrics_stepping_together_are_counted_once_under_the_lead():
    sweep = scope_sweep(_group([
        *_timing("baseline", +0.100, +0.004, +0.005, +0.095, stepped=True),
        *_timing("no_A", +0.080, +0.003, +0.002, +0.078, stepped=True),
        *_timing("no_B", +0.002, +0.001, +0.001, +0.003),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("time")
    assert reading.stepped == ("baseline", "no_A")
    assert reading.judged == 3
    assert reading.also == ()
    assert reading.absent == ("no_B",)


def test_region_movements_ride_on_the_row_that_stepped_in_time():
    regions = (RegionDelta("HCAL", 0.31, 0.46, 0.15), RegionDelta("ECAL", 0.12, 0.121, 0.001))
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED, region_deltas=regions),
        _v("no_A", "mean_time_s", +0.002, region_deltas=regions),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert sweep.row("baseline").regions == regions
    # A configuration that did not step carries no step to decompose.
    assert sweep.row("no_A").regions == ()


def test_a_confirmed_step_of_unknown_size_is_still_a_step():
    # A non-finite change reaches the sweep as no percentage at all: the row
    # stepped, and nothing is said about how far or which way.
    sweep = scope_sweep(_group([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED),
        _v("no_A", "mean_time_s", float("inf"), Severity.CONFIRMED),
        _v("no_B", "mean_time_s", +0.002),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    assert sweep.row("no_A").cell("mean_time_s").pct is None
    reading = sweep.reading("time")
    assert set(reading.stepped) == {"baseline", "no_A"}
    assert (reading.judged, reading.up, reading.down) == (3, 1, 0)
    assert reading.unjudged == ()
    assert reading.absent == ("no_B",)


def test_a_family_only_settling_is_read_on_the_metric_that_is_settling():
    sweep = scope_sweep(_group([
        _v("baseline", "wall_time_s", -0.01, reanchor_run_date="2026-09-10"),
        _v("no_A", "wall_time_s", -0.02, reanchor_run_date="2026-09-10"),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    reading = sweep.reading("time")
    assert reading.lead == "wall_time_s"
    assert dict(reading.excluded) == {"baseline": SETTLING, "no_A": SETTLING}


# ── Steps an earlier night confirmed ──────────────────────────────────────────

def _settled(label, metric, pct, *, base=2800.0, onset="2026-09-24", accepted="2026-09-23", **kw):
    """A series judged flat tonight, settling after a step of *pct* confirmed
    the night before."""
    level = base * (1 + pct)
    return _v(
        label, metric, 0.001, value=level, baseline=level,
        reanchor_run_date=onset,
        accepted_step=AcceptedStep(
            direction=Direction.UP if pct > 0 else Direction.DOWN,
            value=level, baseline_median=base, pct_change=pct,
            first_confirmed_run_id="2026-09-24", onset_run_id=onset,
            onset_run_date=onset, last_accepted_run_id=accepted,
            last_accepted_run_date=accepted,
        ), **kw,
    )


def test_a_step_an_earlier_night_confirmed_is_a_step_of_its_own_window():
    sweep = scope_sweep(_group([
        _settled("baseline", "peak_vmem_mb", -0.40),
        _settled("no_A", "peak_vmem_mb", -0.40, onset="2026-09-10", accepted="2026-09-09"),
    ]), base_release=_WINDOW[0], onset_release=_WINDOW[1])
    cell = sweep.row("baseline").cell("peak_vmem_mb")
    # The move shown is the step's, not tonight's fraction of a percent.
    assert (cell.status, cell.confirmed_on, cell.direction) == (STEPPED, "2026-09-24", "DOWN")
    assert cell.pct == pytest.approx(-0.40)
    assert cell.delta == pytest.approx(-1120.0)
    # One that entered in another window says nothing about this one.
    other = sweep.row("no_A").cell("peak_vmem_mb")
    assert (other.status, other.confirmed_on) == (SETTLING, "")


def _down(label, pct, *, base=2800.0, **kw):
    return _v(label, "peak_vmem_mb", pct, Severity.CONFIRMED,
              value=base * (1 + pct), baseline=base, **kw)


def _flat(label, **kw):
    return _v(label, "peak_vmem_mb", 0.0, value=2800.0, baseline=2800.0, **kw)


def _elsewhere(*verdicts, detector="SiD", platform=_PLAT):
    """The scopes that took the same step as ILD's 30% decrease, when *detector*
    measured *verdicts*."""
    subject = _down("baseline", -0.30)
    other = dataclasses.replace(
        _group([dataclasses.replace(v, platform=platform) for v in verdicts], detector=detector),
        platform=platform,
    )
    report = NightlyReport(generated_at="", groups=[_group([subject]), other])
    return {scope[0]: len(steps) for scope, steps in same_step_elsewhere(report, subject).items()}


def test_the_same_step_is_found_whichever_night_confirmed_it():
    assert _elsewhere(_down("baseline", -0.31), _down("no_A", -0.29)) == {"SiD": 2}
    assert _elsewhere(_settled("baseline", "peak_vmem_mb", -0.31)) == {"SiD": 1}
    # The same number of megabytes off a much larger job is the same step.
    assert _elsewhere(_down("baseline", -0.084, base=10000.0)) == {"SiD": 1}


@pytest.mark.parametrize("verdicts", [
    [_down("baseline", +0.30)],
    [_down("baseline", -0.05)],
    [_down("baseline", -0.90)],
    [_settled("baseline", "peak_vmem_mb", -0.30, onset="2026-09-20", accepted="2026-09-19")],
    [_flat("baseline"), _down("no_A", -0.30)],
    [_v("baseline", "wall_time_s", -0.30, Severity.CONFIRMED, value=1960.0, baseline=2800.0)],
], ids=["other-direction", "much-smaller", "much-larger", "other-window",
        "one-of-two-configurations", "other-metric"])
def test_a_different_movement_is_not_the_same_step(verdicts):
    assert _elsewhere(*verdicts) == {}


def test_another_platforms_step_is_not_compared():
    assert _elsewhere(_down("baseline", -0.30), platform="x86_64-el9-gcc16-dbg") == {}
