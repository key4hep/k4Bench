"""Unit tests for :mod:`k4bench.blame.summary` — the evidence summary both blame
prompts open with.

Snapshot-style: each test renders one section from a 2026-09-25 shape and pins
the sentences a model has to be able to read off it — which configurations
stepped and which did not, whether the typical event followed, which long events
carried a mean, and what a candidate changed in the detectors it reaches.
"""

from __future__ import annotations

import dataclasses

from k4bench.blame.evidence import HistoryPoint, MetricHistory
from k4bench.blame.prompt import WEIGHING_RULE
from k4bench.blame.geometry import DetectorTouch, FileChange
from k4bench.blame.summary import (
    event_record_line,
    family_reading_lines,
    file_change_phrase,
    history_summary,
    component_summary_lines,
    region_summary_lines,
    scope_evidence_lines,
    scope_line,
    sweep_table_lines,
    touch_lines,
)
from k4bench.blame.sweep import scope_sweep, time_shape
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
    RegionDelta,
    RunGroupReport,
    Severity,
    Unjudged,
)

_PLAT = "x86_64-el9-gcc16-opt"


def _v(label, metric, pct, severity=Severity.OK, **kw):
    confirmed = severity is Severity.CONFIRMED
    return MetricVerdict(
        detector=kw.pop("detector", "ILD_FCCee_v02"), platform=_PLAT,
        sample="single_e-_10GeV", label=label,
        metric_family="memory" if "mb" in metric else "time", metric=metric,
        sub_detector=None, run_id="2026-09-25", run_date="2026-09-24",
        value=None if pct is None else 1.0 + pct, baseline_median=1.0,
        baseline_mad=0.01, pct_change=pct, z_score=5.0, severity=severity,
        direction=(Direction.UP if pct > 0 else Direction.DOWN) if confirmed else Direction.NONE,
        reason="", onset_run_id="2026-09-24" if confirmed else None,
        onset_run_date="2026-09-24" if confirmed else None,
        last_accepted_run_id="2026-09-23" if confirmed else None,
        last_accepted_run_date="2026-09-23" if confirmed else None, **kw,
    )


def _timing(label, mean, median, trimmed, wall, stepped=False, **kw):
    s = Severity.CONFIRMED if stepped else Severity.OK
    return [
        _v(label, "mean_time_s", mean, s, **kw),
        _v(label, "median_time_s", median),
        _v(label, "trimmed_mean_time_s", trimmed),
        _v(label, "wall_time_s", wall, s),
    ]


_PROFILE = EventProfile(
    base=EventSample(
        nights=1, n_events=999, mean=0.5277, median=0.4302, stepping_mean=0.5248,
        mean_without_longest=0.4927,
        longest=(LongEvent(37, 35.53, "SET", 30.08), LongEvent(240, 3.71, "TPC", 1.79)),
    ),
    onset=EventSample(
        nights=2, n_events=999, mean=0.4939, median=0.4279, stepping_mean=0.4909,
        mean_without_longest=0.4855,
        longest=(LongEvent(949, 8.81, "unattributed", 5.31), LongEvent(240, 3.80, "TPC", 1.89)),
    ),
    matched=(
        MatchedEvent(37, 35.53, 0.38), MatchedEvent(949, 3.14, 8.81),
        MatchedEvent(240, 3.71, 3.80),
    ),
)


def _sweep(verdicts, **kw):
    return scope_sweep(RunGroupReport(
        detector=kw.pop("detector", "ILD_FCCee_v02"), platform=_PLAT,
        sample="single_e-_10GeV", k4h_release="key4hep-2026-09-24",
        run_date="2026-09-25", run_id="2026-09-25", verdicts=list(verdicts),
        reliable=kw.pop("reliable", True),
    ), base_release="2026-09-23", onset_release="2026-09-24")


def _ild_v02():
    return _sweep([
        *_timing("baseline", -0.072, -0.012, -0.013, -0.071, stepped=True,
                 event_profile=_PROFILE),
        *_timing("no_TPC", +0.108, -0.007, -0.005, +0.100, stepped=True),
        *_timing("no_LumiCal", -0.090, -0.011, -0.010, -0.085, stepped=True),
        *_timing("no_Vertex", -0.018, -0.012, -0.016, -0.017),
        _v("baseline", "peak_vmem_mb", 0.001),
    ])


def test_the_table_lists_every_configuration_baseline_first_with_its_status():
    lines = sweep_table_lines(_ild_v02())
    assert lines[0].startswith("  All 4 configurations of ILD_FCCee_v02 · single_e-_10GeV")
    header, first = lines[1], lines[2]
    assert header.split() == [
        "configuration", "mean", "median", "trimmed", "wall", "|", "VmPeak", "anonRSS",
    ]
    assert first.split()[:5] == ["baseline", "-7.2%S", "-1.2%·", "-1.3%·", "-7.1%S"]
    # Then the largest move.
    assert lines[3].split()[0] == "no_TPC"


def test_a_long_sweep_keeps_the_pattern_and_summarises_the_quiet_remainder():
    sweep = _sweep([
        *_timing("baseline", -0.072, -0.012, -0.013, -0.071, stepped=True),
        *_timing("no_TPC", +0.108, -0.007, -0.005, +0.100, stepped=True),
        *(v for i in range(8) for v in _timing(f"no_Q{i}", 0.001 * i, 0.0, 0.0, 0.0)),
    ])
    lines = sweep_table_lines(sweep, max_rows=4)
    labels = [line.split()[0] for line in lines[2:-1]]
    assert labels[:2] == ["baseline", "no_TPC"]
    assert len(labels) == 4
    assert lines[-1].strip().startswith("… 6 further configuration(s), none stepped")


def test_row_ids_ride_on_the_cells_they_score():
    sweep = _ild_v02()
    row = sweep.row("no_TPC")
    tagged = dataclasses.replace(sweep, rows=tuple(
        dataclasses.replace(r, cells=tuple(
            dataclasses.replace(c, fact_id="r7") if r is row and c.metric == "mean_time_s" else c
            for c in r.cells
        ))
        for r in sweep.rows
    ))
    assert "+10.8%S[r7]" in "\n".join(sweep_table_lines(tagged))


def test_the_reading_states_the_pattern_the_table_holds():
    lines = family_reading_lines(_ild_v02(), "time")
    assert lines == [
        "  - time: mean event time stepped on 3 of 4 (2 down, 1 up; baseline -7.2%) "
        "— 3 carried by a few long events (median and trimmed mean moved under a "
        "third as far), e.g. baseline (mean -7.2%; median -1.2%, trimmed mean -1.3%).",
        "  - Against the direction of the rest: no_TPC.",
        "  - Without the step in mean event time — moved less than a third of the "
        "stepped configurations' median move (9.0%): no_Vertex.",
    ]
    # Each configuration's own move is in the table beside it, not repeated here.
    assert "-1.8%" not in "\n".join(lines)
    assert "no_Vertex" in "\n".join(sweep_table_lines(_ild_v02()))


def test_isolated_opposite_configurations_are_said_to_be_that():
    sweep = _sweep([
        *_timing("baseline", +0.016, -0.008, +0.011, +0.012),
        *_timing("no_HcalEndcap", -0.112, -0.013, -0.002, -0.107, stepped=True),
        *_timing("no_CompSol", +0.111, +0.009, +0.016, +0.107, stepped=True),
        *(v for i in range(10) for v in _timing(f"no_X{i}", 0.01, 0.0, 0.0, 0.0)),
    ], detector="ILD_FCCee_v01")
    text = "\n".join(family_reading_lines(sweep, "time"))
    assert (
        "mean event time stepped on 2 of 13 (1 down, 1 up; baseline +1.6%, not "
        "stepped), isolated configurations on a flat baseline"
    ) in text
    assert "They stepped in opposite directions." in text


def test_an_event_moving_with_a_typical_step_is_not_one_that_changed():
    # k4geo#607 on 2026-06-25 slowed every ALLEGRO event by about 12%: an event
    # going 6.0 s -> 7.1 s moved with the typical event, one going 4.6 s -> 6.3 s
    # moved well beyond it.
    profile = EventProfile(
        base=EventSample(nights=1, n_events=99, mean=3.35, median=3.40,
                         longest=(LongEvent(57, 6.0),)),
        onset=EventSample(nights=1, n_events=99, mean=3.70, median=3.80,
                          longest=(LongEvent(57, 7.1),)),
        matched=(MatchedEvent(57, 6.0, 7.1), MatchedEvent(65, 4.6, 6.3)),
    )
    sweep = _sweep([
        _v("baseline", "mean_time_s", 0.105, Severity.CONFIRMED, event_profile=profile),
        _v("baseline", "median_time_s", 0.117),
        _v("baseline", "trimmed_mean_time_s", 0.110),
    ])
    line = event_record_line("baseline", time_shape(sweep.row("baseline")), matched=True)
    assert (
        "event 65 went 4.6 s → 6.3 s, while event 57 (6.0 s → 7.1 s) moved with "
        "the typical event"
    ) in line


def test_the_event_records_name_the_long_event_and_what_the_mean_does_without_it():
    shape = time_shape(_ild_v02().row("baseline"))
    line = event_record_line("baseline", shape, matched=True)
    assert line == (
        "baseline: longest event 35.5 s (event 37, 30.1 s of it in SET) at the base, "
        "8.8 s (event 949, 5.3 s of it in unattributed) at the onset; the same "
        "event numbers at both ends: event 37 went 35.5 s → 0.4 s, event 949 went "
        "3.1 s → 8.8 s, while event 240 (3.7 s → 3.8 s) moved with the typical "
        "event; the mean moved -6.4%, -1.5% without each end's longest event, the "
        "median -0.5%; Geant4 stepping carries 100% of the mean's move."
    )


def test_one_line_per_scope_never_calls_an_unread_or_watched_scope_flat():
    unread = _sweep([_v("baseline", "mean_time_s", 0.2)], reliable=False)
    assert scope_line(unread).endswith(
        "no reading — tonight's run failed the host reliability check, so nothing "
        "was judged; unknown, not flat."
    )
    watched = _sweep([
        _v("baseline", "mean_time_s", 0.072),
        _v("no_VertexBarrelSupports", "mean_time_s", 0.267, Severity.WATCH),
        _v("no_A", "mean_time_s", None, Severity.UNKNOWN),
    ], detector="SiD")
    line = scope_line(watched)
    assert "no time step (mean event time +7.2% to +26.7% on 2 configurations" in line
    assert "; 1 not judged;" in line
    assert "1 moved past the gates once without confirming — no_VertexBarrelSupports +26.7%" in line
    assert "memory not judged" in line


def test_the_history_summary_names_the_machines_and_what_switching_them_does():
    host01, host03 = HostFact("fcc-ironic-01", 64), HostFact("fcc-ironic-03", 64)

    def point(release, value, levels, severity="OK"):
        return HistoryPoint(
            release=release, value=value, n_runs=len(levels), n_judged=len(levels),
            severity=severity, hosts=tuple(h for h, _ in levels),
            host_levels=tuple(HostLevel(h, v) for h, v in levels),
        )

    history = MetricHistory(
        points=(
            point("2026-09-21", 6620.0, [(host01, 6620.0), (host03, 6620.6)]),
            point("2026-09-23", 6621.0, [(host01, 6621.0)]),
            point("2026-09-24", 5850.0, [(host01, 5851.0), (host03, 5849.0)], "CONFIRMED"),
        ),
        baseline_median=6620.0, baseline_mad=0.5,
        base_release="2026-09-23", onset_release="2026-09-24",
    )
    lines = history_summary(history, "peak_vmem_mb")
    assert lines[0].startswith(
        "History of baseline's VmPeak: this series normally varies by ±0.0076%"
    )
    assert lines[1:] == [
        "fcc-ironic-01 (64 cores) measured both the release before the onset and "
        "the onset release, and moved with the step: switching machines does not "
        "explain it.",
        "Each machine's own level (release before the onset → onset release; "
        "baseline 6620): fcc-ironic-01 6621 → 5851; fcc-ironic-03 5849 (not in "
        "the release before).",
        "Machines measuring the same release differed by up to 0.03% on this "
        "series (2 release(s) measured on several machines).",
    ]


def test_a_switched_include_is_paired_by_its_versioned_name():
    change = FileChange(
        path="FCCee/ILD_FCCee/compact/ILD_FCCee_v02/ILD_FCCee_v02.xml",
        includes_added=(
            "../ILD_common_FCCee/materials.xml",
            "../../../CLD/compact/CLD_o2_v09/Vertex_o4_v08_smallBP.xml",
        ),
        includes_removed=("../../../CLD/compact/CLD_o2_v07/Vertex_o4_v07_smallBP.xml",),
    )
    assert file_change_phrase(change) == (
        "ILD_FCCee_v02.xml: include switched "
        "../../../CLD/compact/CLD_o2_v07/Vertex_o4_v07_smallBP.xml → "
        "../../../CLD/compact/CLD_o2_v09/Vertex_o4_v08_smallBP.xml; include added "
        "../ILD_common_FCCee/materials.xml"
    )


def test_the_geometry_map_leads_with_this_run_and_says_what_each_detector_measured():
    same = ("ILD_FCCee_v01",)
    touches = (
        DetectorTouch(
            detector="ILD_FCCee_v01",
            geometry_path="FCCee/ILD_FCCee/compact/ILD_FCCee_v01/ILD_FCCee_v01.xml",
            own_dir="FCCee/ILD_FCCee/compact/ILD_FCCee_v01/",
            own_files=("FCCee/ILD_FCCee/compact/ILD_FCCee_v01/ILD_FCCee_v01.xml",),
            changes=(FileChange(path="ILD_FCCee_v01.xml", includes_added=("m.xml",)),),
            same_as=("ILD_FCCee_v02",),
        ),
        DetectorTouch(
            detector="ILD_FCCee_v02",
            geometry_path="FCCee/ILD_FCCee/compact/ILD_FCCee_v02/ILD_FCCee_v02.xml",
            own_dir="FCCee/ILD_FCCee/compact/ILD_FCCee_v02/",
            own_files=("FCCee/ILD_FCCee/compact/ILD_FCCee_v02/ILD_FCCee_v02.xml",),
            changes=(FileChange(path="ILD_FCCee_v02.xml", includes_added=("m.xml",)),),
            same_as=same,
        ),
        DetectorTouch(
            detector="CLD_o3_v01", geometry_path="FCCee/CLD/compact/CLD_o3_v01/CLD_o3_v01.xml",
            own_dir="FCCee/CLD/compact/CLD_o3_v01/",
            tree_files=("FCCee/CLD/compact/CLD_o2_v09/Vertex_o4_v08_smallBP.xml",),
        ),
    )
    v01 = _sweep([
        *_timing("baseline", +0.016, -0.008, +0.011, +0.012),
        *_timing("no_CompSol", +0.111, +0.009, +0.016, +0.107, stepped=True),
    ], detector="ILD_FCCee_v01")
    text = "\n".join(touch_lines(
        touches, {"ILD_FCCee_v01": [v01]}, this_detector="ILD_FCCee_v02",
    ))
    lines = text.splitlines()
    assert lines[1].startswith("    - ILD_FCCee_v02 — this run: its compact directory")
    assert "The same change as ILD_FCCee_v01." in lines[1]
    assert "this window: none of its runs measured this window." in lines[2]
    v01_line = lines.index(next(line for line in lines if line.startswith("    - ILD_FCCee_v01:")))
    assert "mean event time stepped on 1 of 2" in lines[v01_line + 1]
    assert (
        "    - CLD_o3_v01: nothing in its compact directory; 1 file(s) elsewhere "
        "under FCCee/CLD/ (compact/CLD_o2_v09/Vertex_o4_v08_smallBP.xml), which it "
        "loads only if its compact files include them."
    ) in lines
    # A scope the prompt reads in full elsewhere is pointed to, not repeated.
    pointed = touch_lines(
        touches, {"ILD_FCCee_v01": [v01]}, this_detector="ILD_FCCee_v02",
        described={v01.scope: "under judgement as [S1]"},
    )
    assert (
        "        this window, single_e-_10GeV (Single e⁻ · 10 GeV): under judgement as [S1]."
    ) in pointed
    assert not any("stepped on" in line for line in pointed)


def test_the_reading_leads_with_the_metric_the_baseline_stepped_in():
    # k4geo#607's ALLEGRO_o1_v03 single_e- baseline: wall time confirmed +10.1%
    # while its mean event time moved +6.2% without confirming, and one other
    # configuration confirmed in mean event time.
    sweep = _sweep([
        _v("baseline", "wall_time_s", 0.101, Severity.CONFIRMED),
        _v("baseline", "mean_time_s", 0.062),
        _v("no_SiWrB", "mean_time_s", 0.121, Severity.CONFIRMED),
        _v("no_SiWrB", "wall_time_s", 0.030),
    ])
    lines = family_reading_lines(sweep, "time")
    assert lines[:2] == [
        "  - time: wall time stepped on 1 of 2 (1 up; baseline +10.1%); mean event "
        "time independently stepped on 1 more where wall time did not.",
        "  - mean event time stepped where wall time did not: no_SiWrB.",
    ]


def _mixed():
    # The baseline stepped in mean event time only, no_ECAL in wall time only,
    # no_HCAL in neither.
    return _sweep([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED),
        _v("baseline", "median_time_s", +0.005),
        _v("baseline", "trimmed_mean_time_s", +0.006),
        _v("baseline", "wall_time_s", +0.020),
        _v("no_ECAL", "mean_time_s", +0.010),
        _v("no_ECAL", "median_time_s", +0.002),
        _v("no_ECAL", "trimmed_mean_time_s", +0.003),
        _v("no_ECAL", "wall_time_s", +0.120, Severity.CONFIRMED),
        *_timing("no_HCAL", +0.005, +0.001, +0.002, +0.004),
    ])


def test_a_step_in_one_metric_is_never_reported_as_a_step_in_another():
    sweep = _mixed()
    lines = family_reading_lines(sweep, "time")
    assert lines == [
        "  - time: mean event time stepped on 1 of 3 (1 up; baseline +10.0%) — 1 "
        "carried by a few long events (median and trimmed mean moved under a third "
        "as far), e.g. baseline (mean +10.0%; median +0.5%, trimmed mean +0.6%); "
        "wall time independently stepped on 1 more where mean event time did not.",
        "  - wall time stepped where mean event time did not: no_ECAL.",
        "  - Without the step in mean event time — moved less than a third of the "
        "stepped configurations' median move (10.0%): no_ECAL, no_HCAL.",
    ]
    # The scope line is the same clause.
    assert scope_line(sweep).endswith(lines[0].removeprefix("  - time: ")[:-1] + "; memory not judged.")


def test_a_row_whose_lead_metric_was_not_judged_says_so_beside_its_other_step():
    sweep = _sweep([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED),
        _v("no_X", "mean_time_s", None, Severity.UNKNOWN,
           unjudged=Unjudged.INSUFFICIENT_HISTORY),
        _v("no_X", "wall_time_s", +0.090, Severity.CONFIRMED),
    ])
    lines = family_reading_lines(sweep, "time")
    assert lines[0].startswith(
        "  - time: mean event time stepped on 1 of 1 (1 up; baseline +10.0%; 1 not "
        "judged (insufficient_history)); wall time independently stepped on 1 more"
    )
    assert "  - wall time stepped where mean event time did not: no_X." in lines


def test_memory_is_not_claimed_to_be_machine_independent():
    # What memory depends on is a weighing rule, stated once in the system
    # prompt; the summary states measurements.
    sweep = _sweep([
        _v("baseline", "peak_vmem_mb", -0.117, Severity.CONFIRMED),
        _v("no_A", "peak_vmem_mb", -0.110, Severity.CONFIRMED),
    ])
    assert family_reading_lines(sweep, "memory") == [
        "  - memory: VmPeak stepped on 2 of 2 (2 down; baseline -11.7%).",
    ]
    assert "read from the measured host evidence, not assumed" in WEIGHING_RULE
    assert "does not depend on which machine" not in WEIGHING_RULE


def test_a_family_settling_or_stepped_elsewhere_is_judged_not_unjudged():
    sweep = _sweep([
        _v("baseline", "mean_time_s", -0.010, reanchor_run_date="2026-09-10"),
        _v("no_A", "mean_time_s", -0.012, reanchor_run_date="2026-09-10"),
        dataclasses.replace(
            _v("no_B", "mean_time_s", -0.080, Severity.CONFIRMED),
            onset_run_date="2026-09-10", last_accepted_run_date="2026-09-08",
        ),
        _v("no_C", "mean_time_s", None, Severity.UNKNOWN,
           unjudged=Unjudged.INSUFFICIENT_HISTORY),
        _v("baseline", "peak_vmem_mb", -0.117, Severity.CONFIRMED),
    ])
    lines = scope_evidence_lines(sweep)
    assert (
        "  - time: no time comparison in this window (1 not judged "
        "(insufficient_history), 2 settling after a step of its own, 1 stepped in "
        "another window)."
    ) in lines
    assert not any("time: not judged" in line for line in lines)
    assert "time not judged" not in scope_line(sweep)


def _accepted(label, pct, night="2026-09-24"):
    return _v(
        label, "peak_vmem_mb", 0.001, reanchor_run_date="2026-09-24",
        accepted_step=AcceptedStep(
            direction=Direction.DOWN, value=1690.0, baseline_median=2803.0, pct_change=pct,
            first_confirmed_run_id=night, onset_run_id="2026-09-24",
            onset_run_date="2026-09-24", last_accepted_run_id="2026-09-23",
            last_accepted_run_date="2026-09-23",
        ),
    )


def test_a_step_confirmed_on_an_earlier_night_is_reported_with_its_size_and_night():
    line = scope_line(_sweep([_accepted("baseline", -0.397), _accepted("no_A", -0.395)]))
    assert (
        "VmPeak stepped on 2 of 2 (2 down; baseline -39.7%; "
        "already confirmed on 2026-09-24)"
    ) in line
    assert "settling" not in line
    mixed = _sweep([
        _accepted("baseline", -0.397),
        _v("no_A", "peak_vmem_mb", -0.395, Severity.CONFIRMED),
    ])
    assert "1 of them already confirmed on 2026-09-24" in scope_line(mixed)
    spread = _sweep([
        _accepted("baseline", -0.397), _accepted("no_A", -0.395, night="2026-09-25"),
    ])
    assert "already confirmed between 2026-09-24 and 2026-09-25" in scope_line(spread)
    table = "\n".join(sweep_table_lines(mixed))
    assert "-39.7%s" in table and "-39.5%S" in table


# ── Region movements in the summary ───────────────────────────────────────────

_REGIONS = (
    RegionDelta("HCAL", 0.31, 0.452, 0.142),
    RegionDelta("ECAL", 0.12, 0.126, 0.006),
    RegionDelta("tracker", 0.05, 0.049, -0.001),
    RegionDelta("muon", 0.02, 0.0205, 0.0005),
)


def test_the_summary_carries_the_largest_region_movements_of_each_timing_step():
    sweep = _sweep([
        _v("no_A", "mean_time_s", +0.110, Severity.CONFIRMED, region_deltas=_REGIONS),
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED,
           region_deltas=_REGIONS[:2] + (RegionDelta("LumiCal", None, 0.004, 0.004),)),
        _v("no_B", "mean_time_s", +0.001),
    ])
    assert region_summary_lines(sweep) == [
        "  - Largest typical-event region movements (per-event medians, s/event, "
        "base → onset):",
        "      baseline: HCAL +0.142; ECAL +0.006; LumiCal newly present (0.004).",
        "      no_A: HCAL +0.142; ECAL +0.006; tracker -0.001.",
    ]
    # Medians do not add up, so no region is given a share of the step.
    assert "%" not in "\n".join(region_summary_lines(sweep))
    assert region_summary_lines(sweep)[1] in scope_evidence_lines(sweep)


def test_the_summary_names_the_largest_component_movements_of_a_reco_job():
    moved = (
        ComponentDelta("SimulateSiPMwithEdep", 3.885, 1.526, -2.359,
                       package="k4reccalorimeter", instructions_change=-0.659),
        ComponentDelta("TopoClusterGrower", 2.1, 2.08, -0.02, instructions_change=0.0),
        ComponentDelta("NewAlg", None, 0.01, 0.01),
        ComponentDelta("Reader", 0.5, 0.501, 0.001),
    )
    sweep = _sweep([
        _v("variant_x", "mean_time_s", -0.120, Severity.CONFIRMED, component_deltas=moved[1:]),
        _v("baseline", "mean_time_s", -0.150, Severity.CONFIRMED, component_deltas=moved),
        dataclasses.replace(
            _v("baseline", "seconds_per_event", -0.6, Severity.CONFIRMED,
               component_deltas=moved[:1]),
            sub_detector="SimulateSiPMwithEdep",
        ),
    ])
    assert component_summary_lines(sweep) == [
        "  - Largest component movements (own cost of each algorithm or service, "
        "base → onset, the package it is defined in bracketed):",
        "      baseline, mean event time: SimulateSiPMwithEdep [k4reccalorimeter] -2.36, "
        "instructions -65.9%; TopoClusterGrower -0.02, instructions +0.0%; "
        "NewAlg newly run (0.01).",
        "      variant_x, mean event time: TopoClusterGrower -0.02, instructions +0.0%; "
        "NewAlg newly run (0.01); Reader +0.001.",
    ]
    assert component_summary_lines(sweep)[1] in scope_evidence_lines(sweep)
    # A simulated detector is not taken apart by component.
    assert component_summary_lines(_sweep([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED, region_deltas=_REGIONS),
    ])) == []


def test_a_component_that_stepped_alone_still_reaches_the_summary():
    # The job's event time held, so no job verdict carries a breakdown; the
    # algorithm that stepped on its own is what the summary must still name.
    def stepped(component, pct, delta):
        return dataclasses.replace(
            _v("baseline", "seconds_per_event", pct, Severity.CONFIRMED,
               component_deltas=(ComponentDelta(component, 0.1, 0.1 + delta, delta),)),
            sub_detector=component,
        )

    sweep = _sweep([
        _v("baseline", "mean_time_s", +0.004),
        stepped("LumiCalReco", +0.40, 0.04),
        stepped("MyConformalTracking", +0.20, 0.45),
    ])
    (row,) = sweep.rows
    assert row.components_metric == "seconds_per_event"
    assert [d.component for d in row.components] == ["MyConformalTracking", "LumiCalReco"]
    assert component_summary_lines(sweep)[1] == (
        "      baseline, own time per event of the components that stepped while the "
        "job's own metrics did not: MyConformalTracking +0.45; LumiCalReco +0.04."
    )


def test_each_shape_in_the_scope_line_carries_its_own_example():
    # The baseline carries the long-event example, and the one configuration
    # the typical event partly followed carries its own numbers.
    sweep = _sweep([
        *_timing("baseline", -0.072, -0.012, -0.013, -0.071, stepped=True),
        *_timing("no_TPC", +0.108, -0.007, -0.005, +0.100, stepped=True),
        *_timing("no_Shell3", -0.073, -0.032, -0.026, -0.070, stepped=True),
        *_timing("no_Q", +0.001, +0.001, +0.001, +0.001),
    ])
    assert (
        "— 2 carried by a few long events (median and trimmed mean moved under a "
        "third as far), e.g. baseline (mean -7.2%; median -1.2%, trimmed mean "
        "-1.3%); 1 partly in the typical event, e.g. no_Shell3 (mean -7.3%; median "
        "-3.2%, trimmed mean -2.6%);"
    ) in scope_line(sweep)
    # The detailed reading lists a shape's configurations only where the clause
    # has not already named them all.
    assert (
        "  - By shape: carried by a few long events (median and trimmed mean moved "
        "under a third as far) — no_TPC, baseline."
    ) in family_reading_lines(sweep, "time")


def test_region_movements_of_a_step_in_another_metric_are_kept_too():
    sweep = _sweep([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED),
        _v("no_ECAL", "mean_time_s", +0.010),
        _v("no_ECAL", "wall_time_s", +0.120, Severity.CONFIRMED, region_deltas=_REGIONS),
    ])
    assert region_summary_lines(sweep)[1:] == [
        "      no_ECAL: HCAL +0.142; ECAL +0.006; tracker -0.001.",
    ]


def test_without_region_timing_the_summary_says_nothing_about_regions():
    # Reports written before region timing reached verdicts, a memory-only
    # step, and an unread scope all leave it out rather than imply flat regions.
    old = _ild_v02()
    assert region_summary_lines(old) == []
    memory = _sweep([_v("baseline", "peak_vmem_mb", -0.117, Severity.CONFIRMED)])
    assert region_summary_lines(memory) == []
    unread = _sweep([
        _v("baseline", "mean_time_s", +0.100, Severity.CONFIRMED, region_deltas=_REGIONS),
    ], reliable=False)
    assert not any("region" in line for line in scope_evidence_lines(unread))


def test_a_step_of_unknown_size_is_counted_and_not_sized():
    sweep = _sweep([
        *_timing("baseline", +0.100, +0.090, +0.095, +0.098, stepped=True),
        _v("no_A", "mean_time_s", float("inf"), Severity.CONFIRMED),
    ])
    assert family_reading_lines(sweep, "time") == [
        "  - time: mean event time stepped on 2 of 2 (1 up, 1 of unknown size; "
        "baseline +10.0%) — 1 in the typical event, e.g. baseline (mean +10.0%; "
        "median +9.0%, trimmed mean +9.5%).",
        "  - By shape: unknown (median and trimmed mean not both judged) — no_A.",
    ]