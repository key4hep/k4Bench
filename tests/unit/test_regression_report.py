"""Unit tests for the nightly report assembly
(:mod:`k4bench.regression.report_builder`) over a synthetic local run tree."""

from __future__ import annotations

import dataclasses
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import pytest
import requests

import pandas as pd

from k4bench.artifacts import RECORDS, matching
from k4bench.layout import RECO, SIM, iter_run_dirs, run_path
from k4bench.regression import report_builder
from k4bench.regression.engine import BASELINE_WINDOW_RUNS
from k4bench.regression.lineage import DETECTOR_SUCCESSORS, PLATFORM_SUCCESSORS
from k4bench.regression.models import (
    UNREAD_FAILURE,
    Direction,
    MetricVerdict,
    NightlyReport,
    RunGroupReport,
    Severity,
    Unjudged,
)
from k4bench.regression.render import from_json, to_json
from k4bench.remote import IncompleteFetch
from k4bench.regression.catalog import (
    EVENT_METRICS,
    EVENT_REPORTED_ONLY_METRICS,
    RUN_METRICS,
    RUN_VALUE_METRICS,
)
from k4bench.regression.report_builder import (
    _failed_config_verdicts,
    _fetch_predecessor,
    _decomposition_window,
    _with_region_deltas,
    build_nightly_report_local,
    group_report_from_run_dirs,
    PredecessorRuns,
    predecessor_runs,
    report_covers_run,
    unjudged_value_verdicts,
)


def test_unjudged_value_verdicts_fills_only_missing_metrics():
    results = pd.DataFrame({
        "run_id": ["2026-01-12"], "label": ["baseline"],
        "wall_time_s": [100.2], "user_cpu_s": [90.0], "sys_cpu_s": [5.0],
        "peak_rss_mb": [1500.0],
    })
    out = unjudged_value_verdicts(
        suite=SIM, detector="DET", platform=_PLAT, sample="single_e",
        frames={"results": results, "events": None}, tonight="2026-01-12",
        already={("baseline", "wall_time_s", None)},  # already judged → skipped
    )
    by_metric = {v.metric: v for v in out}
    assert "wall_time_s" not in by_metric
    assert {"user_cpu_s", "peak_rss_mb"} <= set(by_metric)
    assert "cpu_efficiency" not in by_metric
    assert all(v.severity is Severity.UNKNOWN and v.value is not None for v in out)
    assert by_metric["user_cpu_s"].value == pytest.approx(90.0)
    assert by_metric["user_cpu_s"].unjudged is Unjudged.REPORTED_ONLY
    assert by_metric["peak_rss_mb"].unjudged is Unjudged.REPORTED_ONLY


def test_run_and_event_metrics_are_disjoint():
    """Every evaluated metric must belong to exactly one category. The engine
    walks both registries per group and the dashboard drill-down dispatches on
    ``metric in EVENT_METRICS``; an overlap would evaluate a metric twice and
    make that dispatch ambiguous."""
    assert not (set(RUN_METRICS) & set(EVENT_METRICS)), (
        "a metric appears in both RUN_METRICS and EVENT_METRICS: "
        f"{sorted(set(RUN_METRICS) & set(EVENT_METRICS))}"
    )


def test_cpu_efficiency_is_not_a_report_metric():
    assert "cpu_efficiency" not in RUN_METRICS
    assert "cpu_efficiency" not in RUN_VALUE_METRICS


_PLAT = "x86_64-almalinux9-gcc14.2.0-opt"
_STACK = "key4hep-2026-01-01"


def _write_event_timing(run_dir: Path, label: str, event_time_s: float) -> None:
    (run_dir / f"{label}_events.json").write_text(json.dumps({
        "event_numbers": [0, 1, 2],
        "event_times_s": [event_time_s] * 3,
        "event_rss_begin_mb": [1000.0] * 3,
        "event_rss_end_mb": [1024.0] * 3,
    }))


def _write_run(
    run_dir: Path,
    *,
    night: str,
    wall_time_s: float = 100.0,
    returncode: int = 0,
    labels: tuple[str, ...] = ("baseline",),
    contended: bool = False,
    sample: str = "single_e",
    platform: str = _PLAT,
    github_run_url: str | None = None,
    configured_labels: tuple[str, ...] | None = None,
    xml_path: str | None = None,
    event_time_s: float | None = None,
    result_overrides: dict[str, dict] | None = None,
    random_seed: int | None = 4242,
    release: str | None = None,
    cpu_model: str | None = None,
) -> Path:
    """One synthetic nightly run dir: run_info + per-config results + machine info.

    CPU efficiency is kept ≈0.98 so a run is *reliable* unless ``contended``
    (which drives the load-average hard criterion into FAIL).
    """
    run_dir.mkdir(parents=True)
    run_info = {
        "date": night,
        "platform": platform,
        # One release per night unless *release* says otherwise — the
        # production norm; nights sharing a release are covered by the
        # engine's own multi-night tests.
        "k4h_release": f"key4hep-{release or night}",
        "sample": sample,
        "github_run_url": github_run_url,
        "random_seed": random_seed,
    }
    if configured_labels is not None:
        run_info["configured_labels"] = list(configured_labels)
    if xml_path is not None:
        run_info["xml_path"] = xml_path
    (run_dir / "run_info.json").write_text(json.dumps(run_info))
    result_overrides = result_overrides or {}
    for label in labels:
        overrides = result_overrides.get(label, {})
        label_wall = float(overrides.get("wall_time_s", wall_time_s))
        label_returncode = int(overrides.get("returncode", returncode))
        user_cpu_s = float(overrides.get("user_cpu_s", label_wall * 0.98))
        sys_cpu_s = float(overrides.get("sys_cpu_s", 0.0))
        (run_dir / f"{label}_results.csv").write_text(
            "label,returncode,n_events,wall_time_s,peak_rss_mb,peak_vmem_mb,user_cpu_s,"
            "sys_cpu_s,events_per_sec\n"
            f"{label},{label_returncode},10,{label_wall},1024.0,2048.0,{user_cpu_s},"
            f"{sys_cpu_s},{10.0 / label_wall}\n"
        )
        label_event_time = overrides.get("event_time_s", event_time_s)
        if label_event_time is not None:
            _write_event_timing(run_dir, label, label_event_time)
    (run_dir / "machine_info.json").write_text(json.dumps({
        "hostname": "host-a",
        "cpu_physical_cores": 8,
        "cpu_logical_cores": 16,
        "load_avg_1m_start": 64.0 if contended else 0.5,
        "load_avg_1m_end":   64.0 if contended else 0.5,
        "ram_total_gb": 64.0,
        "ram_available_gb_start": 32.0,
        "ram_available_gb_end": 32.0,
        "swap_in_pages": 0,
        "swap_out_pages": 0,
        "thermal_throttle_events": 0,
        **({"cpu_model": cpu_model} if cpu_model else {}),
    }))
    return run_dir


def _nights(n: int, start: str = "2026-01-01") -> list[str]:
    d0 = date.fromisoformat(start)
    return [(d0 + timedelta(days=i)).isoformat() for i in range(n)]


def _make_history(
    sample_root: Path, walls: list[float], per_night: dict[int, dict] | None = None
) -> list[Path]:
    """One run dir per night under *sample_root*; ``per_night[i]`` overrides
    ``_write_run`` kwargs for night *i*."""
    per_night = per_night or {}
    dirs = []
    for i, (night, wall) in enumerate(zip(_nights(len(walls)), walls)):
        kwargs = per_night.get(i, {})
        dirs.append(_write_run(
            sample_root / night, night=night, wall_time_s=wall, **kwargs
        ))
    return dirs


def test_persisting_step_confirms_in_group_report(tmp_path):
    walls = [100.0, 100.4, 99.6, 100.2, 99.8, 100.3, 99.7, 100.1, 99.9, 100.0,
             120.0, 120.5]
    run_dirs = _make_history(tmp_path, walls)
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    confirmed = {(v.metric, v.severity, v.direction) for v in group.regressions}
    assert ("wall_time_s", Severity.CONFIRMED, Direction.UP) in confirmed
    # user_cpu_s tracks wall_time_s on these runs, so it is reported but never
    # judged — one measurement must not be counted as two flags.
    user_cpu = [v for v in group.verdicts if v.metric == "user_cpu_s"]
    assert user_cpu and all(v.severity is Severity.UNKNOWN for v in user_cpu)
    assert not any(v.metric == "user_cpu_s" for v in group.regressions)
    assert not any(v.metric == "cpu_efficiency" for v in group.verdicts)


def test_a_move_to_another_cpu_sets_the_level_instead_of_reporting_a_step(tmp_path):
    # Every timing steps when the benchmarks move to new hardware; tonight's
    # report must say the history moved, not that the software regressed.
    walls = [100.0, 100.4, 99.6, 100.2, 99.8, 100.3, 99.7, 100.1, 99.9, 100.0, 70.0]
    run_dirs = _make_history(tmp_path, walls, {
        i: {"cpu_model": "AMD EPYC 7302 16-Core Processor" if i < 10 else "AMD EPYC-Genoa Processor"}
        for i in range(len(walls))
    })
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert not group.regressions
    wall = next(v for v in group.verdicts if v.metric == "wall_time_s")
    assert wall.unjudged is Unjudged.MACHINE_CHANGE
    assert "AMD EPYC-Genoa Processor" in wall.reason


def test_group_report_carries_tonights_github_run_url(tmp_path):
    # The group's CI link must be tonight's own benchmarking run, not an
    # older night's — even though every night in the window has one.
    walls = [100.0, 100.4, 99.6]
    nights = _nights(len(walls))
    run_dirs = [
        _write_run(tmp_path / n, night=n, wall_time_s=w,
                   github_run_url=f"https://ci.example/runs/{n}")
        for n, w in zip(nights, walls)
    ]
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    assert group.github_run_url == f"https://ci.example/runs/{nights[-1]}"


def test_group_report_github_run_url_none_when_absent(tmp_path):
    walls = [100.0, 100.4, 99.6]
    run_dirs = _make_history(tmp_path, walls)
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    assert group.github_run_url is None


def test_unreliable_night_never_evaluated_nor_in_baseline(tmp_path):
    # A wildly contended night must neither flag itself nor poison the
    # baseline for the nights after it.
    walls = [100.0, 100.4, 99.6, 100.2, 99.8, 100.3, 99.7, 100.1, 99.9,
             500.0, 100.0, 100.2]
    run_dirs = _make_history(tmp_path, walls, {9: {"contended": True}})
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    flagged = [v for v in group.verdicts if v.flagged]
    assert flagged == []
    wall = [v for v in group.verdicts if v.metric == "wall_time_s"]
    assert wall and wall[0].severity is Severity.OK
    assert wall[0].baseline_median == pytest.approx(100.0, abs=0.5)


def test_unreliable_tonight_yields_note_and_unjudged_values(tmp_path):
    walls = [100.0] * 11 + [100.2]
    run_dirs = _make_history(tmp_path, walls, {11: {"contended": True}})
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert any("reliability" in note for note in group.notes)
    # Nothing is judged (no flag, no baseline verdict) …
    assert [v for v in group.verdicts if v.flagged] == []
    assert all(v.severity is Severity.UNKNOWN for v in group.verdicts)
    # … but tonight's raw values are still recorded so the dashboard can plot
    # them — with the value present and the comparison fields blank.
    wall = next(v for v in group.verdicts if v.metric == "wall_time_s")
    assert wall.value == pytest.approx(100.2)
    assert wall.baseline_median is None and wall.z_score is None
    assert wall.unjudged is Unjudged.UNRELIABLE_HOST
    user_cpu = next(v for v in group.verdicts if v.metric == "user_cpu_s")
    assert user_cpu.unjudged is Unjudged.REPORTED_ONLY
    assert "not judged" in wall.reason


def test_failed_config_is_failure_verdict(tmp_path):
    walls = [100.0] * 12
    run_dirs = _make_history(tmp_path, walls, {11: {"returncode": 1}})
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    failures = group.failures
    assert len(failures) == 1
    assert failures[0].label == "baseline"
    assert "returncode 1" in failures[0].reason


def test_invalid_returncode_has_an_accurate_failure_reason():
    verdicts = _failed_config_verdicts(
        detector="DET",
        platform=_PLAT,
        sample="single_e",
        results_df=pd.DataFrame({
            "run_id": ["2026-01-12"],
            "label": ["baseline"],
            "returncode": ["not-a-number"],
        }),
        run_id="2026-01-12",
        run_date="2026-01-12",
    )

    assert len(verdicts) == 1
    assert verdicts[0].value is None
    assert "invalid returncode" in verdicts[0].reason


def test_failed_config_metrics_are_not_judged(tmp_path):
    run_dirs = _make_history(
        tmp_path, [100.0] * 11 + [5.0], {11: {"returncode": 139}},
    )

    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )

    assert group is not None
    assert group.regressions == []
    assert not any(v.severity is Severity.WATCH for v in group.verdicts)
    assert [(v.metric, v.severity) for v in group.failures] == [
        ("returncode", Severity.FAILURE),
    ]
    recorded = [v for v in group.verdicts if v.metric != "returncode"]
    assert recorded
    assert {v.severity for v in recorded} == {Severity.FAILURE}
    wall = next(v for v in recorded if v.metric == "wall_time_s")
    assert wall.value == pytest.approx(5.0)
    assert wall.baseline_median == pytest.approx(100.0)
    assert wall.pct_change == pytest.approx(-0.95)
    assert "metrics were not judged" in wall.reason
    assert "metrics were not judged" in group.failures[0].reason


def test_a_failed_config_does_not_keep_the_step_its_series_is_settling_after(tmp_path):
    walls = [100.0] * 9 + [120.0] * 3

    def wall(**last_run):
        run_dirs = _make_history(tmp_path / str(len(last_run)), walls, {11: last_run})
        group = group_report_from_run_dirs(
            SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
        )
        return next(v for v in group.verdicts if v.metric == "wall_time_s")

    settling = wall()
    assert settling.accepted_step is not None and settling.reanchor_run_date
    failed = wall(returncode=139)
    assert failed.severity is Severity.FAILURE
    assert failed.accepted_step is None and failed.reanchor_run_date is None


def test_failed_warmup_metrics_do_not_keep_an_unjudged_cause(tmp_path):
    run_dirs = _make_history(
        tmp_path, [100.0, 100.0, 5.0], {2: {"returncode": 139}},
    )

    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )

    assert group is not None
    recorded = [v for v in group.verdicts if v.metric != "returncode"]
    assert recorded
    assert {v.severity for v in recorded} == {Severity.FAILURE}
    assert all(v.unjudged is None for v in recorded)


def test_historical_failures_do_not_poison_recovery_baseline(tmp_path):
    run_dirs = _make_history(
        tmp_path,
        [100.0] * 9 + [5.0, 5.0, 100.0],
        {9: {"returncode": 139}, 10: {"returncode": 139}},
    )

    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )

    assert group is not None
    wall = next(v for v in group.verdicts if v.metric == "wall_time_s")
    assert wall.severity is Severity.OK
    assert wall.baseline_median == pytest.approx(100.0)


def test_failed_config_does_not_suppress_healthy_sibling(tmp_path):
    per_night = {
        i: {"labels": ("crashed", "healthy")}
        for i in range(12)
    }
    per_night[10]["result_overrides"] = {
        "healthy": {"wall_time_s": 120.0},
    }
    per_night[11]["result_overrides"] = {
        "crashed": {
            "wall_time_s": 5.0,
            "returncode": 139,
            # Partial crash metrics must not make the healthy sibling's host
            # look contended.
            "user_cpu_s": 0.1,
        },
        "healthy": {"wall_time_s": 120.5},
    }
    run_dirs = _make_history(tmp_path, [100.0] * 12, per_night)

    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )

    assert group is not None
    assert group.reliable is True
    healthy_wall = next(
        v for v in group.regressions
        if v.label == "healthy" and v.metric == "wall_time_s"
    )
    assert healthy_wall.direction is Direction.UP
    assert [(v.label, v.metric) for v in group.failures] == [
        ("crashed", "returncode"),
    ]
    crashed_values = [
        v for v in group.verdicts
        if v.label == "crashed" and v.metric != "returncode"
    ]
    assert crashed_values
    assert {v.severity for v in crashed_values} == {Severity.FAILURE}
    crashed_wall = next(v for v in crashed_values if v.metric == "wall_time_s")
    assert crashed_wall.baseline_median == pytest.approx(100.0)


def test_failed_config_partial_event_metrics_are_not_judged(tmp_path):
    per_night = {i: {"event_time_s": 1.0} for i in range(12)}
    per_night[11] = {"returncode": 139, "event_time_s": 0.05}
    run_dirs = _make_history(tmp_path, [100.0] * 11 + [5.0], per_night)

    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )

    assert group is not None
    assert group.failures
    event_values = [v for v in group.verdicts if v.metric in EVENT_METRICS]
    assert event_values
    assert {v.severity for v in event_values} == {Severity.FAILURE}
    event_time = next(v for v in event_values if v.metric == "mean_time_s")
    assert event_time.baseline_median == pytest.approx(1.0)


def test_event_file_without_result_row_is_failure_only(tmp_path):
    per_night = {
        i: {"labels": ("baseline", "orphan"), "event_time_s": 1.0}
        for i in range(11)
    }
    per_night[11] = {
        "labels": ("baseline",),
        "event_time_s": 1.0,
        "configured_labels": ("baseline", "orphan"),
    }
    run_dirs = _make_history(tmp_path, [100.0] * 12, per_night)
    _write_event_timing(run_dirs[-1], "orphan", 0.05)

    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )

    assert group is not None
    assert group.job_failures == ["config 'orphan' produced no results tonight"]
    assert not any(v.label == "orphan" for v in group.verdicts)


def test_config_missing_tonight_is_job_failure(tmp_path):
    walls = [100.0] * 12
    per_night = {i: {"labels": ("baseline", "variant")} for i in range(11)}
    per_night[11] = {"labels": ("baseline",)}  # variant vanished tonight
    run_dirs = _make_history(tmp_path, walls, per_night)
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert any("variant" in msg for msg in group.job_failures)


def test_deliberately_removed_config_is_not_a_job_failure(tmp_path):
    walls = [100.0] * 12
    per_night = {i: {"labels": ("baseline", "variant")} for i in range(11)}
    per_night[11] = {
        "labels": ("baseline",),
        "configured_labels": ("baseline",),
    }
    run_dirs = _make_history(tmp_path, walls, per_night)
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    assert group.job_failures == []


def test_configured_label_missing_tonight_is_a_job_failure(tmp_path):
    run_dirs = _make_history(
        tmp_path,
        [100.0, 100.0],
        {1: {
            "labels": ("baseline",),
            "configured_labels": ("baseline", "new_variant"),
        }},
    )
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    assert group.job_failures == [
        "config 'new_variant' produced no results tonight"
    ]


def test_night_with_no_results_at_all_fails_every_configured_label(tmp_path):
    """The roster is the only evidence a night that wrote nothing was ever
    supposed to write something — the frames it would be inferred from are
    exactly what is missing."""
    run_dirs = _make_history(
        tmp_path,
        [100.0, 100.0],
        {1: {
            "labels": (),
            "configured_labels": ("baseline", "variant"),
        }},
    )
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    assert group.job_failures == [
        "config 'baseline' produced no results tonight",
        "config 'variant' produced no results tonight",
    ]


def test_first_ever_night_with_no_results_is_still_reported(tmp_path):
    """No history to compare against, so the group exists only because the
    roster says two configs were due."""
    run_dirs = _make_history(
        tmp_path,
        [100.0],
        {0: {
            "labels": (),
            "configured_labels": ("baseline", "variant"),
        }},
    )
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    assert group.k4h_release == "key4hep-2026-01-01"
    assert group.verdicts == []
    assert group.job_failures == [
        "config 'baseline' produced no results tonight",
        "config 'variant' produced no results tonight",
    ]


def test_first_ever_night_with_no_results_and_no_roster_is_not_reported(tmp_path):
    """Legacy metadata says nothing about what was due, so there is nothing to
    report — unchanged from before the roster existed."""
    run_dirs = _make_history(tmp_path, [100.0], {0: {"labels": ()}})
    assert group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    ) is None


def test_night_with_no_results_keeps_its_ci_run_and_geometry(tmp_path):
    """A night that wrote no CSV still recorded where it came from: its CI run
    and geometry are tonight's run_info, not an earlier night's or nothing."""
    tonight_url = "https://ci.example/runs/900"
    run_dirs = _make_history(
        tmp_path,
        [100.0, 100.0, 100.0],
        {
            0: {"github_run_url": "https://ci.example/runs/898",
                "xml_path": "FCCee/DET/compact/old.xml"},
            1: {"github_run_url": "https://ci.example/runs/899",
                "xml_path": "FCCee/DET/compact/old.xml"},
            2: {
                "labels": (),
                "configured_labels": ("baseline",),
                "github_run_url": tonight_url,
                "xml_path": "FCCee/DET/compact/new.xml",
            },
        },
    )
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs)
    )
    assert group is not None
    assert group.run_date == "2026-01-03"
    assert group.github_run_url == tonight_url
    assert group.geometry_path == "FCCee/DET/compact/new.xml"
    assert group.job_failures == ["config 'baseline' produced no results tonight"]


def _local_tree(root: Path, detector: str, sample: str) -> Path:
    return root / run_path(SIM, detector) / _PLAT / _STACK / sample


def test_each_suite_reports_its_own_run_tree_alone(tmp_path):
    # A sim and a reco benchmark of one detector share its name and nothing
    # else: each report judges its own suite's runs and says which suite it is.
    _make_history(_local_tree(tmp_path, "DET", "single_e"), [100.0] * 12)
    reco_root = tmp_path / run_path(RECO, "DET") / _PLAT / _STACK / "p8_ee_Zbb_ecm91"
    _make_history(reco_root, [40.0] * 12)

    sim = build_nightly_report_local(str(tmp_path), SIM)
    reco = build_nightly_report_local(str(tmp_path), RECO)

    assert (sim.suite, reco.suite) == (SIM, RECO)
    assert [g.sample for g in sim.groups] == ["single_e"]
    assert [g.sample for g in reco.groups] == ["p8_ee_Zbb_ecm91"]
    walls = {v.value for v in reco.groups[0].verdicts if v.metric == "wall_time_s"}
    assert walls == {40.0}


def _release_tree(root: Path, release: str) -> Path:
    return root / run_path(SIM, "DET") / _PLAT / f"key4hep-{release}" / "single_e"


def test_tonight_is_the_newest_release_filed_under_the_report_night(tmp_path):
    # Release 01-11 re-benchmarked on 01-12, the night release 01-12 ran too:
    # two runs filed under run id 2026-01-12. Tonight is release 01-12's run —
    # its release, CI run, roster, reliability and values — and the rerun,
    # which crashed one config on a contended host, is history of 01-11.
    labels = ("baseline", "extra")
    for night in _nights(11):
        _write_run(
            _release_tree(tmp_path, night) / night, night=night, labels=labels,
        )
    tonight = "2026-01-12"
    _write_run(
        _release_tree(tmp_path, "2026-01-11") / tonight, night=tonight,
        release="2026-01-11", labels=labels, contended=True,
        result_overrides={"baseline": {"returncode": 139}},
        github_run_url="https://ci.example/runs/rerun", configured_labels=labels,
    )
    _write_run(
        _release_tree(tmp_path, tonight) / tonight, night=tonight,
        labels=("baseline",), wall_time_s=101.0,
        github_run_url="https://ci.example/runs/nightly", configured_labels=labels,
    )

    (group,) = build_nightly_report_local(str(tmp_path), SIM).groups

    assert (group.run_id, group.k4h_release) == (tonight, "key4hep-2026-01-12")
    assert group.github_run_url == "https://ci.example/runs/nightly"
    assert group.reliable is True
    assert group.job_failures == ["config 'extra' produced no results tonight"]
    assert not any(v.severity is Severity.FAILURE for v in group.verdicts)
    assert not any(v.label == "extra" for v in group.verdicts)
    wall = next(
        v for v in group.verdicts if (v.label, v.metric) == ("baseline", "wall_time_s")
    )
    assert (wall.run_id, wall.run_date, wall.value) == (tonight, tonight, 101.0)
    assert group.history_run_urls == ("https://ci.example/runs/rerun",)


def test_failure_and_unjudged_verdicts_name_the_release_their_run_measured(tmp_path):
    # Tonight re-measured release 01-11 on 01-12, and one config crashed. Every
    # verdict names its run by run id and release, the failed and the unjudged
    # ones as much as the judged.
    nights = _nights(12)
    run_dirs = [
        _write_run(tmp_path / n, night=n, labels=("baseline", "extra"),
                   release=nights[-2] if n == nights[-1] else None,
                   result_overrides={"extra": {"returncode": 139}} if n == nights[-1] else None)
        for n in nights
    ]
    group = group_report_from_run_dirs(
        SIM, "DET", _PLAT, "single_e", tuple(str(d) for d in run_dirs),
    )
    failure = next(v for v in group.failures if v.metric == "returncode")
    unjudged = next(v for v in group.verdicts if v.metric == "user_cpu_s")
    judged = next(v for v in group.verdicts if (v.label, v.metric) == ("baseline", "wall_time_s"))
    assert {v.run_id for v in (failure, unjudged, judged)} == {nights[-1]}
    assert {v.run_date for v in (failure, unjudged, judged)} == {nights[-2]}


def test_local_report_flags_missing_run_and_drops_retired(tmp_path):
    # DET_A ran through 2026-01-12 (report night). DET_B stopped 3 days short
    # (missing run → failure); DET_C stopped 3 weeks ago (retired → dropped).
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 12)
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 9)
    old = _nights(2, start="2025-12-01")
    for night in old:
        _write_run(
            _local_tree(tmp_path, "DET_C", "single_e") / night,
            night=night,
        )
    report = build_nightly_report_local(str(tmp_path), SIM)

    assert report.report_night == "2026-01-12"
    by_det = report.by_detector()
    assert set(by_det) == {"DET_A", "DET_B"}
    (msg_group, msg), = report.job_failures
    assert msg_group.detector == "DET_B"
    assert "no run uploaded for 2026-01-12" in msg
    assert msg_group.verdicts == []
    assert report.has_alertable  # a missing run alerts immediately


def test_a_missing_run_links_tonights_ci_run_not_its_last_good_one(tmp_path):
    # DET_B's job failed tonight and uploaded nothing; its last run came from
    # an earlier nightly, whose CI run succeeded. That run is not tonight's.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 12,
                  per_night={11: {"github_run_url": f"{_RUN}/900"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 9,
                  per_night={8: {"github_run_url": f"{_RUN}/897"}})
    report = build_nightly_report_local(str(tmp_path), SIM)

    missing = report.by_detector()["DET_B"][0]
    assert missing.missing_run
    assert missing.github_run_url is None
    assert not report_covers_run(report, "897")
    from k4bench.regression.email import to_html
    html = to_html(report, actions_url=f"{_RUN}/900")
    assert f"{_RUN}/897" not in html
    assert f"{_RUN}/900" in html


def test_local_report_keeps_a_triple_one_night_behind(tmp_path):
    # A batch started before midnight stamps its early jobs with the previous
    # date (each job is dated when it starts), so DET_B trails DET_A by a
    # night. Both ran; neither is missing. These runs carry no CI run id (the
    # local case), so the date fallback is what keeps DET_B.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13)
    walls = [100.0] * 10 + [120.0, 120.5]  # a step DET_B must still report
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), walls)
    report = build_nightly_report_local(str(tmp_path), SIM)

    assert report.report_night == "2026-01-13"
    late = next(g for g in report.groups if g.detector == "DET_B")
    assert late.run_date == "2026-01-12"
    assert late.job_failures == []
    assert any("2026-01-12" in note and "2026-01-13" in note for note in late.notes)
    # Its verdicts are this night's news, not suppressed as a stale group's.
    assert any(v.metric == "wall_time_s" for v in late.regressions)
    assert report.has_alertable  # …and they alert on their own merit


_RUN = "https://github.com/key4hep/k4Bench/actions/runs"


def test_ci_run_id_keeps_a_triple_that_ran_in_this_batch(tmp_path):
    # Same shape as above, but the runs record which CI run produced them. Every
    # detector of one nightly shares it, so DET_B's earlier date is the batch
    # crossing midnight — a fact here, not an inference from the gap.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 12,
                  per_night={11: {"github_run_url": f"{_RUN}/900"}})
    report = build_nightly_report_local(str(tmp_path), SIM)

    late = next(g for g in report.groups if g.detector == "DET_B")
    assert late.run_date == "2026-01-12"
    assert late.job_failures == []


def test_ci_run_id_still_flags_a_triple_that_never_ran_tonight(tmp_path):
    # The case the date gap alone cannot see: DET_B's job crashed and uploaded
    # nothing, so its newest run is last night's batch. One night is the
    # commonest outage there is, and it must not pass as a midnight straddle.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 12,
                  per_night={11: {"github_run_url": f"{_RUN}/899"}})
    report = build_nightly_report_local(str(tmp_path), SIM)

    late = next(g for g in report.groups if g.detector == "DET_B")
    assert late.verdicts == []
    assert "no run uploaded for 2026-01-13" in late.job_failures[0]
    assert report.has_alertable


def test_known_ci_batch_does_not_fall_back_for_a_run_without_one(tmp_path):
    # The jobs of one batch all run the same workflow, so they all record its
    # CI run or none do. Once tonight's batch is known, a lagging run naming no
    # CI run is older data — the date must not talk it back into the batch.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 12)
    report = build_nightly_report_local(str(tmp_path), SIM)

    late = next(g for g in report.groups if g.detector == "DET_B")
    assert "no run uploaded for 2026-01-13" in late.job_failures[0]


def test_date_fallback_applies_when_the_report_night_has_no_ci_run(tmp_path):
    # The mirror image: it is the *report night* having no CI run that makes
    # the comparison impossible and the date the only evidence left. That the
    # older run happens to carry one decides nothing on its own.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13)
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 12,
                  per_night={11: {"github_run_url": f"{_RUN}/900"}})
    report = build_nightly_report_local(str(tmp_path), SIM)

    late = next(g for g in report.groups if g.detector == "DET_B")
    assert late.job_failures == []
    assert any("no CI run" in note for note in late.notes)


def test_ci_run_id_outranks_the_date_lag(tmp_path):
    # A job that queues long enough starts whenever it starts, so a batch can
    # span more than SAME_BATCH_LAG_DAYS. The CI run says these measurements
    # came from tonight's batch; the gap does not get a vote.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 11,
                  per_night={10: {"github_run_url": f"{_RUN}/900"}})
    report = build_nightly_report_local(str(tmp_path), SIM)

    late = next(g for g in report.groups if g.detector == "DET_B")
    assert late.run_date == "2026-01-11"  # two nights behind 2026-01-13
    assert late.job_failures == []
    assert any("same CI run" in note for note in late.notes)


def test_ci_run_url_matches_across_presentation_differences(tmp_path):
    # The run id names the batch; the URL around it is presentation, and a
    # re-run link or a stray slash must not read as a different batch.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900/attempts/2"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 12,
                  per_night={11: {"github_run_url": f"{_RUN}/900/"}})
    report = build_nightly_report_local(str(tmp_path), SIM)

    late = next(g for g in report.groups if g.detector == "DET_B")
    assert late.job_failures == []


def test_a_different_ci_batch_past_the_grace_period_is_retired(tmp_path):
    # A run from another batch is judged on its age like any other stale run:
    # past MISSING_RUN_GRACE_DAYS it is a retired triple, not a nightly alert.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    for night in _nights(2, start="2025-12-01"):
        _write_run(_local_tree(tmp_path, "DET_B", "single_e") / night,
                   night=night, github_run_url=f"{_RUN}/700")
    report = build_nightly_report_local(str(tmp_path), SIM)

    assert set(report.by_detector()) == {"DET_A"}


_FAILED_TONIGHT = {"labels": (), "configured_labels": ("baseline",),
                   "github_run_url": f"{_RUN}/900"}


def test_a_fanout_whose_every_job_wrote_no_results_is_still_covered(tmp_path):
    # Every job of fan-out 900 failed before writing a result CSV but uploaded
    # its run_info. The report is that fan-out's: it names the failed configs,
    # and must not read as a fan-out that uploaded nothing (which would send it
    # down the outage path, refused because tonight's runs are on EOS).
    for detector in ("DET_A", "DET_B"):
        _make_history(_local_tree(tmp_path, detector, "single_e"), [100.0] * 13,
                      per_night={12: _FAILED_TONIGHT})
    report = build_nightly_report_local(str(tmp_path), SIM)

    assert report.report_night == "2026-01-13"
    assert report_covers_run(report, "900")
    for group in report.groups:
        assert group.github_run_url == f"{_RUN}/900"
        assert group.job_failures == ["config 'baseline' produced no results tonight"]


def test_a_job_that_wrote_no_results_still_joins_its_batch_across_midnight(tmp_path):
    # DET_B's job started before midnight and failed before writing a CSV; its
    # run_info names tonight's CI run, so it is tonight's failure, not a run
    # that never arrived.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 12,
                  per_night={11: _FAILED_TONIGHT})
    report = build_nightly_report_local(str(tmp_path), SIM)

    late = next(g for g in report.groups if g.detector == "DET_B")
    assert late.run_date == "2026-01-12"
    assert late.job_failures == ["config 'baseline' produced no results tonight"]
    assert any("same CI run" in note for note in late.notes)


# ── Outage nights ─────────────────────────────────────────────────────────────
#
# A fan-out where every job failed uploads nothing, so the newest run on EOS is
# still the previous night's. The night is then named explicitly and reported as
# what it was: no run, anywhere.


def _outage_group(url: str | None) -> RunGroupReport:
    return RunGroupReport(
        detector="DET", platform=_PLAT, sample="single_e",
        k4h_release="key4hep-2026-01-13", run_date="2026-01-13",
        run_id="2026-01-13", github_run_url=url,
    )


def test_report_covers_run_matches_on_the_run_id_alone():
    # One group naming the run is enough, and the URL around the id is
    # presentation: a re-run link or a stray slash still names the same batch.
    report = NightlyReport(
        generated_at="2026-01-13T06:00:00+00:00",
        groups=[_outage_group(f"{_RUN}/899"), _outage_group(f"{_RUN}/900/attempts/2")],
    )
    assert report_covers_run(report, "900")
    assert report_covers_run(report, "899")
    assert not report_covers_run(report, "901")
    assert not report_covers_run(report, "")


def test_report_covers_run_is_false_when_no_run_is_recorded():
    # Nights predating github_run_url cannot answer the question, and a report
    # that cannot show the run did not show it.
    report = NightlyReport(
        generated_at="2026-01-13T06:00:00+00:00", groups=[_outage_group(None)],
    )
    assert not report_covers_run(report, "900")


def test_an_outage_night_reports_every_triple_as_a_missing_run(tmp_path):
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    _make_history(_local_tree(tmp_path, "DET_B", "single_e"), [100.0] * 13,
                  per_night={12: {"github_run_url": f"{_RUN}/900"}})
    report = build_nightly_report_local(str(tmp_path), SIM, night="2026-01-14")

    assert report.report_night == "2026-01-14"
    assert len(report.groups) == 2
    for group in report.groups:
        assert group.verdicts == []
        assert "no run uploaded for 2026-01-14" in group.job_failures[0]
    assert report.has_alertable


def test_an_outage_night_does_not_adopt_last_nights_runs(tmp_path):
    # The whole point: last night's batch is a night behind, records no CI run,
    # and carries a step. Taken as tonight's batch by the date fallback it would
    # mail those verdicts a second time under tonight's date.
    walls = [100.0] * 11 + [120.0, 120.5]
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), walls)
    report = build_nightly_report_local(str(tmp_path), SIM, night="2026-01-14")

    group, = report.groups
    assert group.run_date == "2026-01-13"
    assert group.verdicts == []
    assert group.notes == []
    assert "no run uploaded for 2026-01-14" in group.job_failures[0]
    assert report.regressions == []


@pytest.mark.parametrize("night", ["2026-01-13", "2026-01-12"])
def test_a_night_no_newer_than_the_newest_run_is_ignored(tmp_path, night):
    # A report covers the runs it holds. Naming the night they already carry —
    # or an older one — changes nothing, so a manual rebuild cannot suppress a
    # night's own verdicts by mislabelling it.
    walls = [100.0] * 11 + [120.0, 120.5]
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), walls)
    report = build_nightly_report_local(str(tmp_path), SIM, night=night)

    assert report.report_night == "2026-01-13"
    group, = report.groups
    assert group.job_failures == []
    assert any(v.metric == "wall_time_s" for v in group.regressions)


def test_an_outage_night_still_retires_a_long_dead_triple(tmp_path):
    # Age is measured from the report night like any other night, so a triple
    # stale past MISSING_RUN_GRACE_DAYS is retired rather than alerted on.
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 13)
    for night in _nights(2, start="2025-12-01"):
        _write_run(_local_tree(tmp_path, "DET_C", "single_e") / night, night=night)
    report = build_nightly_report_local(str(tmp_path), SIM, night="2026-01-14")

    assert set(report.by_detector()) == {"DET_A"}


def test_local_report_quiet_night_not_alertable(tmp_path):
    _make_history(_local_tree(tmp_path, "DET_A", "single_e"), [100.0] * 12)
    report = build_nightly_report_local(str(tmp_path), SIM)
    assert not report.has_alertable
    assert report.regressions == []
    group = report.groups[0]
    assert group.detector == "DET_A"
    assert any(v.severity is Severity.OK for v in group.verdicts)


def test_local_report_refuses_a_missing_data_dir(tmp_path):
    # A mistyped --data-dir must fail, not pass as a report of zero regressions.
    with pytest.raises(NotADirectoryError):
        build_nightly_report_local(str(tmp_path / "missing"), SIM)


# ── Sweep-shaped run groups ───────────────────────────────────────────────────
#
# These exercise the report assembly end to end over a *sweep*: several configs
# in one run group, the shape every production detector has.

_SWEEP_LABELS = tuple(f"config_{i}" for i in range(6))

#: Each config sits at its own absolute level, so nothing here can accidentally
#: pass by comparing configs directly instead of comparing each to itself.
_SWEEP_LEVELS = {label: 100.0 + 20.0 * i for i, label in enumerate(_SWEEP_LABELS)}


def _sweep_history(
    sample_root: Path,
    n_nights: int,
    *,
    scales: dict[int, dict[str, float]] | None = None,
    event_times: dict[str, list[float]] | None = None,
    random_seed: int | None = None,
    seeds: dict[int, int | None] | None = None,
) -> tuple[str, ...]:
    """A sweep's run dirs. ``scales[i][label]`` multiplies that config's level
    on night *i*; anything unnamed stays flat. ``seeds[i]`` overrides the ddsim
    seed recorded for night *i*.

    Unseeded by default: that is the regime the whole recorded history was
    measured in, and the one a fixed seed has to transition out of."""
    scales = scales or {}
    seeds = seeds or {}
    run_dirs = []
    for i, night in enumerate(_nights(n_nights)):
        scale = scales.get(i, {})
        overrides = {
            label: {"wall_time_s": _SWEEP_LEVELS[label] * scale.get(label, 1.0)}
            for label in _SWEEP_LABELS
        }
        run_dirs.append(_write_run(
            sample_root / night, night=night, labels=_SWEEP_LABELS,
            result_overrides=overrides,
            random_seed=seeds.get(i, random_seed),
        ))
        if event_times:
            for label, times in event_times.items():
                _write_event_timing_series(run_dirs[-1], label, times)
    return tuple(str(d) for d in run_dirs)


def _write_event_timing_series(run_dir: Path, label: str, times: list[float]) -> None:
    (run_dir / f"{label}_events.json").write_text(json.dumps({
        # Event 0 is the warm-up the trend builder drops.
        "event_numbers": list(range(len(times) + 1)),
        "event_times_s": [times[0], *times],
        "event_rss_begin_mb": [1000.0] * (len(times) + 1),
        "event_rss_end_mb": [1024.0] * (len(times) + 1),
    }))


def _report_for(run_dirs: tuple[str, ...]):
    return group_report_from_run_dirs(SIM, "DET", _PLAT, "single_e", run_dirs)


def test_whole_group_moving_together_is_reported_per_config(tmp_path):
    # Every config 20% slower for two nights. Each config measured that move,
    # so each reports it — with the change it actually recorded, not a residual
    # left over after a group-wide factor was divided out.
    scales = {i: dict.fromkeys(_SWEEP_LABELS, 1.20) for i in (10, 11)}
    group = _report_for(_sweep_history(tmp_path, 12, scales=scales))

    wall = [v for v in group.regressions if v.metric == "wall_time_s"]
    assert sorted(v.label for v in wall) == sorted(_SWEEP_LABELS)
    assert all(v.direction is Direction.UP for v in wall)
    assert all(v.pct_change == pytest.approx(0.20, abs=0.02) for v in wall)


def test_one_config_moving_alone_still_confirms_against_its_own_series(tmp_path):
    # The decomposition must not cost sensitivity to the case it exists to
    # separate out: a single config's own step is still that config's step.
    scales = {i: {_SWEEP_LABELS[0]: 1.30} for i in (10, 11)}
    group = _report_for(_sweep_history(tmp_path, 12, scales=scales))

    wall = [v for v in group.regressions if v.metric == "wall_time_s"]
    assert [v.label for v in wall] == [_SWEEP_LABELS[0]]
    assert wall[0].pct_change == pytest.approx(0.30, abs=0.02)


def test_a_shared_move_and_a_private_one_each_report_what_was_measured(tmp_path):
    # One config carries both the group's 20% and its own 30% on top. Its row
    # states the whole move it measured (1.20 x 1.30 = +56%), and the others
    # state theirs — every number reproducible from the run data alone.
    scales = {
        i: {**dict.fromkeys(_SWEEP_LABELS, 1.20), _SWEEP_LABELS[0]: 1.20 * 1.30}
        for i in (10, 11)
    }
    group = _report_for(_sweep_history(tmp_path, 12, scales=scales))

    wall = {v.label: v for v in group.regressions if v.metric == "wall_time_s"}
    assert set(wall) == set(_SWEEP_LABELS)
    assert wall[_SWEEP_LABELS[0]].pct_change == pytest.approx(0.56, abs=0.02)
    assert wall[_SWEEP_LABELS[1]].pct_change == pytest.approx(0.20, abs=0.02)


def test_the_trimmed_mean_is_judged_alongside_the_totals(tmp_path):
    # A mildly skewed event distribution: the upper-trimmed mean is judged as
    # its own series, and reports the typical event rather than the tail.
    mild_tail = [1.0] * 95 + [1.5] * 5
    run_dirs = _sweep_history(
        tmp_path, 12,
        event_times={label: mild_tail for label in _SWEEP_LABELS},
    )
    group = _report_for(run_dirs)

    judged = {(v.label, v.metric) for v in group.verdicts
              if v.severity is not Severity.UNKNOWN}
    assert (_SWEEP_LABELS[0], "trimmed_mean_time_s") in judged

    trimmed = next(v for v in group.verdicts
                   if v.metric == "trimmed_mean_time_s"
                   and v.label == _SWEEP_LABELS[0])
    total = next(v for v in group.verdicts
                 if v.metric == "mean_time_s" and v.label == _SWEEP_LABELS[0])
    assert trimmed.value == pytest.approx(1.0)
    assert total.value > trimmed.value  # the tail the trim dropped


def test_a_real_step_survives_every_new_gate(tmp_path):
    # The sensitivity guarantee for all of the above at once: a large step
    # confined to one config, on a run group that also carries a tail-heavy
    # event distribution and a group-wide move, is still CONFIRMED.
    tail_heavy = [1.0] * 90 + [20.0] * 10
    scales = {
        i: {**dict.fromkeys(_SWEEP_LABELS, 1.05), _SWEEP_LABELS[0]: 1.05 * 1.60}
        for i in (10, 11)
    }
    group = _report_for(_sweep_history(
        tmp_path, 12, scales=scales,
        event_times={label: tail_heavy for label in _SWEEP_LABELS},
    ))
    stepped = [v for v in group.regressions
               if v.label == _SWEEP_LABELS[0] and v.metric == "wall_time_s"]
    assert stepped and stepped[0].direction is Direction.UP


def test_a_changed_ddsim_seed_is_announced_in_the_notes(tmp_path):
    run_dirs = [
        _write_run(tmp_path / night, night=night, random_seed=seed)
        for night, seed in zip(_nights(3), [4242, 4242, 99])
    ]
    group = _report_for(tuple(str(d) for d in run_dirs))
    assert any("seed 99" in note and "4242" in note for note in group.notes)


def test_an_unchanged_ddsim_seed_says_nothing(tmp_path):
    run_dirs = [
        _write_run(tmp_path / night, night=night, random_seed=4242)
        for night in _nights(3)
    ]
    group = _report_for(tuple(str(d) for d in run_dirs))
    assert not any("seed" in note for note in group.notes)


def test_losing_a_fixed_seed_is_announced_too(tmp_path):
    # A night that fell back to a fresh seed measured a different workload,
    # which is exactly as reportable as changing the fixed one.
    run_dirs = [
        _write_run(tmp_path / night, night=night, random_seed=seed)
        for night, seed in zip(_nights(3), [4242, 4242, None])
    ]
    group = _report_for(tuple(str(d) for d in run_dirs))
    # "recorded no seed", never "used an unfixed seed": a run predating seed
    # recording and one that deliberately drew a fresh seed both land here, and
    # the note must not assert which of the two it was.
    assert any("recorded no ddsim seed" in note for note in group.notes)


def test_a_new_fixed_seed_that_moves_the_level_is_reported_like_any_step(tmp_path):
    # A fixed seed lands the whole run group at one particular draw and holds
    # it there. The step is judged, confirmed and bounded like any other — the
    # note on the changeover night is what tells the reader the events, not the
    # software, are what changed.
    n = 12
    scales = {i: dict.fromkeys(_SWEEP_LABELS, 1.25) for i in (10, 11)}
    run_dirs = _sweep_history(tmp_path, n, scales=scales, seeds={10: 42, 11: 42})
    group = _report_for(run_dirs)
    wall = [v for v in group.regressions if v.metric == "wall_time_s"]
    assert sorted(v.label for v in wall) == sorted(_SWEEP_LABELS)
    assert all(v.pct_change == pytest.approx(0.25, abs=0.02) for v in wall)
    # And every row carries a window an attribution can be hung on.
    assert all(v.last_accepted_run_id is not None for v in wall)
    assert any("seed 42" in note for note in _report_for(run_dirs[:11]).notes)


def test_a_regression_after_the_seed_settles_is_still_caught(tmp_path):
    # And the price is exactly one release: once the fixed workload has a
    # baseline of its own, a genuine step confirms on the normal schedule.
    n = 16
    scales = {i: {_SWEEP_LABELS[0]: 1.40} for i in (14, 15)}
    group = _report_for(_sweep_history(
        tmp_path, n, scales=scales,
        seeds=dict.fromkeys(range(10, n), 42),
    ))
    wall = [v for v in group.regressions if v.metric == "wall_time_s"]
    assert [v.label for v in wall] == [_SWEEP_LABELS[0]]


def test_a_confirmation_across_a_seed_change_says_so_on_the_night_it_lands(tmp_path):
    # The changeover note speaks on the night the seed lands; a two-strike
    # confirmation trails its onset and lands a night later, when that note has
    # already fallen silent. The window note is what the reader of *that* night
    # sees, so a group-wide step is not read as a software change.
    n = 12
    scales = {i: dict.fromkeys(_SWEEP_LABELS, 1.25) for i in (10, 11)}
    run_dirs = _sweep_history(tmp_path, n, scales=scales, seeds={10: 42, 11: 42})
    group = _report_for(run_dirs)

    # Tonight (night 11) recorded the same seed as night 10, so the changeover
    # note is silent — this is exactly the gap the window note closes.
    assert not any("tonight used ddsim seed" in note for note in group.notes)
    spanning = [note for note in group.notes if "spans a ddsim seed change" in note]
    assert spanning, group.notes
    assert "no recorded seed → seed 42" in spanning[0]
    # One note per window, not one per metric carrying it.
    assert len(spanning) == len(set(spanning))


def test_a_confirmation_within_one_workload_gets_no_seed_note(tmp_path):
    # The note must not fire on an ordinary regression that happens to sit in a
    # history with a fixed seed, or it would be on every report forever.
    n = 12
    scales = {i: {_SWEEP_LABELS[0]: 1.30} for i in (10, 11)}
    group = _report_for(_sweep_history(
        tmp_path, n, scales=scales, seeds=dict.fromkeys(range(n), 42),
    ))
    assert group.regressions
    assert not any("spans a ddsim seed change" in note for note in group.notes)


# ── A platform migration ─────────────────────────────────────────────────────
#
# The successor is a platform like any other — its own directory, metadata and
# report. Its metric series continue its predecessor's, and nothing else does.

_NEW_PLAT, _OLD_PLAT = next(iter(PLATFORM_SUCCESSORS.items()))


def _migration_tree(
    root: Path, *, new_walls: list[float], start: str = "2026-01-01",
) -> Path:
    """Ten nights on the old platform, then *new_walls* nights on the new one."""
    old_nights = _nights(10, start=start)
    for night in old_nights:
        _write_run(
            root / run_path(SIM, "DET") / _OLD_PLAT / _STACK / "single_e" / night,
            night=night, wall_time_s=100.0, platform=_OLD_PLAT,
        )
    new_nights = _nights(len(new_walls), start=_nights(11, start=start)[-1])
    for night, wall in zip(new_nights, new_walls):
        _write_run(
            root / run_path(SIM, "DET") / _NEW_PLAT / _STACK / "single_e" / night,
            night=night, wall_time_s=wall, platform=_NEW_PLAT,
        )
    return root


def _new_platform_runs(root: Path) -> tuple[str, ...]:
    sample_root = root / run_path(SIM, "DET") / _NEW_PLAT / _STACK / "single_e"
    return tuple(str(p) for p in sorted(sample_root.iterdir()))


def _old_platform_runs(root: Path):
    sample_root = root / run_path(SIM, "DET") / _OLD_PLAT / _STACK / "single_e"
    return predecessor_runs(
        SIM, "DET", _OLD_PLAT, tuple(str(p) for p in sorted(sample_root.iterdir()))
    )


def test_successor_judges_its_first_night_as_its_own_platform(tmp_path):
    # Judged from night one — and everything except the continued history is
    # this platform's own: its report, its date, its release, its runs.
    _migration_tree(tmp_path, new_walls=[100.2])
    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", _new_platform_runs(tmp_path),
        predecessor=lambda: _old_platform_runs(tmp_path),
    )
    assert group is not None
    wall = next(v for v in group.verdicts if v.metric == "wall_time_s")
    assert wall.severity is Severity.OK
    assert (group.platform, group.run_date, group.k4h_release) == (
        _NEW_PLAT, "2026-01-11", "key4hep-2026-01-11"
    )
    assert {v.platform for v in group.verdicts} == {_NEW_PLAT}
    assert {v.run_id for v in group.verdicts} == {"2026-01-11"}


def test_a_migration_step_is_bounded_by_the_predecessors_last_night(tmp_path):
    # The switch reads as one ordinary step whose window names both sides of
    # it, so the change can be attributed to whatever moved in between.
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])
    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", _new_platform_runs(tmp_path),
        predecessor=lambda: _old_platform_runs(tmp_path),
    )
    assert group is not None
    wall = next(v for v in group.regressions if v.metric == "wall_time_s")
    assert (wall.severity, wall.direction) == (Severity.CONFIRMED, Direction.UP)
    assert wall.onset_run_id == "2026-01-11"
    assert wall.last_accepted_run_id == "2026-01-10"
    assert (wall.base_platform, wall.onset_run_platform) == (_OLD_PLAT, _NEW_PLAT)
    assert [(p.run_date, p.platform) for p in wall.history][-3:] == [
        ("2026-01-10", _OLD_PLAT), ("2026-01-11", None), ("2026-01-12", None),
    ]
    assert [p.run_date for p in wall.history][-3:] == [
        "2026-01-10", "2026-01-11", "2026-01-12",
    ]


def test_a_watch_on_the_replaced_platforms_last_night_does_not_open_the_window(tmp_path):
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])
    last_old = tmp_path / run_path(SIM, "DET") / _OLD_PLAT / _STACK / "single_e" / "2026-01-10"
    results = pd.read_csv(last_old / "baseline_results.csv")
    results["wall_time_s"], results["user_cpu_s"] = 120.0, 118.0
    results.to_csv(last_old / "baseline_results.csv", index=False)

    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", _new_platform_runs(tmp_path),
        predecessor=lambda: _old_platform_runs(tmp_path),
    )
    wall = next(v for v in group.regressions if v.metric == "wall_time_s")
    assert wall.onset_run_id == "2026-01-11"
    assert wall.last_accepted_run_id == "2026-01-09"
    assert (wall.base_platform, wall.onset_run_platform) == (_OLD_PLAT, _NEW_PLAT)


def test_a_new_platform_without_its_predecessor_is_still_cold(tmp_path):
    # The control for the two above: without the predecessor the same two
    # nights are unjudged, which is what a cold platform switch costs.
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])
    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", _new_platform_runs(tmp_path),
    )
    assert group is not None
    assert group.regressions == []
    wall = next(v for v in group.verdicts if v.metric == "wall_time_s")
    assert wall.severity is Severity.UNKNOWN
    assert wall.unjudged is Unjudged.INSUFFICIENT_HISTORY


def test_a_predecessor_release_dated_like_the_successors_first_is_left_out(tmp_path):
    # Both stacks can publish a build under the same date. Pooled into one
    # release, the old build's night would be judged as a repeat measurement of
    # the new one; it is dropped from the continued series instead.
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])
    last_old = tmp_path / run_path(SIM, "DET") / _OLD_PLAT / _STACK / "single_e" / "2026-01-10"
    info = json.loads((last_old / "run_info.json").read_text())
    info["k4h_release"] = "key4hep-2026-01-11"
    (last_old / "run_info.json").write_text(json.dumps(info))

    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", _new_platform_runs(tmp_path),
        predecessor=lambda: _old_platform_runs(tmp_path),
    )
    wall = next(v for v in group.regressions if v.metric == "wall_time_s")
    assert wall.last_accepted_run_id == "2026-01-09"


def test_a_later_rerun_on_the_replaced_platform_cannot_change_successor_verdicts(tmp_path):
    # An old release benchmarked again on the replaced platform after the
    # successor started is measured in the future of the successor's nights.
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])

    def judged():
        group = group_report_from_run_dirs(
            SIM, "DET", _NEW_PLAT, "single_e", _new_platform_runs(tmp_path),
            predecessor=lambda: _old_platform_runs(tmp_path),
        )
        return [(v.metric, v.severity, v.last_accepted_run_id) for v in group.verdicts]

    before = judged()
    assert ("wall_time_s", Severity.CONFIRMED, "2026-01-10") in before
    for night in _nights(3, start="2026-01-13"):
        rerun = tmp_path / run_path(SIM, "DET") / _OLD_PLAT / _STACK / "single_e" / night
        _write_run(rerun, night=night, wall_time_s=120.0, platform=_OLD_PLAT)
        info = json.loads((rerun / "run_info.json").read_text())
        info["k4h_release"] = "key4hep-2026-01-10"
        (rerun / "run_info.json").write_text(json.dumps(info))
    assert judged() == before


def test_predecessor_is_consulted_while_reliable_history_is_short(tmp_path):
    # Fourteen run directories, ten of them contended: counting directories
    # would have written the predecessor off here.
    run_dirs = _make_history(
        tmp_path, [100.0] * BASELINE_WINDOW_RUNS,
        {i: {"contended": True} for i in range(10)},
    )
    consulted = []
    group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", tuple(str(d) for d in run_dirs),
        predecessor=lambda: consulted.append(True),
    )
    assert consulted


def test_confirmation_survives_fourteen_runs_of_two_releases(tmp_path):
    _migration_tree(tmp_path, new_walls=[100.0] * 6 + [120.0] * 8)
    run_dirs = _new_platform_runs(tmp_path)
    for i, run_dir in enumerate(run_dirs):
        info_path = Path(run_dir) / "run_info.json"
        info = json.loads(info_path.read_text())
        info["k4h_release"] = f"key4hep-{'2026-01-11' if i < 6 else '2026-01-17'}"
        info_path.write_text(json.dumps(info))

    for count in (13, 14):
        group = group_report_from_run_dirs(
            SIM, "DET", _NEW_PLAT, "single_e", run_dirs[:count],
            predecessor=lambda: _old_platform_runs(tmp_path),
        )
        wall = next(v for v in group.verdicts if v.metric == "wall_time_s")
        assert wall.severity is Severity.CONFIRMED
        assert wall.direction is Direction.UP
        assert wall.onset_run_date == "2026-01-17"


@pytest.mark.parametrize("gap", ["failed_config", "missing_metric"])
def test_a_sparse_successor_series_is_still_judged(tmp_path, gap):
    _migration_tree(tmp_path, new_walls=[100.0] * 14)
    run_dirs = _new_platform_runs(tmp_path)
    for run_dir in run_dirs[:10]:
        results_path = Path(run_dir) / "baseline_results.csv"
        results = pd.read_csv(results_path)
        if gap == "failed_config":
            results["returncode"] = 1
        else:
            results["peak_vmem_mb"] = float("nan")
        results.to_csv(results_path, index=False)
    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", run_dirs,
        predecessor=lambda: _old_platform_runs(tmp_path),
    )
    memory = next(v for v in group.verdicts if v.metric == "peak_vmem_mb")
    assert memory.severity is Severity.OK


def test_a_replaced_platform_is_not_reported_as_missing(tmp_path):
    # The old platform stops running at the migration. Once its successor has
    # run nothing expects it, so it is dropped rather than flagged ❌ every
    # night for a week — which would have made the migration read as an outage.
    _migration_tree(tmp_path, new_walls=[100.0] * 3)
    report = build_nightly_report_local(str(tmp_path), SIM)

    assert {g.platform for g in report.groups} == {_NEW_PLAT}
    assert report.job_failures == []


def test_a_night_the_replaced_platform_missed_before_its_successor_ran_is_reported(tmp_path):
    # A backfill of a night between the old platform's last run and the new
    # platform's first still says the old platform did not run.
    _migration_tree(tmp_path, new_walls=[100.0] * 3)
    report = build_nightly_report_local(
        str(tmp_path), SIM, as_of="2026-01-10", night="2026-01-11",
    )
    old = next(g for g in report.groups if g.platform == _OLD_PLAT)
    assert old.job_failures


def test_local_report_continues_the_successor_platform(tmp_path):
    # End to end over the run tree: the predecessor is found by platform name
    # under the same detector.
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])
    report = build_nightly_report_local(str(tmp_path), SIM)

    new = next(g for g in report.groups if g.platform == _NEW_PLAT)
    assert [(v.metric, v.direction) for v in new.regressions] == [
        ("wall_time_s", Direction.UP)
    ]
    assert all(v.last_accepted_run_id == "2026-01-10" for v in new.regressions)
    assert {g.platform for g in report.groups} == {_NEW_PLAT}


# ── A detector version switch ────────────────────────────────────────────────
#
# A geometry version bump continues the replaced version's series on the same
# platform, so the switch itself is judged — and reported — like any other step.

_NEW_DET, _OLD_DET = next(iter(DETECTOR_SUCCESSORS.items()))


def _version_switch_tree(root: Path, *, new_walls: list[float]) -> Path:
    """Ten nights of the old detector config, then *new_walls* nights of the new."""
    for night in _nights(10):
        _write_run(
            root / run_path(SIM, _OLD_DET) / _PLAT / _STACK / "single_e" / night,
            night=night, wall_time_s=100.0,
        )
    for night, wall in zip(_nights(len(new_walls), start="2026-01-11"), new_walls):
        _write_run(
            root / run_path(SIM, _NEW_DET) / _PLAT / _STACK / "single_e" / night,
            night=night, wall_time_s=wall,
        )
    return root


def _detector_runs(root: Path, detector: str) -> tuple[str, ...]:
    sample_root = root / run_path(SIM, detector) / _PLAT / _STACK / "single_e"
    return tuple(str(p) for p in sorted(sample_root.iterdir()))


def test_a_version_switch_step_is_a_regression_across_the_switch(tmp_path):
    _version_switch_tree(tmp_path, new_walls=[120.0, 120.5])
    group = group_report_from_run_dirs(
        SIM, _NEW_DET, _PLAT, "single_e", _detector_runs(tmp_path, _NEW_DET),
        predecessor=lambda: predecessor_runs(
            SIM, _OLD_DET, _PLAT, _detector_runs(tmp_path, _OLD_DET),
        ),
    )
    wall = next(v for v in group.regressions if v.metric == "wall_time_s")
    assert (wall.severity, wall.direction) == (Severity.CONFIRMED, Direction.UP)
    assert (wall.last_accepted_run_id, wall.onset_run_id) == ("2026-01-10", "2026-01-11")
    assert (wall.base_detector, wall.onset_run_detector) == (_OLD_DET, _NEW_DET)
    assert wall.spans_detector_switch
    # Same platform on both ends: only the detector is marked.
    assert (wall.last_accepted_platform, wall.onset_platform) == (None, None)
    assert [(p.run_date, p.detector, p.platform) for p in wall.history][-3:] == [
        ("2026-01-10", _OLD_DET, None), ("2026-01-11", None, None),
        ("2026-01-12", None, None),
    ]


def _same_release_switch_tree(root: Path) -> Path:
    """The old detector config's last three nights and the new one's first two
    all measure release 2026-01-10; the new one's third measures 2026-01-13."""
    for night in _nights(10):
        _write_run(
            root / run_path(SIM, _OLD_DET) / _PLAT / _STACK / "single_e" / night,
            night=night, wall_time_s=100.0,
            release="2026-01-10" if night >= "2026-01-08" else None,
        )
    for night, wall, release in (
        ("2026-01-11", 120.0, "2026-01-10"),
        ("2026-01-12", 120.5, "2026-01-10"),
        ("2026-01-13", 120.2, None),
    ):
        _write_run(
            root / run_path(SIM, _NEW_DET) / _PLAT / _STACK / "single_e" / night,
            night=night, wall_time_s=wall, release=release,
        )
    return root


def test_a_version_switch_within_one_release_is_judged_across_the_switch(tmp_path):
    # Repeat nights of one release are normal, so a geometry bump can land
    # without the stack moving. The replaced version's nights of that release
    # are the clean before measurement: the window must open on them, and the
    # release must not pool both geometries into one median or history point.
    _same_release_switch_tree(tmp_path)
    new_runs = _detector_runs(tmp_path, _NEW_DET)

    def report(run_dirs):
        return group_report_from_run_dirs(
            SIM, _NEW_DET, _PLAT, "single_e", run_dirs,
            predecessor=lambda: predecessor_runs(
                SIM, _OLD_DET, _PLAT, _detector_runs(tmp_path, _OLD_DET),
            ),
        )

    wall = next(
        v for v in report(new_runs[:2]).regressions if v.metric == "wall_time_s"
    )
    assert (wall.severity, wall.direction) == (Severity.CONFIRMED, Direction.UP)
    assert (wall.last_accepted_run_id, wall.onset_run_id) == ("2026-01-10", "2026-01-11")
    assert wall.last_accepted_run_date == wall.onset_run_date == "2026-01-10"
    assert (wall.base_detector, wall.onset_run_detector) == (_OLD_DET, _NEW_DET)
    assert wall.spans_detector_switch
    assert [
        (p.run_date, p.detector, p.n_runs, p.value) for p in wall.history
    ][-2:] == [
        ("2026-01-10", _OLD_DET, 3, 100.0), ("2026-01-10", None, 2, 120.25),
    ]

    # The re-anchor holds the new geometry's values only: pooled with the old
    # one's 100 s nights, its median would flag the next release's 120.2 s.
    after = next(
        v for v in report(new_runs).verdicts
        if v.metric == "wall_time_s" and v.run_id == "2026-01-13"
    )
    assert after.severity is Severity.OK
    assert after.reanchor_run_date == "2026-01-10"
    # The step it settles after still names the config that measured its base.
    step = after.accepted_step
    assert (step.last_accepted_run_id, step.onset_run_id) == ("2026-01-10", "2026-01-11")
    assert (step.last_accepted_detector, step.onset_detector) == (_OLD_DET, None)


def test_local_report_continues_the_replaced_detector_and_drops_it(tmp_path):
    # End to end over the run tree: the predecessor lives under another
    # detector directory, and once its successor has run the replaced version
    # is not reported as a missing run.
    _version_switch_tree(tmp_path, new_walls=[120.0, 120.5])
    report = build_nightly_report_local(str(tmp_path), SIM)

    assert {g.detector for g in report.groups} == {_NEW_DET}
    assert report.job_failures == []
    new = report.groups[0]
    assert [(v.metric, v.direction) for v in new.regressions] == [
        ("wall_time_s", Direction.UP)
    ]
    assert all(v.base_detector == _OLD_DET for v in new.regressions)


def test_a_retired_detector_is_not_reported_as_missing_after_two_bumps(tmp_path, monkeypatch):
    # v03 → v04 → v05: the second bump drops v04's one-hop entry and retires
    # v03. Once v04 has run, v03 is still not expected to, even within the
    # missing-run grace; a backfill before v04's first night still reports it.
    from k4bench.regression import lineage

    v03, v04, v05 = "DET_o1_v03", "DET_o1_v04", "DET_o1_v05"
    monkeypatch.setattr(lineage, "DETECTOR_SUCCESSORS", {v05: v04})
    monkeypatch.setattr(lineage, "RETIRED_DETECTORS", {v03: v04})
    for detector, nights in (
        (v03, _nights(10)),
        (v04, _nights(3, start="2026-01-11")),
        (v05, _nights(2, start="2026-01-14")),
    ):
        for night in nights:
            _write_run(tmp_path / run_path(SIM, detector) / _PLAT / _STACK / "single_e" / night, night=night)

    report = build_nightly_report_local(str(tmp_path), SIM)
    assert {g.detector for g in report.groups} == {v05}
    assert report.job_failures == []

    backfill = build_nightly_report_local(str(tmp_path), SIM, as_of="2026-01-10", night="2026-01-11")
    assert next(g for g in backfill.groups if g.detector == v03).job_failures


def test_a_retired_detector_is_not_reported_as_missing_when_its_successor_never_ran(
    tmp_path, monkeypatch,
):
    # v03 → v04 → v05 where v04 never produced a run: v05's runs alone mean
    # v03 is no longer expected.
    from k4bench.regression import lineage

    v03, v04, v05 = "DET_o1_v03", "DET_o1_v04", "DET_o1_v05"
    monkeypatch.setattr(lineage, "DETECTOR_SUCCESSORS", {v05: v04})
    monkeypatch.setattr(lineage, "RETIRED_DETECTORS", {v03: v04})
    for detector, nights in (
        (v03, _nights(10)),
        (v05, _nights(2, start="2026-01-14")),
    ):
        for night in nights:
            _write_run(tmp_path / run_path(SIM, detector) / _PLAT / _STACK / "single_e" / night, night=night)

    report = build_nightly_report_local(str(tmp_path), SIM)
    assert {g.detector for g in report.groups} == {v05}
    assert report.job_failures == []


def test_a_predecessor_candidate_without_a_tree_is_skipped(tmp_path, monkeypatch):
    # A new detector config never ran on the platform its own platform replaced;
    # that candidate's listing is a 404, which means "no runs", not a failure.
    _version_switch_tree(tmp_path, new_walls=[100.0])
    missing = requests.Response()
    missing.status_code = 404

    def fetch(data_url, suite, cache_dir, detector, platform, sample, **_):
        if detector == _NEW_DET:
            raise requests.HTTPError(response=missing)
        return _detector_runs(tmp_path, detector)

    monkeypatch.setattr(
        "k4bench.regression.report_builder._fetch_run_dirs", fetch,
    )
    runs = _fetch_predecessor(
        "https://eos.invalid", SIM, None,
        ((_NEW_DET, "x86_64-other-opt"), (_OLD_DET, _PLAT)), "single_e",
        fetch_window_runs=20, as_of=None,
    )
    assert runs is not None
    assert (runs.detector, runs.platform) == (_OLD_DET, _PLAT)


# ── Region decomposition is attached per window, not per release pair ─────────

def _write_region_run(root: Path, night: str, release: str, hcal: float) -> str:
    """One run of *release* whose only region carries *hcal* seconds per event."""
    run_dir = root / night
    run_dir.mkdir(parents=True)
    (run_dir / "run_info.json").write_text(json.dumps({
        "date": night, "platform": _PLAT, "sample": "single_e",
        "k4h_release": f"key4hep-{release}", "k4h_release_date": release,
    }))
    (run_dir / "baseline_regions.json").write_text(json.dumps({
        "event_numbers": [0, 1, 2],
        "event_wall_seconds": [9.9, hcal, hcal],
        "event_region_sum_seconds": [9.9, hcal, hcal],
        "event_unaccounted_seconds": [0.0, 0.0, 0.0],
        "indexed_top_level_detectors": ["HCAL"],
        "at_location_seconds": [{"HCAL": 99.0}, {"HCAL": hcal}, {"HCAL": hcal}],
        "by_birth_seconds": [{"HCAL": hcal} for _ in range(3)],
    }))
    return str(run_dir)


def _add_regions(run_dir: Path, hcal: float) -> None:
    """Give *run_dir* a region file charging *hcal* seconds per event to HCAL."""
    source = _write_region_run(run_dir.parent / "regions", run_dir.name, run_dir.name, hcal)
    (Path(source) / "baseline_regions.json").rename(run_dir / "baseline_regions.json")
    shutil.rmtree(run_dir.parent / "regions")


def test_a_contended_night_of_a_windows_release_stays_out_of_its_region_deltas(tmp_path):
    # Both ends of the window are releases measured on a contended night as
    # well; the step is judged without those nights, and so is where it landed.
    walls = [100.0] * 9 + [500.0, 100.0, 500.0, 120.0, 120.5]
    per_night = {
        9: {"contended": True, "release": "2026-01-10"},
        10: {"release": "2026-01-10"},
        11: {"contended": True, "release": "2026-01-12"},
        12: {"release": "2026-01-12"},
        13: {"release": "2026-01-12"},
    }
    run_dirs = _make_history(tmp_path, walls, per_night)
    for i, hcal in enumerate([1.0] * 9 + [9.0, 1.0, 90.0, 3.0, 3.0]):
        _add_regions(run_dirs[i], hcal)
    group = _report_for(run_dirs)
    wall = next(v for v in group.regressions if v.metric == "wall_time_s")
    assert (wall.last_accepted_run_id, wall.onset_run_id) == ("2026-01-11", "2026-01-13")
    assert [(d.base, d.onset) for d in wall.region_deltas] == [(1.0, 3.0)]
    assert (wall.event_profile.base.nights, wall.event_profile.onset.nights) == (1, 2)


def test_a_contended_night_of_the_replaced_platform_stays_out_of_the_region_deltas(tmp_path):
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])
    old_root = tmp_path / run_path(SIM, "DET") / _OLD_PLAT / _STACK / "single_e"
    for run_dir in sorted(old_root.iterdir()):
        _add_regions(run_dir, 9.0 if run_dir.name == "2026-01-09" else 1.0)
    # The release before the switch was measured twice, contended the first time.
    contended = old_root / "2026-01-09"
    info = json.loads((contended / "run_info.json").read_text())
    info["k4h_release"] = "key4hep-2026-01-10"
    (contended / "run_info.json").write_text(json.dumps(info))
    machine = json.loads((contended / "machine_info.json").read_text())
    machine["load_avg_1m_end"] = 64.0
    (contended / "machine_info.json").write_text(json.dumps(machine))
    new_dirs = _new_platform_runs(tmp_path)
    for run_dir in new_dirs:
        _add_regions(Path(run_dir), 3.0)

    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", new_dirs,
        predecessor=lambda: _old_platform_runs(tmp_path),
    )
    wall = next(v for v in group.regressions if v.metric == "wall_time_s")
    assert wall.last_accepted_run_id == "2026-01-10"
    assert [(d.base, d.onset) for d in wall.region_deltas] == [(1.0, 3.0)]


def test_a_clean_run_of_the_replaced_version_does_not_vouch_for_a_contended_one(tmp_path):
    # Both versions ran on the first night of the switch, for one release: the
    # old one cleanly, the new one contended and measuring 90 s in HCAL.
    _version_switch_tree(tmp_path, new_walls=[])
    old_root, new_root = (
        tmp_path / run_path(SIM, det) / _PLAT / _STACK / "single_e" for det in (_OLD_DET, _NEW_DET)
    )
    _write_run(old_root / "2026-01-11", night="2026-01-11")
    for night, wall, contended in (
        ("2026-01-11", 500.0, True), ("2026-01-12", 120.0, False), ("2026-01-13", 120.5, False),
    ):
        _write_run(
            new_root / night, night=night, wall_time_s=wall, contended=contended,
            release="2026-01-11",
        )
        _add_regions(new_root / night, 90.0 if contended else 3.0)
    for run_dir in sorted(old_root.iterdir()):
        _add_regions(run_dir, 1.0)

    group = group_report_from_run_dirs(
        SIM, _NEW_DET, _PLAT, "single_e", _detector_runs(tmp_path, _NEW_DET),
        predecessor=lambda: predecessor_runs(
            SIM, _OLD_DET, _PLAT, _detector_runs(tmp_path, _OLD_DET),
        ),
    )
    wall = next(v for v in group.regressions if v.metric == "wall_time_s")
    assert (wall.last_accepted_run_id, wall.onset_run_id) == ("2026-01-10", "2026-01-12")
    assert [(d.base, d.onset) for d in wall.region_deltas] == [(1.0, 3.0)]
    assert wall.event_profile.onset.nights == 2


def _region_verdict(metric: str, base_run: str, onset_run: str) -> MetricVerdict:
    return MetricVerdict(
        detector="DET", platform=_PLAT, sample="single_e", label="baseline",
        metric_family="time", metric=metric, sub_detector=None,
        run_id="2026-07-16", run_date="2026-07-14",
        value=1.0, baseline_median=1.0, baseline_mad=0.1,
        pct_change=0.5, z_score=9.0,
        severity=Severity.CONFIRMED, direction=Direction.UP, reason="stepped",
        onset_run_id=onset_run, onset_run_date="2026-07-14",
        last_accepted_run_id=base_run, last_accepted_run_date="2026-07-14",
    )


def test_two_windows_inside_one_release_get_their_own_region_deltas(tmp_path):
    # One release can hold several change windows, told apart only by their
    # runs. Keyed on the release pair alone the first computed would answer for
    # every one of them, describing a movement between two nights it never
    # measured across.
    run_dirs = (
        _write_region_run(tmp_path, "2026-07-14", "2026-07-14", 1.0),
        _write_region_run(tmp_path, "2026-07-15", "2026-07-14", 5.0),
        _write_region_run(tmp_path, "2026-07-16", "2026-07-14", 20.0),
    )
    group = RunGroupReport(
        detector="DET", platform=_PLAT, sample="single_e",
        k4h_release="key4hep-2026-07-14", run_date="2026-07-14",
        run_id="2026-07-16",
        verdicts=[
            _region_verdict("wall_time_s", "2026-07-14", "2026-07-15"),
            _region_verdict("median_time_s", "2026-07-15", "2026-07-16"),
        ],
    )
    by_metric = {
        v.metric: v.region_deltas
        for v in _with_region_deltas(group, run_dirs).verdicts
    }
    assert [(d.base, d.onset) for d in by_metric["wall_time_s"]] == [(1.0, 5.0)]
    assert [(d.base, d.onset) for d in by_metric["median_time_s"]] == [(5.0, 20.0)]


def test_a_memory_step_sharing_a_timing_window_carries_no_timing_evidence(tmp_path):
    # Region data is per-event time: it explains a time step and says nothing
    # about a memory step, even one confirmed across the very same window.
    run_dirs = (
        _write_region_run(tmp_path, "2026-07-14", "2026-07-14", 1.0),
        _write_region_run(tmp_path, "2026-07-15", "2026-07-14", 5.0),
    )
    time_step = _region_verdict("wall_time_s", "2026-07-14", "2026-07-15")
    memory_step = dataclasses.replace(
        time_step, metric="peak_vmem_mb", metric_family="memory",
    )
    group = RunGroupReport(
        detector="DET", platform=_PLAT, sample="single_e",
        k4h_release="key4hep-2026-07-14", run_date="2026-07-14",
        run_id="2026-07-15", verdicts=[time_step, memory_step],
    )
    time_after, memory_after = _with_region_deltas(group, run_dirs).verdicts
    assert [(d.base, d.onset) for d in time_after.region_deltas] == [(1.0, 5.0)]
    assert time_after.event_profile.base.mean == 1.0
    assert time_after.event_profile.onset.mean == 5.0
    assert memory_after.region_deltas == () and memory_after.event_profile is None


def test_one_cross_release_window_is_computed_once_for_every_metric(tmp_path):
    # Two metrics that stepped across one release boundary have one answer
    # between them: the ends are whole releases, and the runs that happen to
    # bound each metric's window do not narrow them. Keyed on the runs as well,
    # the identical decomposition would be loaded and computed twice.
    run_dirs = (
        _write_region_run(tmp_path, "2026-07-14", "2026-07-14", 1.0),
        _write_region_run(tmp_path, "2026-07-15", "2026-07-14", 3.0),
        _write_region_run(tmp_path, "2026-07-18", "2026-07-18", 10.0),
    )
    verdicts = []
    for metric, base_run in (("wall_time_s", "2026-07-14"), ("median_time_s", "2026-07-15")):
        v = _region_verdict(metric, base_run, "2026-07-18")
        verdicts.append(dataclasses.replace(
            v, last_accepted_run_date="2026-07-14", onset_run_date="2026-07-18",
        ))
    group = RunGroupReport(
        detector="DET", platform=_PLAT, sample="single_e",
        k4h_release="key4hep-2026-07-18", run_date="2026-07-18",
        run_id="2026-07-18", verdicts=verdicts,
    )
    assert len({_decomposition_window(v) for v in verdicts}) == 1
    for v in _with_region_deltas(group, run_dirs).verdicts:
        # Both ends pool their whole release: base is the median of 1.0 and 3.0.
        assert [(d.base, d.onset) for d in v.region_deltas] == [(2.0, 10.0)]


def test_a_window_opening_on_the_replaced_platform_keeps_its_region_deltas(tmp_path):
    # The base run lives in the predecessor's tree. Each end reads only its own
    # release there, so the predecessor's night published under the successor's
    # first release date never pools with it.
    old_dirs = (
        _write_region_run(tmp_path / "old", "2026-07-13", "2026-07-13", 1.0),
        _write_region_run(tmp_path / "old", "2026-07-14", "2026-07-14", 50.0),
    )
    new_dirs = (_write_region_run(tmp_path / "new", "2026-07-15", "2026-07-14", 3.0),)
    verdict = dataclasses.replace(
        _region_verdict("wall_time_s", "2026-07-13", "2026-07-15"),
        platform=_NEW_PLAT, run_id="2026-07-15",
        last_accepted_run_date="2026-07-13", last_accepted_platform=_OLD_PLAT,
    )
    group = RunGroupReport(
        detector="DET", platform=_NEW_PLAT, sample="single_e",
        k4h_release="key4hep-2026-07-14", run_date="2026-07-14",
        run_id="2026-07-15", verdicts=[verdict],
    )
    predecessor = PredecessorRuns(
        detector="DET", platform=_OLD_PLAT, frames={"results": None, "events": None},
        reliability={}, run_dirs=old_dirs,
    )

    without = _with_region_deltas(dataclasses.replace(group), new_dirs).verdicts[0]
    assert without.region_deltas == ()
    with_predecessor = _with_region_deltas(group, new_dirs, predecessor=predecessor)
    deltas = with_predecessor.verdicts[0].region_deltas
    assert [(d.base, d.onset) for d in deltas] == [(1.0, 3.0)]


def test_a_seed_change_across_the_migration_is_noted(tmp_path):
    # The window's base run is the predecessor's; its seed is read from there.
    _migration_tree(tmp_path, new_walls=[120.0, 120.5])
    for night in _nights(2, start="2026-01-11"):
        info_path = tmp_path / run_path(SIM, "DET") / _NEW_PLAT / _STACK / "single_e" / night / "run_info.json"
        info = json.loads(info_path.read_text())
        info["random_seed"] = 42
        info_path.write_text(json.dumps(info))
    group = group_report_from_run_dirs(
        SIM, "DET", _NEW_PLAT, "single_e", _new_platform_runs(tmp_path),
        predecessor=lambda: _old_platform_runs(tmp_path),
    )
    assert any(
        "2026-01-10 → 2026-01-11 spans a ddsim seed change" in note for note in group.notes
    )


@pytest.mark.parametrize(
    "new_runs, contended_at, severity",
    [
        (7, None, Severity.UNKNOWN),
        (8, None, Severity.WATCH),
        (9, None, Severity.CONFIRMED),
        (8, 3, Severity.UNKNOWN),
    ],
)
def test_new_memory_judging_warms_up_automatically(tmp_path, new_runs, contended_at, severity):
    from k4bench.analysis.trend import build_event_timing_trend, build_results_trend
    from k4bench.regression.render import from_json, to_json
    from k4bench.regression.report_builder import evaluate_group_series

    run_dirs = _make_history(
        tmp_path,
        [100.0] * new_runs,
        {
            i: {
                "event_time_s": 0.1,
                "contended": i == contended_at if contended_at is not None else False,
            }
            for i in range(new_runs)
        },
    )
    for i, run_dir in enumerate(run_dirs):
        path = run_dir / "baseline_events.json"
        raw = json.loads(path.read_text())
        csv_path = run_dir / "baseline_results.csv"
        frame = pd.read_csv(csv_path)
        value = 100.0 if i < 7 else 140.0
        raw["peak_vmem_mb"] = value * 10
        raw["event_rss_anon_begin_mb"] = [value] * 3
        raw["event_rss_anon_end_mb"] = [value] * 3
        raw["event_rss_file_end_mb"] = [value * 2] * 3
        frame["peak_vmem_mb"] = value * 10
        # A huge residency step must stay diagnostic, even after warmup.
        raw["event_rss_end_mb"] = [10000.0 if i >= 7 else 1000.0] * 3
        frame["peak_rss_mb"] = raw["event_rss_end_mb"][0]
        path.write_text(json.dumps(raw))
        frame.to_csv(csv_path, index=False)

    paths = tuple(str(d) for d in run_dirs)
    group = group_report_from_run_dirs(SIM, "DET", _PLAT, "single_e", paths)
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(to_json(NightlyReport(generated_at="now", groups=[group]))))
    report = from_json(json.loads(report_path.read_text()))
    verdicts = {v.metric: v for v in report.groups[0].verdicts}
    for metric in ("peak_rss_mb", "mean_rss_mb", "mean_rss_file_mb"):
        verdict = verdicts[metric]
        assert verdict.value is not None
        assert verdict.unjudged is Unjudged.REPORTED_ONLY
        assert verdict.severity is Severity.UNKNOWN
        assert verdict.baseline_median is None
        assert "CVMFS" in verdict.reason
    for metric in ("peak_vmem_mb", "mean_rss_anon_mb"):
        verdict = verdicts[metric]
        assert verdict.severity is severity
        if severity is Severity.UNKNOWN:
            assert verdict.unjudged is Unjudged.INSUFFICIENT_HISTORY
        else:
            assert verdict.baseline_median == (1000.0 if metric == "peak_vmem_mb" else 100.0)
    judged = evaluate_group_series(
        suite=SIM,
        detector="DET",
        platform=_PLAT,
        sample="single_e",
        frames={
            "results": build_results_trend(paths),
            "events": build_event_timing_trend(paths),
        },
        reliability={d.name: True for d in run_dirs},
    )
    metrics = {sid.metric for sid in judged}
    assert not ({"peak_rss_mb", "mean_rss_mb", "mean_rss_file_mb"} & metrics)
    assert {"peak_vmem_mb", "mean_rss_anon_mb"} <= metrics


def test_anon_rss_growth_is_recorded_but_never_judged(tmp_path):
    from k4bench.analysis.trend import build_event_timing_trend, build_results_trend
    from k4bench.regression.render import from_json, to_json
    from k4bench.regression.report_builder import evaluate_group_series

    slope = "rss_anon_slope_mb_per_event"
    assert slope in EVENT_REPORTED_ONLY_METRICS
    assert slope not in EVENT_METRICS

    run_dirs = _make_history(tmp_path, [100.0] * 10)
    n_events = 8
    for i, run_dir in enumerate(run_dirs):
        # Flat for the baseline nights, then a steep persistent growth: enough
        # history that a judged metric would be evaluated rather than warming up.
        growth = 0.0 if i < 7 else 50.0
        (run_dir / "baseline_events.json").write_text(json.dumps({
            "schema_version": 1,
            "event_numbers": list(range(n_events)),
            "event_times_s": [0.1] * n_events,
            "event_rss_begin_mb": [1000.0] * n_events,
            "event_rss_end_mb": [1000.0] * n_events,
            "event_rss_anon_end_mb": [100.0 + growth * k for k in range(n_events)],
        }))

    paths = tuple(str(d) for d in run_dirs)
    group = group_report_from_run_dirs(SIM, "DET", _PLAT, "single_e", paths)
    report = from_json(to_json(NightlyReport(generated_at="now", groups=[group])))
    verdict = next(v for v in report.groups[0].verdicts if v.metric == slope)
    assert verdict.value == pytest.approx(50.0)
    assert verdict.severity is Severity.UNKNOWN
    assert verdict.unjudged is Unjudged.REPORTED_ONLY
    assert verdict.baseline_median is None
    assert not any(v.metric == slope for v in report.groups[0].regressions)

    judged = evaluate_group_series(
        suite=SIM,
        detector="DET",
        platform=_PLAT,
        sample="single_e",
        frames={
            "results": build_results_trend(paths),
            "events": build_event_timing_trend(paths),
        },
        reliability={d.name: True for d in run_dirs},
    )
    assert slope not in {sid.metric for sid in judged}


def test_stability_is_never_serialized():
    # Measurement stability depends on the dashboard's window, so it is derived
    # at render time and has no field in results or reports.
    from k4bench.results.model import RunResult

    fields = {f.name for f in dataclasses.fields(RunResult)}
    fields |= {f.name for f in dataclasses.fields(MetricVerdict)}
    assert not {name for name in fields if "spread" in name or "stabil" in name}


# ── EOS reads: strict, retried, and a triple that stays unread is reported ────

_STEP_WALLS = [100.0, 100.4, 99.6, 100.2, 99.8, 100.3, 99.7, 100.1, 99.9, 100.0,
               120.0, 120.5]
_SID, _CLD = "SiD_o2_v03", "CLD_o3_v01"
_GCC16 = "x86_64-el9-gcc16-opt"  # continues _PLAT's series (PLATFORM_SUCCESSORS)
_TONIGHT = _nights(len(_STEP_WALLS))[-1]


def _store_tree(
    root: Path, detector: str, *, platform: str = _PLAT, sample: str = "single_e",
    walls: list[float] = _STEP_WALLS, start: str = "2026-01-01",
) -> None:
    """One release per night, filed under the store's layout as the nightly does."""
    for night, wall in zip(_nights(len(walls), start), walls):
        _write_run(
            root / run_path(SIM, detector) / platform / f"key4hep-{night}" / sample / night,
            night=night, wall_time_s=wall, sample=sample, platform=platform,
        )


class _Store:
    """The WebEOS reads :func:`build_nightly_report` makes, served from a local
    tree with the store's layout and honouring ``strict`` as
    :mod:`k4bench.remote` does: lenient, a read that is not answered is left
    out; strict, it raises :class:`IncompleteFetch`.

    ``fail[key]`` is how many times the read *key* goes unanswered before it
    answers, ``None`` for never. Keys: ``("detectors",)``,
    ``("scan", detector, platform)``,
    ``("dates", detector, platform, sample, stack)`` and
    ``("fetch", detector, platform, sample, stack, date)``.
    """

    def __init__(
        self, root: Path, fail: dict[tuple, int | None] | None = None,
        clock: _Clock | None = None, tick: float = 0.0,
    ):
        self.root = root
        self.fail = dict(fail or {})
        self.runs = list(iter_run_dirs(root, SIM))
        #: Every read made, by key; each moves *clock* on by *tick* seconds.
        self.requests: list[tuple] = []
        self.clock, self.tick = clock, tick
        #: The file patterns each download asked for (``None``: whole runs).
        self.artifacts: set[tuple[str, ...] | None] = set()

    def _part(self, rel: str, artifacts: tuple[str, ...]) -> Path:
        """The run at *rel* as a download of *artifacts* leaves it: a directory
        apart from the store holding only the files they match, as
        :func:`k4bench.remote.ensure_run_artifacts` does."""
        source, part = self.root / rel, self.root / "parts" / rel
        if not part.is_dir():
            part.mkdir(parents=True)
            for name in matching(sorted(p.name for p in source.iterdir()), artifacts):
                shutil.copy2(source / name, part / name)
        return part

    def install(self, monkeypatch) -> _Store:
        for name in (
            "list_detectors", "list_platforms", "scan_stack_samples",
            "list_run_dates_all_stacks", "fetch_runs_windowed",
        ):
            monkeypatch.setattr(report_builder, name, getattr(self, name))
        return self

    def _unanswered(self, key: tuple) -> bool:
        self.requests.append(key)
        if self.clock is not None:
            self.clock.now += self.tick
        left = self.fail.get(key, 0)
        if left is None:
            return True
        if left:
            self.fail[key] = left - 1
        return bool(left)

    @staticmethod
    def _timeout(where: str) -> str:
        return f"{where}: 504 Server Error: Gateway Time-out for url: https://eos.invalid/%2Bx"

    def list_detectors(self, data_url, suite):
        if self._unanswered(("detectors",)):
            raise IncompleteFetch([], [self._timeout("SiD")])
        return sorted({r.detector for r in self.runs})

    def list_platforms(self, data_url, suite, detector):
        return sorted({r.platform for r in self.runs if r.detector == detector})

    def scan_stack_samples(self, data_url, suite, detector, platform, *, strict=False):
        out: dict[str, set[str]] = {}
        for r in self.runs:
            if (r.detector, r.platform) == (detector, platform):
                out.setdefault(r.stack, set()).add(r.sample)
        if self._unanswered(("scan", detector, platform)):
            if strict:
                raise IncompleteFetch({}, [self._timeout(max(out))])
            del out[max(out)]
        return {stack: sorted(samples) for stack, samples in out.items()}

    def list_run_dates_all_stacks(self, data_url, suite, detector, platform, sample, *,
                                  strict=False):
        if not any((r.detector, r.platform) == (detector, platform) for r in self.runs):
            absent = requests.Response()
            absent.status_code = 404
            raise requests.HTTPError(response=absent)
        mine = [r for r in self.runs if (r.detector, r.platform, r.sample)
                == (detector, platform, sample)]
        out: dict[str, list[str]] = {}
        failures: list[str] = []
        for stack in sorted({r.stack for r in mine}):
            if self._unanswered(("dates", detector, platform, sample, stack)):
                failures.append(self._timeout(stack))
                if strict:
                    break
                continue
            out[stack] = sorted(r.date for r in mine if r.stack == stack)
        if strict and failures:
            raise IncompleteFetch(out, failures)
        return out

    def fetch_runs_windowed(self, data_url, suite, detector, platform, sample, stacks_dates,
                            cache_root=None, *, strict=False, artifacts=None):
        results: list[dict] = []
        failures: list[str] = []
        self.artifacts.add(artifacts)
        for stack, dates in stacks_dates.items():
            for night in dates:
                if self._unanswered(("fetch", detector, platform, sample, stack, night)):
                    failures.append(self._timeout(f"{stack}/{night}"))
                    continue
                rel = run_path(SIM, detector, platform, stack, sample, night)
                path = self._part(rel, artifacts) if artifacts is not None else self.root / rel
                results.append({"stack": stack, "date": night, "run_dir": str(path)})
        if strict and failures:
            raise IncompleteFetch(results, failures)
        return results


class _Clock:
    """The report's monotonic clock, moved by its waits and by the store."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(report_builder, "_clock", fake)
    monkeypatch.setattr(report_builder, "_sleep", fake.sleep)
    return fake


@pytest.fixture
def sleeps(clock) -> list[float]:
    """Every backoff the report waits, without waiting."""
    return clock.waits


def _build(
    monkeypatch, root: Path, fail: dict | None = None, store: _Store | None = None,
) -> NightlyReport:
    (store or _Store(root, fail)).install(monkeypatch)
    return report_builder.build_nightly_report("https://eos.invalid", SIM)


def _content(report: NightlyReport) -> dict:
    data = to_json(report)
    del data["generated_at"]
    return data


def test_the_report_downloads_each_runs_records_and_not_its_logs(tmp_path, monkeypatch):
    _store_tree(tmp_path, _SID)
    for run in iter_run_dirs(tmp_path, SIM):
        (run.path / "baseline.log").write_text("Geant4 says a lot\n")
        (run.path / "baseline.py").write_text("SIM = DD4hepSimulation()\n")
    store = _Store(tmp_path)
    report = _build(monkeypatch, tmp_path, store=store)

    assert store.artifacts == {RECORDS}
    fetched = {p.name for p in (tmp_path / "parts").rglob("*") if p.is_file()}
    assert {"run_info.json", "machine_info.json", "baseline_results.csv"} <= fetched
    assert not {"baseline.log", "baseline.py"} & fetched
    # The records are everything the report reads: it judges as it would
    # from the whole runs.
    assert report.regressions
    assert _content(report) == _content(report_builder.build_nightly_report_local(str(tmp_path), SIM))


def test_a_listing_that_is_not_answered_at_first_is_retried_into_the_same_report(
    tmp_path, monkeypatch, sleeps,
):
    _store_tree(tmp_path, _SID)
    healthy = _build(monkeypatch, tmp_path)
    assert healthy.regressions, "the history steps, so a confirmed verdict is at stake"
    assert sleeps == []

    # One stack's listing times out once. Read leniently, that release's night
    # would silently leave the history; read strictly, it is asked again.
    flaky = _build(monkeypatch, tmp_path, {
        ("dates", _SID, _PLAT, "single_e", f"key4hep-{_nights(1)[0]}"): 1,
    })
    assert _content(flaky) == _content(healthy)
    assert sleeps == [report_builder.READ_BACKOFF_S[0]]


def test_a_download_that_is_never_answered_leaves_its_triple_not_judged(
    tmp_path, monkeypatch, sleeps,
):
    _store_tree(tmp_path, _SID)
    _store_tree(tmp_path, _CLD)
    healthy = _build(monkeypatch, tmp_path)

    report = _build(monkeypatch, tmp_path, {
        ("fetch", _SID, _PLAT, "single_e", f"key4hep-{_TONIGHT}", _TONIGHT): None,
    })
    by_det = {g.detector: g for g in report.groups}
    assert set(by_det) == {_SID, _CLD}

    sid = by_det[_SID]
    assert sid.unread and not sid.missing_run
    assert sid.verdicts == [] and sid.reliable is None and sid.k4h_release == ""
    assert sid.run_date == sid.run_id == report.report_night == _TONIGHT
    [failure] = sid.job_failures
    assert failure.startswith(f"{UNREAD_FAILURE} its runs could not be read from EOS — ")
    assert f"key4hep-{_TONIGHT}/{_TONIGHT}" in failure
    assert len(failure) <= len(UNREAD_FAILURE) + 50 + report_builder._REASON_CHARS
    # It alerts as a failure; it is not a regression, and nothing else moves.
    from k4bench.regression.email import to_markdown
    assert report.has_alertable
    assert (sid, failure) in report.job_failures
    assert failure in to_markdown(report)
    assert all(v.detector == _CLD for v in report.regressions)
    healthy_cld = next(g for g in healthy.groups if g.detector == _CLD)
    assert to_json(NightlyReport("", [by_det[_CLD]])) == to_json(NightlyReport("", [healthy_cld]))
    # Every retry was spent on the one triple, then it gave up.
    assert sleeps == list(report_builder.READ_BACKOFF_S)


def test_a_not_judged_triple_survives_the_report_json_round_trip(tmp_path, monkeypatch, sleeps):
    _store_tree(tmp_path, _SID)
    _store_tree(tmp_path, _CLD)
    report = _build(monkeypatch, tmp_path, {
        ("dates", _CLD, _PLAT, "single_e", f"key4hep-{_TONIGHT}"): None,
    })
    back = from_json(json.loads(json.dumps(to_json(report))))
    [cld] = [g for g in back.groups if g.detector == _CLD]
    assert cld.unread and cld.run_date == _TONIGHT
    assert back.report_night == _TONIGHT


def test_a_triple_whose_report_cannot_be_built_is_reported_not_dropped(
    tmp_path, monkeypatch, sleeps,
):
    _store_tree(tmp_path, _SID)
    _store_tree(tmp_path, _CLD)
    real = report_builder.group_report_from_run_dirs

    def build(suite, detector, *args, **kwargs):
        if detector == _CLD:
            raise ValueError("cannot reindex on an axis with duplicate labels")
        return real(suite, detector, *args, **kwargs)

    monkeypatch.setattr(report_builder, "group_report_from_run_dirs", build)
    report = _build(monkeypatch, tmp_path)
    [cld] = [g for g in report.groups if g.detector == _CLD]
    assert cld.unread and cld.run_date == _TONIGHT
    assert cld.job_failures == [
        f"{UNREAD_FAILURE} its report could not be built — "
        "ValueError: cannot reindex on an axis with duplicate labels"
    ]
    assert sleeps == []  # a bug is not asked again
    assert any(g.detector == _SID and g.regressions for g in report.groups)


def test_a_predecessor_that_cannot_be_read_leaves_the_series_not_judged(
    tmp_path, monkeypatch, sleeps,
):
    # SiD on gcc16 continues its gcc14 series; judged without those nights it
    # would be judged on a different baseline, so it is not judged at all.
    _store_tree(tmp_path, _SID, walls=_STEP_WALLS[:8])
    _store_tree(tmp_path, _SID, platform=_GCC16, walls=_STEP_WALLS[8:], start="2026-01-09")
    healthy = _build(monkeypatch, tmp_path)
    assert {g.platform for g in healthy.groups} == {_GCC16}  # gcc14 is replaced

    report = _build(monkeypatch, tmp_path, {
        ("dates", _SID, _PLAT, "single_e", "key4hep-2026-01-03"): None,
    })
    # The gcc14 triple cannot be read either, but it is replaced: it is retired
    # as it would be when readable, not reported as not judged.
    [group] = report.groups
    assert group.platform == _GCC16 and group.unread
    assert "could not be read from EOS" in group.job_failures[0]


def test_retries_stop_once_the_report_has_spent_its_backoff_budget(
    tmp_path, monkeypatch, sleeps,
):
    _store_tree(tmp_path, _SID)
    _store_tree(tmp_path, _CLD)
    monkeypatch.setattr(report_builder, "READ_BACKOFF_BUDGET_S", report_builder.READ_BACKOFF_S[0])
    report = _build(monkeypatch, tmp_path, {
        ("fetch", det, _PLAT, "single_e", f"key4hep-{_TONIGHT}", _TONIGHT): None
        for det in (_SID, _CLD)
    })
    assert all(g.unread for g in report.groups)
    # The first triple's first retry spends the budget; nothing waits after it.
    assert sleeps == [report_builder.READ_BACKOFF_S[0]]


def test_discovery_is_retried_and_stays_fatal_when_it_is_never_answered(
    tmp_path, monkeypatch, sleeps,
):
    _store_tree(tmp_path, _SID)
    once = _build(monkeypatch, tmp_path, {("scan", _SID, _PLAT): 1})
    assert [g.detector for g in once.groups] == [_SID] and not once.groups[0].unread

    with pytest.raises(IncompleteFetch):
        _build(monkeypatch, tmp_path, {("scan", _SID, _PLAT): None})
    with pytest.raises(IncompleteFetch):
        _build(monkeypatch, tmp_path, {("detectors",): None})


def test_read_retry_asks_again_only_when_the_store_did_not_answer(sleeps):
    retry = report_builder.ReportReads()
    absent = requests.Response()
    absent.status_code = 404

    def raises(exc):
        def read():
            raise exc
        return read

    with pytest.raises(requests.HTTPError):
        retry(raises(requests.HTTPError(response=absent)), "gone")
    with pytest.raises(PermissionError):  # a local error, not the store's
        retry(raises(PermissionError("cache not writable")), "local")
    assert sleeps == []

    answers = iter([requests.ConnectionError("reset"), "listing"])

    def flaky():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert retry(flaky, "flaky") == "listing"
    assert sleeps == [report_builder.READ_BACKOFF_S[0]]


def _five_triples(root: Path) -> list[tuple[str, str, str]]:
    """Five triples, in the order the report reads them."""
    for detector in (_CLD, _SID, "ILD_FCCee_v02"):
        for sample in ("single_e", "zbb")[: 1 if detector == "ILD_FCCee_v02" else 2]:
            _store_tree(root, detector, sample=sample)
    return [(r.detector, r.platform, r.sample) for r in iter_run_dirs(root, SIM)
            if r.date == _TONIGHT]


def _tonight_unanswered(triples) -> dict:
    return {("fetch", d, p, s, f"key4hep-{_TONIGHT}", _TONIGHT): None for d, p, s in triples}


def _requested(store: _Store, triple: tuple[str, str, str]) -> bool:
    return any(key[1:4] == triple for key in store.requests if key[0] in ("dates", "fetch"))


def test_reads_stop_at_the_deadline_and_the_rest_are_named_without_a_request(
    tmp_path, monkeypatch, clock,
):
    triples = _five_triples(tmp_path)
    # Every read takes a minute of a ten-minute deadline: a slow store, never
    # an unanswered one, so neither retries nor the breaker are involved.
    monkeypatch.setattr(report_builder, "READ_DEADLINE_S", 600.0)
    store = _Store(tmp_path, clock=clock, tick=60.0)
    report = _build(monkeypatch, tmp_path, store=store)

    unread = [g for g in report.groups if g.unread]
    read = [g for g in report.groups if not g.unread]
    assert read and unread, "the deadline falls between triples"
    assert [(g.detector, g.platform, g.sample) for g in read + unread] == triples
    for g in unread:
        assert g.job_failures == [
            f"{UNREAD_FAILURE} its runs were not read — EOS reads stopped: "
            "the report's 10-minute read deadline passed"
        ]
        assert not _requested(store, (g.detector, g.platform, g.sample))
    # It overran by no more than the one read in flight: a triple's window,
    # one listing and one download per night.
    assert clock.now <= 600.0 + 60.0 * 2 * len(_STEP_WALLS)


def test_reads_stop_after_consecutive_triples_fail(tmp_path, monkeypatch, clock):
    triples = _five_triples(tmp_path)
    store = _Store(tmp_path, _tonight_unanswered(triples))
    report = _build(monkeypatch, tmp_path, store=store)

    limit = report_builder.READ_BREAKER_TRIPLES
    assert [(g.detector, g.platform, g.sample) for g in report.groups] == triples
    assert all(g.unread for g in report.groups)
    tried, skipped = triples[:limit], triples[limit:]
    assert all(_requested(store, t) for t in tried)
    assert skipped and not any(_requested(store, t) for t in skipped)
    assert report.groups[-1].job_failures == [
        f"{UNREAD_FAILURE} its runs were not read — EOS reads stopped: "
        f"{limit} triples in a row could not be read"
    ]


def test_a_triple_that_reads_resets_the_breaker(tmp_path, monkeypatch, clock):
    triples = _five_triples(tmp_path)
    # Every triple fails but the third, so no run of failures reaches the limit.
    failing = [t for i, t in enumerate(triples) if i != 2]
    report = _build(monkeypatch, tmp_path, _tonight_unanswered(failing))
    assert [g.unread for g in report.groups] == [True, True, False, True, True]
    assert all("could not be read from EOS" in g.job_failures[0]
               for g in report.groups if g.unread)


# ── A retired series is read only as the series its successor continues ──────

def _migrated_store(root: Path, *, successor_nights: int, start: str) -> None:
    """SiD on the gcc14 platform until 2026-01-12, then on gcc16 from *start*."""
    _store_tree(root, _SID, platform=_PLAT, walls=[100.0] * 12)
    _store_tree(root, _SID, platform=_GCC16, walls=[100.0] * successor_nights, start=start)


def _built(monkeypatch) -> list[tuple[str, str]]:
    """The ``(detector, platform)`` of every triple a report is built for."""
    built: list[tuple[str, str]] = []
    real = report_builder.group_report_from_run_dirs

    def build(suite, detector, platform, *args, **kwargs):
        built.append((detector, platform))
        return real(suite, detector, platform, *args, **kwargs)

    monkeypatch.setattr(report_builder, "group_report_from_run_dirs", build)
    return built


def _without_retirement(monkeypatch, root: Path, **kwargs) -> NightlyReport:
    with monkeypatch.context() as m:
        m.setattr(report_builder, "_retired_by", lambda *a, **k: None)
        _Store(root).install(m)
        return report_builder.build_nightly_report("https://eos.invalid", SIM, **kwargs)


def test_a_long_retired_series_is_read_only_as_its_successors_history(tmp_path, monkeypatch):
    _migrated_store(tmp_path, successor_nights=12, start="2026-01-13")
    expected = _without_retirement(monkeypatch, tmp_path)
    built = _built(monkeypatch)
    store = _Store(tmp_path)
    report = _build(monkeypatch, tmp_path, store=store)

    assert built == [(_SID, _GCC16)]
    assert _content(report) == _content(expected)
    assert [(g.detector, g.platform) for g in report.groups] == [(_SID, _GCC16)]
    # Its runs were still fetched, once, as the series gcc16 continues; and
    # every stack was listed once, though deciding, reading and continuing
    # the series all needed the listing.
    old_fetches = [r for r in store.requests if r[0] == "fetch" and r[2] == _PLAT]
    assert len(old_fetches) == len(set(old_fetches)) == 12
    listings = [r for r in store.requests if r[0] == "dates"]
    assert len(listings) == len(set(listings))


@pytest.mark.parametrize("successor_nights, continued", [(30, 12), (32, 10), (42, 0), (50, 0)])
def test_the_replaced_series_only_fills_what_the_window_misses(
    tmp_path, monkeypatch, successor_nights, continued,
):
    # The window is the last 42 nights of the two series together, whichever
    # measured them, so the history walked has no gap between the two.
    assert report_builder.FETCH_WINDOW_RUNS == 42
    _migrated_store(tmp_path, successor_nights=successor_nights, start="2026-01-13")
    # A run of the replaced series after the switch takes no place in it.
    _store_tree(tmp_path, _SID, platform=_PLAT, walls=[100.0], start="2026-01-20")
    store = _Store(tmp_path)
    remote = _build(monkeypatch, tmp_path, store=store)

    def fetched(platform):
        return sorted(r[-1] for r in store.requests if r[0] == "fetch" and r[2] == platform)

    assert fetched(_PLAT) == _nights(12)[12 - continued:]
    assert fetched(_GCC16) == _nights(successor_nights, "2026-01-13")[-42:]
    local = build_nightly_report_local(str(tmp_path), SIM)
    assert _content(local) == _content(remote)


def _put_regions(run_dir: Path, hcal: float) -> None:
    """Give the run in *run_dir* a region file charging *hcal* seconds to HCAL."""
    source = _write_region_run(run_dir.parent / "regions", run_dir.name, run_dir.name, hcal)
    (Path(source) / "baseline_regions.json").rename(run_dir / "baseline_regions.json")
    shutil.rmtree(run_dir.parent / "regions")


def test_the_replaced_series_continues_until_the_new_one_first_measures(tmp_path, monkeypatch):
    # The new platform failed for ten nights while the old one still ran: the
    # step on its first two good nights entered after the old one's last release,
    # not after the night before the failures began.
    _store_tree(tmp_path, _SID, platform=_PLAT, walls=[100.0] * 30)
    new_root = tmp_path / run_path(SIM, _SID) / _GCC16
    for night in _nights(13, "2026-01-20"):
        # The last failed night and the good ones measured one release, which
        # the old platform measured on that night as well.
        release = min(night, "2026-01-30")
        good = night > "2026-01-30"
        _write_run(
            new_root / f"key4hep-{release}" / "single_e" / night, night=night, release=release,
            platform=_GCC16, wall_time_s=120.0, returncode=0 if good else 1,
        )
    for run in list(iter_run_dirs(tmp_path, SIM)):
        failed = run.platform == _GCC16 and run.path.name < "2026-01-31"
        _put_regions(run.path, 90.0 if failed else 3.0 if run.platform == _GCC16 else 1.0)
    remote = _build(monkeypatch, tmp_path)
    local = build_nightly_report_local(str(tmp_path), SIM)
    for report in (remote, local):
        [group] = [g for g in report.groups if g.platform == _GCC16]
        wall = next(v for v in group.regressions if v.metric == "wall_time_s")
        assert (wall.last_accepted_run_id, wall.onset_run_id) == ("2026-01-29", "2026-01-31")
        # Where it landed is read from either side of the switch, and not from the
        # partial region files of the failed ones: the release's failed night is
        # not one of the two at the onset, though the old platform's was good.
        assert [(d.base, d.onset) for d in wall.region_deltas] == [(1.0, 3.0)]
        assert (wall.event_profile.base.nights, wall.event_profile.onset.nights) == (1, 2)


@pytest.mark.parametrize("returncode, expected", [(0, (40, "2026-01-19")), (1, (41, "2026-01-20"))])
def test_the_replaced_series_is_read_up_to_the_first_good_run_or_else_the_newest(
    tmp_path, returncode, expected,
):
    run_dirs = tuple(
        str(_write_run(tmp_path / night, night=night, returncode=returncode))
        for night in ("2026-01-20", "2026-01-21")
    )
    assert report_builder._continued_window(run_dirs, 42) == expected


def test_a_filled_window_never_opens_a_change_on_the_replaced_series(tmp_path):
    # Only the last two of the successor's 42 nights are reliable: too few to
    # judge, and the replaced platform's nights are too old to judge them by.
    _store_tree(tmp_path, _SID, platform=_PLAT, walls=[100.0] * 12)
    for i, night in enumerate(_nights(42, "2026-02-01")):
        _write_run(
            tmp_path / run_path(SIM, _SID) / _GCC16 / f"key4hep-{night}" / "single_e" / night,
            night=night, wall_time_s=80.0, platform=_GCC16, contended=i < 40,
        )
    [group] = build_nightly_report_local(str(tmp_path), SIM).groups
    assert group.platform == _GCC16 and not group.regressions
    wall = next(v for v in group.verdicts if v.metric == "wall_time_s")
    assert wall.unjudged is Unjudged.INSUFFICIENT_HISTORY


def test_a_series_retired_within_the_grace_period_is_still_read(tmp_path, monkeypatch):
    _migrated_store(tmp_path, successor_nights=3, start="2026-01-13")
    expected = _without_retirement(monkeypatch, tmp_path)
    built = _built(monkeypatch)
    report = _build(monkeypatch, tmp_path)

    assert (_SID, _PLAT) in built
    assert _content(report) == _content(expected)


def test_a_backfill_before_the_successor_ran_still_judges_the_old_series(
    tmp_path, monkeypatch,
):
    _migrated_store(tmp_path, successor_nights=12, start="2026-01-13")
    _Store(tmp_path).install(monkeypatch)
    report = report_builder.build_nightly_report(
        "https://eos.invalid", SIM, as_of="2026-01-12",
    )
    [group] = report.groups
    assert (group.detector, group.platform, group.run_date) == (_SID, _PLAT, "2026-01-12")
    assert group.verdicts


def test_no_retry_is_scheduled_past_the_deadline(monkeypatch, clock):
    monkeypatch.setattr(report_builder, "READ_DEADLINE_S", report_builder.READ_BACKOFF_S[0])
    reads = report_builder.ReportReads()

    def unanswered():
        raise requests.ConnectionError("reset")

    with pytest.raises(requests.ConnectionError):
        reads(unanswered, "slow")
    assert clock.waits == []
    clock.now = report_builder.READ_DEADLINE_S
    with pytest.raises(report_builder.ReadsStopped, match="deadline passed"):
        reads(lambda: "never asked", "late")


def test_finalize_dates_a_not_judged_triple_on_the_report_night():
    def unread(detector):
        return report_builder._unread_group(
            detector, _PLAT, "single_e", requests.ConnectionError("reset"),
        )

    ran = RunGroupReport(
        detector=_SID, platform=_PLAT, sample="single_e",
        k4h_release="key4hep-2026-01-12", run_date="2026-01-12", run_id="2026-01-12",
    )
    first = unread(_CLD)
    report = report_builder._finalize_report([first, ran], SIM)
    # Order kept; the unread triple takes no part in choosing the night.
    assert [g.detector for g in report.groups] == [_CLD, _SID]
    assert first.run_date == first.run_id == "2026-01-12" == report.report_night

    # Nothing read at all: no night to name, unless one is given.
    alone = report_builder._finalize_report([unread(_CLD)], SIM)
    assert alone.report_night == "" and alone.night == ""
    outage = report_builder._finalize_report([unread(_CLD)], SIM, night="2026-01-13")
    assert outage.report_night == outage.night == "2026-01-13"
    assert outage.groups[0].run_date == "2026-01-13"


def test_blame_never_reads_a_not_judged_triple(tmp_path, monkeypatch, sleeps):
    from k4bench.blame.evidence import outcomes_for_window
    from k4bench.blame.sweep import window_sweeps

    _store_tree(tmp_path, _SID)
    _store_tree(tmp_path, _CLD, walls=[100.0] * len(_STEP_WALLS))
    report = _build(monkeypatch, tmp_path, {
        ("fetch", _CLD, _PLAT, "single_e", f"key4hep-{_TONIGHT}", _TONIGHT): None,
    })
    window = dict(
        base_release=f"key4hep-{_nights(10)[-1]}", onset_release=f"key4hep-{_nights(11)[-1]}",
        stacks={f"key4hep-{_TONIGHT}"},
    )
    assert {v.detector for v in report.regressions} == {_SID}
    assert {s.detector for s in window_sweeps(report, **window)} == {_SID}
    controls = outcomes_for_window(report, regressed_scopes={(_SID, _PLAT, "single_e")}, **window)
    assert _CLD not in {o.detector for o in controls}
