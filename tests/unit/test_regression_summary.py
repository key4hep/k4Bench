"""Tests for the night summary (``k4bench/regression/summary.py``): what it
keeps of a report, and that it reads back as it was written."""

from __future__ import annotations

import dataclasses
import json

import pytest

from k4bench.layout import RECO
from k4bench.regression import summary as summary_mod
from k4bench.regression.models import (
    Direction,
    MetricVerdict,
    NightlyReport,
    RunGroupReport,
    Severity,
)
from k4bench.regression.render import detector_badge, state_badge, to_json
from k4bench.regression.summary import NightSummary, summarize


def _verdict(**overrides) -> MetricVerdict:
    base = dict(
        detector="CLD", platform="PLAT", sample="Zbb", label="baseline",
        metric_family="time", metric="wall_time_s", sub_detector=None,
        run_id="2026-12-14", run_date="2026-12-14", value=100.0,
        baseline_median=100.0, baseline_mad=1.0, pct_change=0.0, z_score=0.0,
        severity=Severity.OK, direction=Direction.NONE, reason="ok",
    )
    base.update(overrides)
    return MetricVerdict(**base)


def _group(detector: str, verdicts: list[MetricVerdict], **overrides) -> RunGroupReport:
    base = dict(
        detector=detector, platform="PLAT", sample="Zbb", k4h_release="key4hep-2026-12-14",
        run_date="2026-12-14", run_id="2026-12-14", reliable=True,
    )
    base.update(overrides)
    return RunGroupReport(**base, verdicts=verdicts)


def _report() -> NightlyReport:
    return NightlyReport(generated_at="2026-12-14T21:00:00+00:00", suite=RECO, groups=[
        _group("CLD", [
            _verdict(),
            _verdict(metric="peak_vmem_mb", value=2000.0, severity=Severity.WATCH),
            # A component's verdict: only its group's state carries it.
            _verdict(sub_detector="Pandora", severity=Severity.CONFIRMED),
            # No value to compare.
            _verdict(metric="mean_rss_mb", value=None),
            _verdict(metric="user_cpu_s", value=float("inf")),
        ]),
        _group("IDEA", [
            _verdict(detector="IDEA", label="no_DCH", value=5.0, severity=Severity.CONFIRMED),
            _verdict(detector="IDEA", label="no_DCH", metric="returncode", value=139.0,
                     severity=Severity.FAILURE),
            # A verdict of another run than its group's, as older reports hold.
            _verdict(detector="IDEA", run_id="2026-12-13", run_date="2026-12-12"),
        ], reliable=False),
        _group("SiD", [], k4h_release="key4hep-2026-12-12", run_date="2026-12-12",
               run_id="2026-12-12", reliable=None,
               job_failures=["no run uploaded for 2026-12-14 (latest is 2026-12-12)"]),
    ])


def test_a_summary_reads_back_as_it_was_written():
    stored = json.loads(json.dumps(summarize(_report()), allow_nan=False))
    read = NightSummary.from_json(stored)
    made = NightSummary.of(_report())
    assert read.groups.equals(made.groups)
    assert read.values.equals(made.values)
    assert stored["suite"] == RECO
    assert read.generated_at == made.generated_at == _report().generated_at


def test_every_group_is_kept_with_its_state():
    groups = NightSummary.of(_report()).groups
    assert groups[["detector", "state", "missing_run", "reliable"]].values.tolist() == [
        # The component's confirmed step decides CLD's state.
        ["CLD", "CONFIRMED", False, True],
        ["IDEA", "FAILURE", False, False],
        ["SiD", "FAILURE", True, None],
    ]


def test_values_are_the_whole_runs_metrics_that_have_one():
    values = NightSummary.of(_report()).values
    assert values[["detector", "label", "metric", "severity", "failed"]].values.tolist() == [
        ["CLD", "baseline", "wall_time_s", "OK", False],
        ["CLD", "baseline", "peak_vmem_mb", "WATCH", False],
        ["IDEA", "no_DCH", "wall_time_s", "CONFIRMED", True],
        ["IDEA", "no_DCH", "returncode", "FAILURE", True],
        ["IDEA", "baseline", "wall_time_s", "OK", False],
    ]
    # Each value names the run its verdict measured; its group's columns repeat.
    other = values.iloc[-1]
    assert (other["run_id"], other["release_date"]) == ("2026-12-13", "2026-12-12")
    assert (other["run_date"], other["k4h_release"], other["reliable"]) == (
        "2026-12-14", "key4hep-2026-12-14", False,
    )


def test_the_badge_of_the_states_is_the_badge_of_the_groups():
    report = _report()
    states = NightSummary.of(report).groups["state"]
    assert state_badge(states) == detector_badge(report.groups) == "❌"
    assert state_badge(states[:1]) == detector_badge(report.groups[:1]) == "🔴"
    assert state_badge([]) == detector_badge([]) == "❔"


def test_a_summary_of_another_schema_is_refused():
    stored = summarize(_report())
    with pytest.raises(ValueError):
        NightSummary.from_json({**stored, "schema": summary_mod.SCHEMA + 1})


def test_the_cli_writes_the_summary_beside_its_report(tmp_path):
    report = tmp_path / "2026-12-14" / "report.json"
    report.parent.mkdir()
    report.write_text(json.dumps(to_json(_report())))
    assert summary_mod.main([str(report)]) == 0
    written = json.loads((report.parent / summary_mod.FILENAME).read_text())
    assert written == json.loads(json.dumps(summarize(_report())))


def test_the_cli_leaves_no_summary_of_a_report_it_could_not_read(tmp_path):
    report = tmp_path / "report.json"
    report.write_text("{not json")
    stale = tmp_path / summary_mod.FILENAME
    stale.write_text("{}")
    assert summary_mod.main([str(report)]) == 1
    assert not stale.exists()


def test_the_cli_refuses_a_summary_for_a_report(tmp_path):
    summary = tmp_path / summary_mod.FILENAME
    summary.write_text(json.dumps(summarize(_report())))
    assert summary_mod.main([str(summary)]) == 1
    # Neither read nor removed.
    assert json.loads(summary.read_text()) == json.loads(json.dumps(summarize(_report())))


def test_the_cli_leaves_no_temporary_file(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(to_json(_report())))
    assert summary_mod.main([str(report)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.json", summary_mod.FILENAME]


def test_regressions_keep_every_field_but_the_evidence():
    from k4bench.regression.models import ReleasePoint

    point = ReleasePoint(run_date="2026-12-13", value=100.0)
    step = _verdict(
        sub_detector="Pandora", severity=Severity.CONFIRMED, direction=Direction.UP,
        pct_change=float("inf"), onset_run_id="2026-12-14", onset_run_date="2026-12-14",
        last_accepted_run_id="2026-12-13", last_accepted_run_date="2026-12-13",
        history=(point,),
    )
    report = NightlyReport(generated_at="", groups=[_group("CLD", [_verdict(), step])])
    stored = json.loads(json.dumps(summarize(report), allow_nan=False))
    (read,) = NightSummary.from_json(stored).regressions
    # A component's regression is listed, its evidence left out, and a number
    # JSON cannot hold read back as unknown.
    assert read == dataclasses.replace(step, history=(), pct_change=None)
    assert NightSummary.of(_report()).regressions == tuple(
        dataclasses.replace(v, history=()) for v in _report().regressions
    )


def test_a_regression_column_this_version_does_not_know_is_left_out():
    stored = json.loads(json.dumps(summarize(_report())))
    stored["regressions"]["written_by_a_newer_version"] = [1] * len(
        stored["regressions"]["detector"]
    )
    assert NightSummary.from_json(stored).regressions == NightSummary.of(_report()).regressions


@pytest.mark.parametrize("damage", ["shortened", "emptied", "dropped", "no columns"])
def test_a_regressions_table_that_would_list_fewer_is_refused(damage):
    stored = json.loads(json.dumps(summarize(_report())))
    table = stored["regressions"]
    assert len(table["detector"]) == 2
    if damage == "shortened":
        table["severity"] = []
    elif damage == "emptied":
        table["detector"] = []
    elif damage == "dropped":
        del table["onset_run_id"]
    else:
        stored["regressions"] = {}
    with pytest.raises(ValueError):
        NightSummary.from_json(stored)


def test_a_night_without_regressions_has_an_empty_table():
    report = NightlyReport(generated_at="", groups=[_group("CLD", [_verdict()])])
    stored = json.loads(json.dumps(summarize(report)))
    assert NightSummary.from_json(stored).regressions == ()
