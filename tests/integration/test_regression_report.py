"""End-to-end smoke test for ``.github/scripts/regression_report.py`` and the
``blame_report.py`` sidecar it feeds.

Builds a tiny synthetic run-dir history with the EOS layout and runs the real
CLIs against it (local ``--data-dir`` mode, no network), asserting the shape of
the written ``report.json``/``report.md`` and ``blame.json``.
"""

from __future__ import annotations

import json
import json as _json
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from k4bench.layout import SIM, run_path

_SCRIPTS = Path(__file__).resolve().parents[2] / ".github" / "scripts"
_SCRIPT = _SCRIPTS / "regression_report.py"
_BLAME_SCRIPT = _SCRIPTS / "blame_report.py"
_PLAT = "x86_64-almalinux9-gcc14.2.0-opt"
_LIVE_PLAT = "x86_64-almalinux9-gcc15.2.0-opt"  # not in PLATFORM_SUCCESSORS
_STACK = "key4hep-2026-01-01"
_GEOMETRY = "FCCee/DET/compact/d.xml"


_RUN = "https://github.com/key4hep/k4Bench/actions/runs"


def _write_run(
    run_dir: Path, night: str, wall_time_s: float, stack: str = _STACK,
    run_url: str | None = None, platform: str = _PLAT,
    results: bool = True, run_info: dict | None = None,
) -> None:
    """One run dir; without *results* it is a job that failed before writing
    a result CSV, and *run_info* adds fields to its ``run_info.json``."""
    run_dir.mkdir(parents=True)
    (run_dir / "run_info.json").write_text(json.dumps({
        "date": night, "platform": platform, "k4h_release": stack, "sample": "single_e",
        **({"github_run_url": run_url} if run_url else {}),
        **(run_info or {}),
    }))
    if results:
        (run_dir / "baseline_results.csv").write_text(
            "label,returncode,n_events,wall_time_s,peak_rss_mb,user_cpu_s,events_per_sec\n"
            f"baseline,0,10,{wall_time_s},1024.0,{wall_time_s * 0.98},{10.0 / wall_time_s}\n"
        )
    (run_dir / "machine_info.json").write_text(json.dumps({
        "hostname": "host-a", "cpu_physical_cores": 8, "cpu_logical_cores": 16,
        "load_avg_1m_start": 0.5, "load_avg_1m_end": 0.5,
        "ram_total_gb": 64.0, "ram_available_gb_start": 32.0,
        "ram_available_gb_end": 32.0, "swap_in_pages": 0, "swap_out_pages": 0,
        "thermal_throttle_events": 0,
    }))


def test_regression_report_cli_reports_an_outage_night(tmp_path):
    # The night a fan-out uploads nothing: the newest run on EOS is still the
    # previous night's, so the CLI is told the night and reports every triple
    # as a run that never arrived — not last night's verdicts a second time.
    walls = [100.0] * 10 + [120.0, 120.5]  # a step the outage must not re-send
    d0 = date.fromisoformat("2026-01-01")
    for i, wall in enumerate(walls):
        night = (d0 + timedelta(days=i)).isoformat()
        stack = f"key4hep-{night}"
        _write_run(tmp_path / "data" / run_path(SIM, "DET") / _PLAT / stack / "single_e" / night,
                   night, wall, stack=stack)

    out_dir = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM,
         "--data-dir", str(tmp_path / "data"), "--output-dir", str(out_dir),
         "--night", "2026-01-13"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    data = json.loads((out_dir / "report.json").read_text())
    assert data["night"] == "2026-01-13"
    assert data["summary"]["report_night"] == "2026-01-13"
    assert data["summary"]["n_regressions"] == 0
    assert data["summary"]["has_alertable"] is True
    group, = data["groups"]
    assert group["verdicts"] == []
    assert group["job_failures"] == [
        "no run uploaded for 2026-01-13 (latest is 2026-01-12)"
    ]
    assert "no run uploaded for 2026-01-13" in (out_dir / "report.md").read_text()


def _write_history(
    data_dir: Path, walls: list[float], last: date, run_url: str, platform: str = _PLAT,
) -> None:
    """One triple, one run a night ending on *last*; the newest names *run_url*."""
    d0 = last - timedelta(days=len(walls) - 1)
    for i, wall in enumerate(walls):
        night = (d0 + timedelta(days=i)).isoformat()
        stack = f"key4hep-{night}"
        _write_run(data_dir / run_path(SIM, "DET") / platform / stack / "single_e" / night, night, wall,
                   stack=stack, run_url=run_url if i == len(walls) - 1 else None,
                   platform=platform)


def _run_cli(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM,
         "--data-dir", str(tmp_path / "data"), "--output-dir", str(tmp_path / "out"),
         *args],
        capture_output=True, text=True,
    )


def test_regression_report_cli_covers_the_fanout_that_uploaded(tmp_path):
    # The healthy night: the newest run names the fan-out asking for the report,
    # so the report is that night's, unchanged and undated by any `night` key.
    _write_history(tmp_path / "data", [100.0] * 12, date.fromisoformat("2026-01-12"),
                   run_url=f"{_RUN}/900")
    result = _run_cli(tmp_path, "--fanout-run-id", "900")
    assert result.returncode == 0, result.stderr

    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert "night" not in data
    assert data["summary"]["report_night"] == "2026-01-12"
    group, = data["groups"]
    assert group["job_failures"] == []


def test_regression_report_cli_reports_a_fanout_that_uploaded_nothing(tmp_path):
    # The nightly decision this CLI makes for the workflow: the fan-out that
    # asked for the report made none of its runs, so the report is rebuilt for
    # tonight as an outage — the step last night carried is not re-sent. Tonight
    # is the real clock, so the history ends yesterday on a platform that is not
    # retired, as a real outage's would.
    walls = [100.0] * 10 + [120.0, 120.5]
    yesterday = date.today() - timedelta(days=1)
    _write_history(tmp_path / "data", walls, yesterday, run_url=f"{_RUN}/900",
                   platform=_LIVE_PLAT)
    result = _run_cli(tmp_path, "--fanout-run-id", "901")
    assert result.returncode == 0, result.stderr
    assert "run 901 uploaded no run" in result.stderr

    today = date.today().isoformat()
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert data["night"] == today
    assert data["summary"]["report_night"] == today
    assert data["summary"]["n_regressions"] == 0
    assert data["summary"]["has_alertable"] is True
    group, = data["groups"]
    assert group["verdicts"] == []
    assert group["job_failures"] == [
        f"no run uploaded for {today} (latest is {yesterday.isoformat()})"
    ]


def test_regression_report_cli_publishes_nothing_when_tonight_is_already_reported(tmp_path):
    # A fan-out that uploaded nothing on a day whose runs are already on EOS
    # (another dispatch made them): nothing new to say, and mislabelling the
    # day's report as this fan-out's would republish it. No report, non-zero.
    _write_history(tmp_path / "data", [100.0] * 12, date.today(), run_url=f"{_RUN}/900")
    result = _run_cli(tmp_path, "--fanout-run-id", "901")
    assert result.returncode != 0
    assert "is not newer than the newest run on EOS" in result.stderr
    assert not (tmp_path / "out").exists()


def test_a_pinned_older_release_beside_tonights_run_publishes_no_report(tmp_path):
    # Fan-out 900 benchmarked release 01-12 on 01-12; fan-out 902, a pinned
    # dispatch of release 01-11, ran the same day. Tonight is release 01-12's
    # run, so the night is 900's to report: 902's runs are history of 01-11,
    # and its report job succeeds without writing one.
    _write_history(tmp_path / "data", [100.0] * 12, date.fromisoformat("2026-01-12"),
                   run_url=f"{_RUN}/900")
    stack = "key4hep-2026-01-11"
    _write_run(tmp_path / "data" / run_path(SIM, "DET") / _PLAT / stack / "single_e"
               / "2026-01-12", "2026-01-12", 100.0, stack=stack, run_url=f"{_RUN}/902")

    result = _run_cli(tmp_path, "--fanout-run-id", "902")
    assert result.returncode == 0, result.stderr
    assert "history of those releases" in result.stderr
    assert not (tmp_path / "out" / "report.json").exists()

    # The nightly's own report job still reports the night, naming the
    # pinned run as history rather than as tonight.
    result = _run_cli(tmp_path, "--fanout-run-id", "900")
    assert result.returncode == 0, result.stderr
    group, = json.loads((tmp_path / "out" / "report.json").read_text())["groups"]
    assert group["k4h_release"] == "key4hep-2026-01-12"
    assert group["github_run_url"] == f"{_RUN}/900"
    assert group["history_run_urls"] == [f"{_RUN}/902"]


def test_regression_report_cli_reports_a_fanout_whose_jobs_wrote_no_results(tmp_path):
    # Every job of fan-out 900 failed before writing a result CSV but uploaded
    # its run_info, today. Those runs are the fan-out's: the report is published
    # for today and names the failed config, rather than taken for a fan-out
    # that uploaded nothing — whose outage report is refused while today's runs
    # are on EOS, leaving no report at all.
    today = date.today()
    _write_history(tmp_path / "data", [100.0] * 11, today - timedelta(days=1),
                   run_url=f"{_RUN}/899")
    night = today.isoformat()
    stack = f"key4hep-{night}"
    _write_run(
        tmp_path / "data" / run_path(SIM, "DET") / _PLAT / stack / "single_e" / night,
        night, 0.0, stack=stack, run_url=f"{_RUN}/900", results=False,
        run_info={"configured_labels": ["baseline"], "status": "failed",
                  "xml_path": _GEOMETRY},
    )
    result = _run_cli(tmp_path, "--fanout-run-id", "900")
    assert result.returncode == 0, result.stderr
    assert "uploaded no run" not in result.stderr

    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert data["summary"]["report_night"] == night
    group, = data["groups"]
    assert group["github_run_url"] == f"{_RUN}/900"
    assert group["geometry_path"] == _GEOMETRY
    assert group["job_failures"] == ["config 'baseline' produced no results tonight"]


def test_regression_report_cli_rejects_a_malformed_night(tmp_path):
    # Nights are compared as strings, so `2026-1-13` would both sort after
    # `2026-01-12` and name a new EOS directory; only the canonical form passes.
    _write_history(tmp_path / "data", [100.0] * 12, date.fromisoformat("2026-01-12"),
                   run_url=f"{_RUN}/900")
    result = _run_cli(tmp_path, "--night", "2026-1-13")
    assert result.returncode == 2
    assert "is not a YYYY-MM-DD night" in result.stderr


def test_regression_report_cli_refuses_a_fanout_id_from_the_environment_with_as_of(tmp_path):
    # argparse's exclusive group sees only flags actually given, and the run id
    # also arrives via $K4BENCH_FANOUT_RUN_ID. Unchecked, a backfill's --as-of
    # inside the CI container would find the truncated history uncovered and
    # publish today as an outage.
    _write_history(tmp_path / "data", [100.0] * 12, date.fromisoformat("2026-01-12"),
                   run_url=f"{_RUN}/900")
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM,
         "--data-dir", str(tmp_path / "data"), "--output-dir", str(tmp_path / "out"),
         "--as-of", "2026-01-10"],
        capture_output=True, text=True,
        env={**os.environ, "K4BENCH_FANOUT_RUN_ID": "901"},
    )
    assert result.returncode == 2
    assert "cannot be combined with --as-of or --night" in result.stderr
    assert not (tmp_path / "out").exists()


def test_regression_report_cli_local_mode(tmp_path):
    # 10 steady nights, then a persisting +20% step on the last two → one
    # confirmed wall-time regression in tonight's report.
    walls = [100.0, 100.4, 99.6, 100.2, 99.8, 100.3, 99.7, 100.1, 99.9, 100.0,
             120.0, 120.5]
    d0 = date.fromisoformat("2026-01-01")
    for i, wall in enumerate(walls):
        night = (d0 + timedelta(days=i)).isoformat()
        stack = f"key4hep-{night}"
        _write_run(tmp_path / "data" / run_path(SIM, "DET") / _PLAT / stack / "single_e" / night,
                   night, wall, stack=stack)

    out_dir = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM,
         "--data-dir", str(tmp_path / "data"), "--output-dir", str(out_dir)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    data = json.loads((out_dir / "report.json").read_text())
    summary = data["summary"]
    assert summary["report_night"] == "2026-01-12"
    assert summary["n_detectors"] == 1
    assert summary["has_alertable"] is True
    assert summary["n_regressions"] >= 1
    confirmed = [
        v for g in data["groups"] for v in g["verdicts"]
        if v["severity"] == "CONFIRMED" and v["direction"] == "UP"
    ]
    assert any(v["metric"] == "wall_time_s" for v in confirmed)

    md = (out_dir / "report.md").read_text()
    # The report.md artifact is the email's Markdown body: a "12 Jan 2026" header,
    # the Needs-attention / detailed hierarchy, and a NEW status for the fresh
    # confirmation.
    assert "k4Bench nightly report — 12 Jan 2026" in md
    assert "Needs attention" in md
    assert "NEW" in md


def _wall_time_verdict(report: dict) -> dict:
    """The single ``wall_time_s`` verdict of a one-triple report."""
    (group,) = report["groups"]
    (verdict,) = [v for v in group["verdicts"] if v["metric"] == "wall_time_s"]
    return verdict


def test_as_of_reproduces_each_night_of_a_rebenchmarked_release(tmp_path):
    # Ten steady single-night releases, then release 2026-01-11 benchmarked on
    # two nights at a +20% level. `as_of` reproduces each night's report from
    # the same tree, and the release's nights agree: the first strike is a
    # WATCH, the rerun of the same binary confirms it against the same frozen
    # baseline — the semantics the historical backfill replays.
    from k4bench.regression.render import to_json
    from k4bench.regression.report_builder import build_nightly_report_local

    steady = [100.0, 100.4, 99.6, 100.2, 99.8, 100.3, 99.7, 100.1, 99.9, 100.0]
    d0 = date.fromisoformat("2026-01-01")
    root = tmp_path / "data" / run_path(SIM, "DET") / _PLAT
    for i, wall in enumerate(steady):
        night = (d0 + timedelta(days=i)).isoformat()
        stack = f"key4hep-{night}"
        _write_run(root / stack / "single_e" / night, night, wall, stack=stack)
    rerun_stack = "key4hep-2026-01-11"
    _write_run(root / rerun_stack / "single_e" / "2026-01-11", "2026-01-11",
               120.0, stack=rerun_stack)
    _write_run(root / rerun_stack / "single_e" / "2026-01-12", "2026-01-12",
               120.5, stack=rerun_stack)

    data_dir = str(tmp_path / "data")
    first = to_json(build_nightly_report_local(data_dir, SIM, as_of="2026-01-11"))
    second = to_json(build_nightly_report_local(data_dir, SIM, as_of="2026-01-12"))
    full = to_json(build_nightly_report_local(data_dir, SIM))

    assert first["summary"]["report_night"] == "2026-01-11"
    watch = _wall_time_verdict(first)
    assert watch["severity"] == "WATCH"

    assert second["summary"]["report_night"] == "2026-01-12"
    confirmed = _wall_time_verdict(second)
    assert confirmed["severity"] == "CONFIRMED"
    assert confirmed["onset_run_id"] == "2026-01-11"
    assert confirmed["last_accepted_run_id"] == "2026-01-10"
    # Both nights of the release were judged against the same frozen baseline.
    assert confirmed["baseline_median"] == watch["baseline_median"]
    assert confirmed["baseline_mad"] == watch["baseline_mad"]

    # `as_of` at the newest run is exactly the unfiltered nightly build.
    full.pop("generated_at"), second.pop("generated_at")
    assert full == second


def test_rerun_of_an_older_release_still_gets_tonights_verdict(tmp_path):
    # An older release re-benchmarked *after* a newer one exists sorts into
    # its own release's group, before the newer releases' verdicts — so
    # tonight's verdict is not the series' last element. It must still land
    # in tonight's report as a judged verdict, not fall through to the
    # unjudged-value fallback.
    from k4bench.regression.render import to_json
    from k4bench.regression.report_builder import build_nightly_report_local

    steady = [100.0, 100.4, 99.6, 100.2, 99.8, 100.3, 99.7, 100.1, 99.9,
              100.0, 100.2, 99.8]
    d0 = date.fromisoformat("2026-01-01")
    root = tmp_path / "data" / run_path(SIM, "DET") / _PLAT
    for i, wall in enumerate(steady):
        night = (d0 + timedelta(days=i)).isoformat()
        stack = f"key4hep-{night}"
        _write_run(root / stack / "single_e" / night, night, wall, stack=stack)
    # Re-benchmark the day-8 release four days after the day-12 one ran.
    _write_run(root / "key4hep-2026-01-08" / "single_e" / "2026-01-16",
               "2026-01-16", 100.1, stack="key4hep-2026-01-08")

    report = to_json(build_nightly_report_local(str(tmp_path / "data"), SIM))
    assert report["summary"]["report_night"] == "2026-01-16"
    verdict = _wall_time_verdict(report)
    assert verdict["run_id"] == "2026-01-16"
    assert verdict["severity"] == "OK"
    assert "not judged" not in verdict["reason"]


_K4GEO = "https://github.com/key4hep/k4geo.git"
_DD4HEP = "https://github.com/AIDASoft/DD4hep.git"


def _write_run_with_provenance(
    run_dir: Path, night: str, stack: str, wall_time_s: float, k4geo_commit: str
) -> None:
    """Like :func:`_write_run` but under an explicit release *stack* and carrying
    a ``k4h_packages`` map — so a step across a release boundary produces a real
    ``(baseline, onset]`` blame window over changed provenance."""
    run_dir.mkdir(parents=True)
    (run_dir / "run_info.json").write_text(json.dumps({
        "date": night, "platform": _PLAT, "k4h_release": stack, "sample": "single_e",
        "xml_path": _GEOMETRY,
        "k4h_packages": {
            "k4geo": {"commit": k4geo_commit, "version": "develop", "repo_url": _K4GEO},
            "dd4hep": {"commit": "d" * 40, "version": "develop", "repo_url": _DD4HEP},
        },
    }))
    (run_dir / "baseline_results.csv").write_text(
        "label,returncode,n_events,wall_time_s,peak_rss_mb,user_cpu_s,events_per_sec\n"
        f"baseline,0,10,{wall_time_s},1024.0,{wall_time_s * 0.98},{10.0 / wall_time_s}\n"
    )
    # Per-region timing, as the k4BenchRegionTimingAction plugin writes it. The
    # HCAL carries the whole step and the ECAL stays flat, so the decomposition
    # the ranker is shown has something to say; event 0 is the warm-up every
    # reader of this file drops.
    hcal = wall_time_s / 100.0
    (run_dir / "baseline_regions.json").write_text(json.dumps({
        "event_numbers": [0, 1, 2],
        "event_wall_seconds": [9.9, 1.0, 1.0],
        "event_region_sum_seconds": [9.9, 1.0, 1.0],
        "event_unaccounted_seconds": [0.0, 0.0, 0.0],
        "indexed_top_level_detectors": ["ECAL", "HCAL"],
        "at_location_seconds": [
            {"ECAL": 99.0, "HCAL": 99.0},
            {"ECAL": 0.5, "HCAL": hcal},
            {"ECAL": 0.5, "HCAL": hcal},
        ],
        "by_birth_seconds": [{"ECAL": 0.5, "HCAL": hcal} for _ in range(3)],
    }))
    (run_dir / "machine_info.json").write_text(json.dumps({
        "hostname": "host-a", "cpu_physical_cores": 8, "cpu_logical_cores": 16,
        "load_avg_1m_start": 0.5, "load_avg_1m_end": 0.5,
        "ram_total_gb": 64.0, "ram_available_gb_start": 32.0,
        "ram_available_gb_end": 32.0, "swap_in_pages": 0, "swap_out_pages": 0,
        "thermal_throttle_events": 0,
    }))


def test_blame_report_cli_local_mode(tmp_path):
    # 10 steady nights, one release per night (k4geo commit A throughout), then
    # a persisting +20% step on two nights that measured a *new* release,
    # 2026-01-11 (k4geo commit C). The confirmed wall-time regression's window
    # is therefore (2026-01-10, 2026-01-11], across which only k4geo moved.
    data_dir = tmp_path / "data"
    d0 = date.fromisoformat("2026-01-01")
    for i in range(10):
        night = (d0 + timedelta(days=i)).isoformat()
        wall = 100.0 + (0.4 if i % 2 else -0.4)
        stack = f"key4hep-{night}"
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / stack / "single_e" / night,
            night, stack, wall, "a" * 40,
        )
    for i, night in enumerate(("2026-01-11", "2026-01-12")):
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / "key4hep-2026-01-11" / "single_e" / night,
            night, "key4hep-2026-01-11", 120.0 + i * 0.5, "c" * 40,
        )

    out_dir = tmp_path / "out"
    assert subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM, "--data-dir", str(data_dir),
         "--output-dir", str(out_dir)],
        capture_output=True, text=True,
    ).returncode == 0

    # No GITHUB_TOKEN in the environment → diffs only, no network. Explicitly
    # stripped so a token set in CI can't turn this offline test into a live one.
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_TOKEN"}
    result = subprocess.run(
        [sys.executable, str(_BLAME_SCRIPT),
         "--report", str(out_dir / "report.json"),
         "--output-dir", str(out_dir),
         "--data-dir", str(data_dir)],
        capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stderr

    blame = json.loads((out_dir / "blame.json").read_text())
    assert blame["report_night"] == "2026-01-12"
    entries = [e for e in blame["entries"] if e["metric"] == "wall_time_s"]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["base_release"] == "2026-01-10"
    assert entry["onset_release"] == "2026-01-11"
    assert entry["n_unchanged"] == 1  # dd4hep held still
    repos = {r["package"]: r for r in entry["repos"]}
    assert set(repos) == {"k4geo"}    # only k4geo moved
    assert repos["k4geo"]["base_commit"] == "a" * 40
    assert repos["k4geo"]["head_commit"] == "c" * 40
    assert repos["k4geo"]["compare_url"]  # diff link recorded even without a token
    assert repos["k4geo"]["candidates"] == []  # no PRs resolved without GitHub


def test_blame_report_removes_stale_sidecar_when_nothing_is_attributable(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"generated_at": "x", "groups": []}))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stale = out_dir / "blame.json"
    stale.write_text('{"stale": true}')
    env = {
        k: v for k, v in os.environ.items()
        if k not in {
            "GITHUB_TOKEN", "K4BENCH_LLM_URL", "K4BENCH_LLM_MODEL",
            "K4BENCH_LLM_API_KEY",
        }
    }
    result = subprocess.run(
        [sys.executable, str(_BLAME_SCRIPT), "--report", str(report_path),
         "--output-dir", str(out_dir)],
        capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stderr
    assert not stale.exists()


def _load_script(path):
    """Import a ``.github/scripts`` CLI by file path. Registering it in
    ``sys.modules`` before exec is required so its module-level ``@dataclass``
    can resolve its own module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _unread(detector: str, night: str = "") -> object:
    from k4bench.regression.models import UNREAD_FAILURE, RunGroupReport
    return RunGroupReport(
        detector=detector, platform=_PLAT, sample="single_e", k4h_release="",
        run_date=night, run_id=night,
        job_failures=[f"{UNREAD_FAILURE} its runs could not be read from EOS — "
                      "504 for url: https://eos.invalid/%2B"],
    )


def test_regression_report_refuses_a_report_that_read_no_run():
    from k4bench.regression.models import NightlyReport, RunGroupReport

    cli = _load_script(_SCRIPT)
    with pytest.raises(SystemExit, match="none of the 2 triple"):
        cli.require_a_read(NightlyReport("", [_unread("DET"), _unread("OTHER")]))
    ran = RunGroupReport(
        detector="OTHER", platform=_PLAT, sample="single_e", k4h_release=_STACK,
        run_date="2026-01-12", run_id="2026-01-12",
    )
    cli.require_a_read(NightlyReport("", [_unread("DET", "2026-01-12"), ran]))
    cli.require_a_read(NightlyReport("", []))  # nothing to read is not a failed read


def _fanout_cli(tmp_path, monkeypatch, first, outage=None):
    """``main`` for fan-out 900 over a fake remote build: *first* is what it
    builds, *outage* what a rebuild for tonight (2026-01-13) builds."""
    from k4bench.regression import report_builder
    from k4bench.regression.report_builder import ReportReads

    cli = _load_script(_SCRIPT)
    monkeypatch.setattr(cli, "tonight", lambda: "2026-01-13")
    builds = []

    def build(data_url, suite, cache_dir, *, as_of, reads, night):
        assert isinstance(reads, ReportReads)
        builds.append((night, reads))
        return first if night is None else outage

    monkeypatch.setattr(report_builder, "build_nightly_report", build)
    out = tmp_path / "out"

    def run():
        return cli.main([
            "--suite", SIM, "--data-url", "https://eos.invalid",
            "--output-dir", str(out), "--fanout-run-id", "900",
        ])
    return run, builds, out / "report.json"


def _ran(run: int, night: str = "2026-01-12", **kwargs) -> object:
    from k4bench.regression.models import RunGroupReport
    return RunGroupReport(
        detector=kwargs.pop("detector", "OTHER"), platform=_PLAT, sample="single_e",
        k4h_release=_STACK, run_date=night, run_id=night,
        github_run_url=f"{_RUN}/{run}", **kwargs,
    )


def test_regression_report_publishes_a_report_that_covers_the_fanout(tmp_path, monkeypatch):
    from k4bench.regression.models import NightlyReport

    first = NightlyReport("", [_ran(900, "2026-01-13"), _unread("DET")])
    run, builds, written = _fanout_cli(tmp_path, monkeypatch, first)
    assert run() == 0
    assert [night for night, _ in builds] == [None]
    assert _json.loads(written.read_text())["summary"]["report_night"] == "2026-01-13"


def test_regression_report_reports_an_outage_when_every_triple_read_and_none_covers(
    tmp_path, monkeypatch,
):
    from k4bench.regression.models import NightlyReport

    first = NightlyReport("", [_ran(800)])
    outage = NightlyReport("", [_ran(800, job_failures=[
        "no run uploaded for 2026-01-13 (latest is 2026-01-12)"])], night="2026-01-13")
    run, builds, written = _fanout_cli(tmp_path, monkeypatch, first, outage)
    assert run() == 0
    assert [night for night, _ in builds] == [None, "2026-01-13"]
    # The rebuild reads within the same bound as the first build.
    assert builds[0][1] is builds[1][1]
    assert _json.loads(written.read_text())["night"] == "2026-01-13"


@pytest.mark.parametrize("history_urls", [(), (f"{_RUN}/900",)])
def test_regression_report_publishes_nothing_when_unread_triples_leave_coverage_unknown(
    tmp_path, monkeypatch, history_urls,
):
    from k4bench.regression.models import NightlyReport

    # An unread triple may hold a nightly run even when the fan-out also
    # appears in another triple's history.
    first = NightlyReport("", [
        _ran(800, history_run_urls=history_urls), _unread("DET", "2026-01-12"),
    ])
    run, builds, written = _fanout_cli(tmp_path, monkeypatch, first)
    with pytest.raises(SystemExit, match="Re-run the report job"):
        run()
    assert [night for night, _ in builds] == [None]  # no outage rebuild
    assert not written.exists()


def test_regression_report_annotates_each_triple_it_could_not_read(capsys):
    from k4bench.regression.models import NightlyReport, RunGroupReport

    cli = _load_script(_SCRIPT)
    ran = RunGroupReport(
        detector="OTHER", platform=_PLAT, sample="single_e", k4h_release=_STACK,
        run_date="2026-01-12", run_id="2026-01-12",
        job_failures=["config 'baseline' produced no results tonight"],
    )
    cli.annotate_unread(NightlyReport("", [_unread("DET", "2026-01-12"), ran]))
    assert capsys.readouterr().out.splitlines() == [
        f"::warning title=Not judged::DET/{_PLAT}/single_e: not judged: its runs could "
        "not be read from EOS — 504 for url: https://eos.invalid/%252B"
    ]


def test_blame_report_refuses_incomplete_configured_ranking(tmp_path, monkeypatch):
    from k4bench.blame import builder as builder_mod
    from k4bench.blame import rank as rank_mod
    from k4bench.blame.models import BlameEntry, BlameReport, CandidatePR, RepoBlame

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"generated_at": "x", "groups": []}))
    incomplete = BlameReport("g", "2026-01-12", entries=(BlameEntry(
        detector="DET", platform=_PLAT, sample="single_e", label="baseline",
        metric="wall_time_s", sub_detector=None, base_release="2026-01-01",
        onset_release="2026-01-11", repos=(RepoBlame(
            package="k4geo", repo="key4hep/k4geo", base_commit="a" * 40,
            head_commit="c" * 40, compare_url=None, status="changed",
            candidates=(CandidatePR(
                repo="key4hep/k4geo", number=1, title="PR", author="alice",
                url="u", score=90.0, description="",
            ),),
        ),),
    ),))
    monkeypatch.setattr(builder_mod, "build_blame_report", lambda *a, **k: incomplete)
    monkeypatch.setattr(rank_mod, "ranker_from_env", lambda: object())
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    blame_cli = _load_script(_BLAME_SCRIPT)
    out_dir = tmp_path / "out"
    assert blame_cli.main([
        "--report", str(report_path), "--output-dir", str(out_dir),
    ]) == 1
    assert not (out_dir / "blame.json").exists()


def test_blame_report_logs_the_model_and_token_floor_of_the_ranker_s_client(
    tmp_path, monkeypatch, capsys,
):
    # The model and max_tokens live on the ranker's chat client, not on the
    # ranker: reading them off the ranker logged "provider default".
    from types import SimpleNamespace

    from k4bench.blame import builder as builder_mod
    from k4bench.blame import rank as rank_mod
    from k4bench.blame.models import BlameReport

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"generated_at": "x", "groups": []}))
    ranker = SimpleNamespace(client=SimpleNamespace(model="some/model", max_tokens=16384))
    monkeypatch.setattr(rank_mod, "ranker_from_env", lambda: ranker)
    monkeypatch.setattr(
        builder_mod, "build_blame_report", lambda *a, **k: BlameReport("g", "2026-01-12"),
    )
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    blame_cli = _load_script(_BLAME_SCRIPT)
    # The CLI installs its own root handler (basicConfig force=True) on stderr.
    blame_cli.main(["--report", str(report_path), "--output-dir", str(tmp_path / "out")])
    assert "ranking with model some/model (initial max_tokens=16384)" in capsys.readouterr().err


def test_blame_report_reads_provenance_from_the_runs_the_report_fetched_in_part(
    tmp_path, monkeypatch,
):
    # The report build fetches each run's records below the cache's subset
    # tree; provenance read from there needs no WebEOS fallback.
    from k4bench.blame import builder as builder_mod
    from k4bench.blame import rank as rank_mod
    from k4bench.blame.models import BlameReport
    from k4bench.remote import SUBSET_TREE

    cache = tmp_path / "cache"
    run = cache / SUBSET_TREE / run_path(SIM, "DET", _PLAT, _STACK, "single_e", "2026-01-02")
    run.mkdir(parents=True)
    (run / "run_info.json").write_text(json.dumps({
        "commit_sha": "abc123", "github_run_url": f"{_RUN}/7",
        "k4h_packages": {"k4geo": {"version": "v1"}},
    }))
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"generated_at": "x", "suite": SIM, "groups": []}))
    lookups = {}

    def build(report, **kwargs):
        lookups.update(kwargs)
        return BlameReport("g", "2026-01-12")

    monkeypatch.setattr(builder_mod, "build_blame_report", build)
    monkeypatch.setattr(rank_mod, "ranker_from_env", lambda: None)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    blame_cli = _load_script(_BLAME_SCRIPT)
    blame_cli.main([
        "--report", str(report_path), "--output-dir", str(tmp_path / "out"),
        "--cache-dir", str(cache),
    ])
    release = _STACK.removeprefix("key4hep-")
    assert lookups["k4bench_commit_for_run"](
        "DET", _PLAT, release, "single_e", "2026-01-02",
    ) == ("abc123", f"{_RUN}/7")
    assert lookups["packages_for_release"](_PLAT, release) == {"k4geo": {"version": "v1"}}


def test_blame_report_with_ranker_over_local_tree(tmp_path, monkeypatch):
    # Same tree as above, but this time we run the *builder* in-process with a
    # fake GitHub resolution and a fake ranker — proving the whole chain (real
    # report build → real provenance read from the tree → diff → ranking →
    # serialized blame.json carries per-PR scores) with no network.
    data_dir = tmp_path / "data"
    d0 = date.fromisoformat("2026-01-01")
    for i in range(10):
        night = (d0 + timedelta(days=i)).isoformat()
        wall = 100.0 + (0.4 if i % 2 else -0.4)
        stack = f"key4hep-{night}"
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / stack / "single_e" / night,
            night, stack, wall, "a" * 40,
        )
    for i, night in enumerate(("2026-01-11", "2026-01-12")):
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / "key4hep-2026-01-11" / "single_e" / night,
            night, "key4hep-2026-01-11", 120.0 + i * 0.5, "c" * 40,
        )

    out_dir = tmp_path / "out"
    assert subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM, "--data-dir", str(data_dir),
         "--output-dir", str(out_dir)],
        capture_output=True, text=True,
    ).returncode == 0

    from k4bench.blame.builder import build_blame_report, night
    from k4bench.blame.github import GitHubClient, RepoResolution
    from k4bench.blame.models import CandidatePR
    from k4bench.blame.rank import Ranking, RankResult, StepAssessment
    from k4bench.regression.render import from_json as report_from_json

    # Provenance from the local tree, via the real CLI helpers (no network).
    # The tree's runs record no harness commit, so the run-keyed lookup answers
    # ``None`` throughout — the injected-but-unreadable path must behave
    # exactly like the not-injected one.
    blame_cli = _load_script(_BLAME_SCRIPT)
    packages_for_release = blame_cli._make_packages_for_release(
        [str(data_dir)], SIM, None, {_PLAT: ["DET"]}
    )
    k4bench_commit_for_run = blame_cli._make_k4bench_commit_for_run(
        [str(data_dir)], SIM, None
    )

    def fake_resolve(client, slug, base, head):
        return RepoResolution(
            candidates=[CandidatePR(
                repo=slug, number=1234, title="Lower the step limit", author="alice",
                url=f"https://github.com/{slug}/pull/1234",
            )],
            patches={1234: "@@ -1 +1 @@\n+ more steps"},
        )
    monkeypatch.setattr(night, "resolve_repo_prs", fake_resolve)

    class _FakeRanker:
        def rank(self, request):
            scored = {
                (c.repo, c.number): Ranking(88.0, "raises the tracker step count")
                for c in request.candidates
            }
            scored[("key4hep/ghost", 999)] = Ranking(100.0, "invented")  # must vanish
            return RankResult(
                rankings=scored,
                assessment=StepAssessment("real_change", "the level held"),
            )

    report = report_from_json(json.loads((out_dir / "report.json").read_text()))
    blame = build_blame_report(
        report, packages_for_release=packages_for_release,
        k4bench_commit_for_run=k4bench_commit_for_run,
        github=GitHubClient(), ranker=_FakeRanker(),
    )
    (out_dir / "blame.json").write_text(json.dumps(blame.to_json(), indent=2))

    data = json.loads((out_dir / "blame.json").read_text())
    entry = next(e for e in data["entries"] if e["metric"] == "wall_time_s")
    cand = entry["repos"][0]["candidates"][0]
    assert cand["number"] == 1234
    assert cand["score"] == 88.0
    assert cand["description"] == "raises the tracker step count"
    # The ranker's read of the movement rides on the entry, shared by every
    # metric of the rank group, and survives the round trip to disk.
    assert entry["assessment"] == {"verdict": "real_change", "reason": "the level held"}
    assert "patch" not in cand  # the transient diff is never persisted
    all_numbers = {
        c["number"] for e in data["entries"] for r in e["repos"] for c in r["candidates"]
    }
    assert 999 not in all_numbers  # the invented PR was dropped


def test_local_run_commit_reads_the_exact_run_and_nothing_else(tmp_path):
    # The run-keyed harness lookup names one run_info.json — a sibling group
    # that ran the same night at a different commit (a manual dispatch, a
    # partial re-run) must never answer for this group's run.
    blame_cli = _load_script(_BLAME_SCRIPT)
    run_url = "https://github.com/key4hep/k4Bench/actions/runs/1"
    mine = tmp_path / run_path(SIM, "DET") / _PLAT / "key4hep-2026-01-01" / "single_e" / "2026-01-02"
    mine.mkdir(parents=True)
    (mine / "run_info.json").write_text(json.dumps(
        {"commit_sha": "a" * 40, "github_run_url": run_url}
    ))
    sibling = tmp_path / run_path(SIM, "DET2") / _PLAT / "key4hep-2026-01-01" / "single_e" / "2026-01-02"
    sibling.mkdir(parents=True)
    (sibling / "run_info.json").write_text(json.dumps({"commit_sha": "b" * 40}))

    assert blame_cli._local_run_commit(
        [str(tmp_path)], SIM, "DET", _PLAT, "2026-01-01", "single_e", "2026-01-02"
    ) == ("a" * 40, run_url)
    # An absent run, and a run that predates commit capture, both answer None.
    assert blame_cli._local_run_commit(
        [str(tmp_path)], SIM, "DET", _PLAT, "2026-01-01", "single_e", "2026-01-03"
    ) is None
    (mine / "run_info.json").write_text(json.dumps({"date": "2026-01-02"}))
    assert blame_cli._local_run_commit(
        [str(tmp_path)], SIM, "DET", _PLAT, "2026-01-01", "single_e", "2026-01-02"
    ) is None


def test_the_whole_evidence_chain_reaches_the_cross_configuration_review(
    tmp_path, monkeypatch
):
    """report.json → blame.json → the reviewing model's request, over a local tree.

    The pieces are each unit-tested, but the chain is where they have failed
    before: a field written by the report build and never parsed back, or an
    evidence map the sidecar carries and the second pass never reads, is
    invisible to every test that stops at one module. This walks the whole path
    the nightly job walks and asserts on what the *reviewer* is finally handed.
    """
    data_dir = tmp_path / "data"
    d0 = date.fromisoformat("2026-01-01")
    # Ten steady nights on one release, then a persisting step on a new one:
    # the same shape the blame CLI test uses, so the window is
    # (2026-01-10, 2026-01-11] with only k4geo moving across it.
    for i in range(10):
        night = (d0 + timedelta(days=i)).isoformat()
        wall = 100.0 + (0.4 if i % 2 else -0.4)
        stack = f"key4hep-{night}"
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / stack / "single_e" / night,
            night, stack, wall, "a" * 40,
        )
    for i, night in enumerate(("2026-01-11", "2026-01-12")):
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / "key4hep-2026-01-11" / "single_e" / night,
            night, "key4hep-2026-01-11", 120.0 + i * 0.5, "c" * 40,
        )

    out_dir = tmp_path / "out"
    assert subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM, "--data-dir", str(data_dir),
         "--output-dir", str(out_dir)],
        capture_output=True, text=True,
    ).returncode == 0

    from k4bench.blame.builder import build_blame_report, night
    from k4bench.blame.attribute import Attribution, StepAssessment as ReviewAssessment
    from k4bench.blame.comment import CommentPolicy, build_comments, select
    from k4bench.blame.github import GitHubClient, RepoResolution
    from k4bench.blame.models import CandidatePR
    from k4bench.blame.rank import Ranking, RankResult, StepAssessment
    from k4bench.regression.render import from_json as report_from_json

    report = report_from_json(json.loads((out_dir / "report.json").read_text()))

    # ── What the report itself carried through its own JSON ──────────────────
    confirmed = next(v for v in report.regressions if v.metric == "wall_time_s")
    assert confirmed.history, "a confirmed verdict must carry its release tail"
    assert confirmed.history[-1].hosts[0].name == "host-a"
    assert report.groups[0].geometry_path == _GEOMETRY
    hcal = next(d for d in confirmed.region_deltas if d.region == "HCAL")
    assert hcal.delta > 0.15  # the HCAL absorbed the step; the ECAL did not
    assert all(abs(d.delta) < 0.01 for d in confirmed.region_deltas if d.region == "ECAL")

    blame_cli = _load_script(_BLAME_SCRIPT)
    packages_for_release = blame_cli._make_packages_for_release(
        [str(data_dir)], SIM, None, {_PLAT: ["DET"]}
    )
    monkeypatch.setattr(night, "resolve_repo_prs", lambda *a, **k: RepoResolution(
        candidates=[CandidatePR(
            repo="key4hep/k4geo", number=1234, title="Lower the step limit",
            author="alice", url="https://github.com/key4hep/k4geo/pull/1234",
            merged_at="2026-01-11T00:00:00Z", files=("src/stepping.cpp",),
        )],
        patches={1234: "@@ -1 +1 @@\n+ more steps"},
        bodies={1234: "Raises the step limit; expect the HCAL to cost more."},
    ))

    seen: list = []

    class _Ranker:
        def rank(self, request):
            seen.append(request)
            return RankResult(
                rankings={
                    (c.repo, c.number): Ranking(88.0, "raises the step count")
                    for c in request.candidates
                },
                assessment=StepAssessment("real_change", "the level held"),
            )

    blame = build_blame_report(
        report, packages_for_release=packages_for_release,
        github=GitHubClient(), ranker=_Ranker(),
    )

    # ── What the *ranker* was shown, over the real tree ──────────────────────
    step = seen[0].metrics[0]
    assert step.history is not None and step.regions
    assert seen[0].geometry_tree == _GEOMETRY
    assert seen[0].candidates[0].body.startswith("Raises the step limit")
    # Every night here ran on one release, so each boundary of the tail is a
    # real, read boundary — the evidence a model needs to calibrate the step.
    assert any(p.packages_changed is not None for p in step.history.points)

    # ── Through blame.json, into the reviewer's request ──────────────────────
    round_tripped = type(blame).from_json(json.loads(json.dumps(blame.to_json())))
    plans = select(
        report, round_tripped,
        CommentPolicy.from_config({"repos": {"sim": ["key4hep/k4geo"]}, "min_score": 80}, "sim"),
    )
    assert plans, "the window should warrant a comment"

    reviewed: list = []

    class _Reviewer:
        def attribute(self, request):
            reviewed.append(request)
            return Attribution(
                summary="The HCAL carries the step and IDEA did not move.",
                likelihoods={f.id: 90.0 for f in request.regressions},
                assessment=ReviewAssessment("real_change", "held"),
            )

    build_comments(
        plans, attributor=_Reviewer(),
        patch_for=lambda _r, _n: "@@\n+ more steps",
        body_for=lambda _r, _n: "Raises the step limit; expect the HCAL to cost more.",
        dashboard_url="https://dash.example", min_score=80,
    )
    fact = next(
        f for f in reviewed[0].regressions if f.metric == "wall_time_s"
    )
    # The two things a component test cannot see: the boundary counts the ranker
    # measured, and the region breakdown the report build computed, both
    # surviving the sidecar and reaching the pass that decides the comment.
    assert any(p.packages_changed is not None for p in fact.history.points)
    assert any(d.region == "HCAL" for d in fact.regions)
    assert reviewed[0].body.startswith("Raises the step limit")


class _ScriptedLLM:
    """A chat-completions endpoint whose replies are computed from the prompt.

    Scripted rather than fixed because the first reply has to *name* a boundary
    id the application generated: hard-coding one would test a number this test
    itself invented, and the whole protocol is that the model may only echo what
    it was actually offered."""

    def __init__(self, want: str):
        self.want = want          # the boundary window to ask about
        self.prompts: list[str] = []

    def post(self, url, json=None, headers=None, timeout=None):
        import re

        prompt = json["messages"][1]["content"]
        self.prompts.append(prompt)
        if len(self.prompts) == 1:
            match = re.search(rf"\[(h\d+)\] {re.escape(self.want)}", prompt)
            assert match, f"no requestable boundary for {self.want} in the offer"
            reply = _json.dumps({"historical_evidence_request": {
                "boundary_ids": [match.group(1)], "packages": ["k4geo"],
                "reason": "an earlier step of the same shape entered here",
            }})
        else:
            reply = _json.dumps({
                "step_assessment": {"verdict": "real_change", "reason": "held"},
                "rankings": [{
                    "repo": "key4hep/k4geo", "pr": 1234, "likelihood": 88,
                    "reason": "raises the step count, exactly as the analogue did",
                }],
            })
        return _FakeLLMResponse({
            "choices": [{"message": {"content": reply}, "finish_reason": "stop"}]
        })


class _FakeLLMResponse:
    def __init__(self, body):
        self._body = body
        self.status_code = 200
        self.headers: dict = {}

    def raise_for_status(self):
        return None

    def json(self):
        return self._body


def test_historical_evidence_travels_from_provenance_to_the_public_review(
    tmp_path, monkeypatch
):
    """report.json → boundary index → retrieval request → bounded GitHub
    evidence → ranking → blame.json references → the reviewer's request.

    The one chain no component test can see. Each hop drops something the next
    needs — an index built from a tail the report wrote, a reference persisted
    without the patch it was read from, a re-fetch that has to find the same
    pull request again — and a break anywhere in it degrades silently into "the
    model simply never asked".
    """
    data_dir = tmp_path / "data"
    d0 = date.fromisoformat("2026-01-01")
    # Ten steady nights, each on its own release. k4geo advances once in the
    # middle of the tail — that older boundary is the only one with code to
    # retrieve — and again into the release the step appears on.
    for i in range(10):
        night = (d0 + timedelta(days=i)).isoformat()
        stack = f"key4hep-{night}"
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / stack / "single_e" / night,
            night, stack, 100.0 + (0.4 if i % 2 else -0.4),
            ("a" if i < 5 else "b") * 40,
        )
    for i, night in enumerate(("2026-01-11", "2026-01-12")):
        _write_run_with_provenance(
            data_dir / run_path(SIM, "DET") / _PLAT / "key4hep-2026-01-11" / "single_e" / night,
            night, "key4hep-2026-01-11", 120.0 + i * 0.5, "c" * 40,
        )

    out_dir = tmp_path / "out"
    assert subprocess.run(
        [sys.executable, str(_SCRIPT), "--suite", SIM, "--data-dir", str(data_dir),
         "--output-dir", str(out_dir)],
        capture_output=True, text=True,
    ).returncode == 0

    from k4bench.blame.builder import build_blame_report, night
    from k4bench.blame.attribute import Attribution, StepAssessment as ReviewAssessment
    from k4bench.blame.comment import CommentPolicy, build_comments, select
    from k4bench.blame.attribute import build_user_prompt
    from k4bench.blame.github import GitHubClient, RepoResolution
    from k4bench.blame.llm import ChatClient
    from k4bench.blame.models import BlameReport, CandidatePR
    from k4bench.blame.rank import OpenAICompatRanker
    from k4bench.regression.render import from_json as report_from_json

    report = report_from_json(json.loads((out_dir / "report.json").read_text()))

    _CURRENT = "@@ -1 +1 @@\n+ more steps in the current window"
    _ANALOGUE = "@@ -9 +9 @@\n+ the earlier HCAL material change"

    def resolve(client, slug, base, head):
        """The current window's range and the older boundary's, kept apart."""
        if (base, head) == ("b" * 40, "c" * 40):
            return RepoResolution(
                candidates=[CandidatePR(
                    repo=slug, number=1234, title="Lower the step limit",
                    author="alice", url="https://github.com/key4hep/k4geo/pull/1234",
                    merged_at="2026-01-11T00:00:00Z", files=("src/stepping.cpp",),
                    additions=8, deletions=2,
                )],
                patches={1234: _CURRENT},
                bodies={1234: "Raises the step limit."},
            )
        assert (base, head) == ("a" * 40, "b" * 40), f"unexpected range {base}..{head}"
        return RepoResolution(
            candidates=[CandidatePR(
                repo=slug, number=777, title="Adjust HCAL material",
                author="bob", url="https://github.com/key4hep/k4geo/pull/777",
                merged_at="2026-01-06T00:00:00Z",
                files=("FCCee/ALLEGRO/compact/hcal.xml",),
                additions=12, deletions=4,
            )],
            patches={777: _ANALOGUE},
            bodies={777: "Denser HCAL absorber; expect a little more time."},
        )
    monkeypatch.setattr(night, "resolve_repo_prs", resolve)

    blame_cli = _load_script(_BLAME_SCRIPT)
    packages_for_release = blame_cli._make_packages_for_release(
        [str(data_dir)], SIM, None, {_PLAT: ["DET"]}
    )
    llm = _ScriptedLLM(want="2026-01-05 → 2026-01-06")
    blame = build_blame_report(
        report, packages_for_release=packages_for_release, github=GitHubClient(),
        ranker=OpenAICompatRanker(client=ChatClient(
            url="https://llm.example/api/v1", model="m", session=llm,
            sleep_fn=lambda _s: None,
        )),
    )

    # ── The index the first prompt offered, built from the report's own tail ──
    import re

    offer = llm.prompts[0]
    live = re.search(r"\[h\d+\] 2026-01-05 → 2026-01-06: (.+)", offer)
    assert live and live.group(1) == "k4geo (key4hep/k4geo, changed)"
    # The quiet boundaries are stated too — "nothing moved here" is evidence,
    # and a gap in the list would read as it without being it.
    assert re.search(
        r"\[h\d+\] 2026-01-0\d → 2026-01-0\d: no tracked package changed", offer
    )
    # Never the current window: its packages are already in the prompt as
    # scored candidates.
    assert not re.search(r"\[h\d+\] 2026-01-10 → 2026-01-11", offer)
    assert "b" * 40 not in offer                         # no commit SHA is offered

    # ── One retrieval round, and the evidence it bought ──────────────────────
    assert len(llm.prompts) == 2
    follow_up = llm.prompts[1]
    assert "HISTORICAL ANALOGUES" in follow_up
    assert "key4hep/k4geo#777 in package k4geo" in follow_up
    assert _ANALOGUE.splitlines()[-1] in follow_up       # the real historical diff
    assert _CURRENT.splitlines()[-1] in follow_up        # beside the real candidate
    assert "historical_evidence_request" not in follow_up  # no second round

    # ── The ranking that follow-up produced is the one that was published ────
    entry = next(e for e in blame.entries if e.metric == "wall_time_s")
    scored = next(c for c in entry.candidates if c.number == 1234)
    assert scored.ranked and scored.score == 88.0
    # And the analogue is not a candidate anywhere in the ledger.
    assert all(c.number != 777 for c in entry.candidates)

    # ── blame.json carries references, never patches ─────────────────────────
    serialized = json.dumps(blame.to_json())
    assert _ANALOGUE not in serialized and "Denser HCAL absorber" not in serialized
    round_tripped = BlameReport.from_json(json.loads(serialized))
    ref = next(
        e for e in round_tripped.entries if e.metric == "wall_time_s"
    ).historical_evidence[0]
    assert (ref.repo, ref.pr, ref.package) == ("key4hep/k4geo", 777, "k4geo")
    assert (ref.base_release, ref.onset_release) == ("2026-01-05", "2026-01-06")
    assert ref.files == ("FCCee/ALLEGRO/compact/hcal.xml",)

    # ── And the outward-facing review is handed the same evidence ────────────
    plans = select(
        report, round_tripped,
        CommentPolicy.from_config({"repos": {"sim": ["key4hep/k4geo"]}, "min_score": 80}, "sim"),
    )
    assert plans, "the window should warrant a comment"
    assert plans[0].historical_refs == (ref,)

    reviewed: list = []

    class _Reviewer:
        def attribute(self, request):
            reviewed.append(request)
            return Attribution(
                summary="The HCAL carries the step.",
                likelihoods={f.id: 90.0 for f in request.regressions},
                assessment=ReviewAssessment("real_change", "held"),
            )

    patches = {("key4hep/k4geo", 777): _ANALOGUE, ("key4hep/k4geo", 1234): _CURRENT}
    comments = build_comments(
        plans, attributor=_Reviewer(),
        patch_for=lambda repo, number: patches.get((repo, number), ""),
        body_for=lambda _r, number: f"body for {number}",
        dashboard_url="https://dash.example", min_score=80,
    )
    request = reviewed[0]
    assert [(h.repo, h.number) for h in request.historical] == [("key4hep/k4geo", 777)]
    assert request.historical[0].patch == _ANALOGUE      # re-fetched, not stored
    assert request.historical[0].body == "body for 777"
    review_prompt = build_user_prompt(request)
    assert "HISTORICAL ANALOGUES" in review_prompt
    assert "cannot have caused it" in review_prompt
    # The public comment lands on the candidate and never mentions the analogue
    # as an accused change.
    assert [(c.repo, c.number) for c in comments] == [("key4hep/k4geo", 1234)]
    assert "777" not in comments[0].render().body
    assert "Adjust HCAL material" not in comments[0].render().body
