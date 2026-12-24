"""Integration test: real ddsim simulation via the k4bench CLI.

Invokes the ``k4bench`` entry point as a subprocess against ALLEGRO_o1_v03
and verifies that the process exits cleanly and that the CSV output contains
sensible benchmark metrics.

Requires the Key4hep environment with ddsim available and $K4GEO set.
Run with: pytest -m integration
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


K4GEO = os.environ.get("K4GEO", "")
ALLEGRO_XML = (
    Path(K4GEO) / "FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml"
    if K4GEO
    else None
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not K4GEO
        or not (ALLEGRO_XML is not None and ALLEGRO_XML.exists())
        or shutil.which("ddsim") is None
        or shutil.which("k4bench") is None,
        reason="$K4GEO not set, ALLEGRO XML not found, or ddsim/k4bench not in PATH",
    ),
]

_N_EVENTS = 100


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cli_run():
    """Run k4bench against ALLEGRO_o1_v03; yield (CompletedProcess, csv_row,
    regions JSON)."""
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        result = subprocess.run(
            [
                "k4bench",
                "--verbose",
                "--events", str(_N_EVENTS),
                "--xml", str(ALLEGRO_XML),
                "--output-dir", str(output_dir),
                "--ddsim-args",
                (
                    "--enableGun "
                    "--gun.distribution uniform "
                    "--gun.energy '10*GeV' "
                    "--gun.particle e- "
                    "--random.enableEventSeed "
                    "--random.seed 42"
                ),
            ],
            capture_output=True,
            text=True,
        )

        row: dict[str, str] = {}
        csv_files = sorted(output_dir.glob("*_results.csv"))
        if csv_files:
            with open(csv_files[0], newline="") as f:
                rows = list(csv.DictReader(f))
            if rows:
                row = rows[0]

        regions: dict = {}
        region_files = sorted(output_dir.rglob("*_regions.json"))
        if region_files:
            regions = json.loads(region_files[0].read_text())

        yield result, row, regions


@pytest.fixture(scope="module")
def cli_result(cli_run):
    result, _, _ = cli_run
    return result


@pytest.fixture(scope="module")
def csv_row(cli_run):
    _, row, _ = cli_run
    return row


@pytest.fixture(scope="module")
def regions(cli_run):
    _, _, regions = cli_run
    assert regions, "No regions JSON was written"
    return regions


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_cli_exits_zero(cli_result):
    """k4bench must exit with code 0."""
    assert cli_result.returncode == 0, (
        f"k4bench exited {cli_result.returncode}\n"
        f"stdout:\n{cli_result.stdout}\n"
        f"stderr:\n{cli_result.stderr}"
    )


def test_csv_written(csv_row):
    """A non-empty CSV row must be produced."""
    assert csv_row, "CSV file is missing or empty"


def test_csv_event_count(csv_row):
    """CSV records the correct event count."""
    assert int(csv_row["n_events"]) == _N_EVENTS


def test_csv_returncode_zero(csv_row):
    """ddsim return code captured in CSV is 0."""
    assert int(csv_row["returncode"]) == 0


def test_csv_wall_time_positive(csv_row):
    """Wall-clock time was parsed and is positive."""
    assert float(csv_row["wall_time_s"]) > 0


def test_csv_cpu_times_non_negative(csv_row):
    """User and system CPU times are non-negative."""
    assert float(csv_row["user_cpu_s"]) >= 0
    assert float(csv_row["sys_cpu_s"]) >= 0


def test_csv_peak_rss_reasonable(csv_row):
    """Peak RSS is >100 MB — a plausible lower bound for a full ALLEGRO load."""
    rss = float(csv_row["peak_rss_mb"])
    assert rss > 100, f"Peak RSS {rss:.1f} MB looks too small for ALLEGRO"


def test_csv_output_file_nonempty(csv_row):
    """The EDM4hep ROOT output file was written and has non-zero size."""
    assert float(csv_row["output_size_mb"]) > 0


def test_csv_events_per_sec_positive(csv_row):
    """Throughput metric is positive."""
    assert float(csv_row["events_per_sec"]) > 0


def test_regions_charge_every_step_once_in_each_view(regions):
    """Both views split the same stepping time, which fits in the event."""
    assert len(regions["event_numbers"]) == _N_EVENTS
    for at_location, by_birth, region_sum, wall in zip(
        regions["at_location_seconds"], regions["by_birth_seconds"],
        regions["event_region_sum_seconds"], regions["event_wall_seconds"],
        strict=True,
    ):
        assert sum(at_location.values()) == pytest.approx(region_sum, abs=1e-4)
        assert sum(by_birth.values()) == pytest.approx(region_sum, abs=1e-4)
        assert 0 < region_sum <= wall


def test_regions_stamp_every_track_with_its_birth_detector(regions):
    """No track reached the stepping action before the tracking action."""
    assert regions["event_birth_fallbacks"] == [0] * _N_EVENTS


def test_regions_index_volumes_that_share_a_name(regions):
    """The two sides of the muon tagger endcap are volumes of one name, and so
    are volumes of the compensating and the screening solenoid."""
    counts = regions["indexed_top_level_detector_lv_counts"]
    for detector in ("MuonTaggerEndcap", "CompSol", "ScreenSol"):
        assert counts.get(detector, 0) > 1, detector
