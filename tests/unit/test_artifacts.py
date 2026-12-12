"""Tests for the run artifact catalogue (``k4bench.artifacts``)."""

from __future__ import annotations

from k4bench import artifacts
from k4bench.artifacts import RECORDS, matching


def test_records_are_every_catalogued_file_but_the_logs():
    # Read off the module, so a file kind added to the catalogue and left out
    # of RECORDS fails here instead of going missing from every report.
    constants = {
        name: value for name, value in vars(artifacts).items()
        if name.isupper() and isinstance(value, str)
    }
    run_wide = [v for k, v in constants.items() if not k.endswith("_SUFFIX")]
    per_label = [f"no_Vertex{v}" for k, v in constants.items() if k.endswith("_SUFFIX")]
    steering = ["no_Vertex.py"]
    names = [*run_wide, *per_label, *steering]

    assert matching(names, RECORDS) == [
        name for name in names if not name.endswith((".log", ".py"))
    ]
