"""The documentation against the code it describes: command-line options, the
rules of the regression report, and the Python examples of a guide."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from k4bench.cli import _build_k4run_parser, _build_parser
from k4bench.regression import engine
from k4bench.results import reliability

DOCS = Path(__file__).resolve().parents[2] / "docs"
RECO_RUN = Path(__file__).resolve().parents[1] / "fixtures" / "reco_run"


def _section(page: str, heading: str) -> str:
    """The part of *page* below the ``## heading`` line."""
    text = (DOCS / page).read_text(encoding="utf-8")
    return text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize(
    ("heading", "parser"),
    [
        ("Simulation", _build_parser()),
        ("Reconstruction and other Gaudi jobs", _build_k4run_parser()),
    ],
)
def test_command_line_page_lists_every_option_and_default(heading, parser):
    section = _section("reference/cli.md", heading)
    documented = set(re.findall(r"`(--[a-z0-9-]+)", section))
    listed = set(re.findall(r"^\| `(--[a-z0-9-]+)", section, re.M))
    known = {option for action in parser._actions for option in action.option_strings}
    assert listed <= known, f"no longer options: {listed - known}"
    for action in parser._actions:
        options = [o for o in action.option_strings if o.startswith("--")]
        if not options or "--help" in options:
            continue
        assert documented & set(options), f"{options[0]} is not documented"
        if isinstance(action.default, int) and not isinstance(action.default, bool):
            row = next(r for r in section.splitlines() if r.startswith(f"| `{options[0]}"))
            assert f"`{action.default}`" in row, f"{options[0]} defaults to {action.default}"


def test_regression_guide_states_the_engines_rules():
    rules = _section("guides/regressions.md", "When is a change reported?")
    assert f"last {engine.BASELINE_WINDOW_RUNS} reliable runs" in rules
    assert engine.MIN_BASELINE_RUNS == 7, "the page says at least seven reliable runs"
    assert f"z-score above {engine.Z_THRESHOLD}" in rules
    units = {
        "time": ("Time", 1000, "ms"),
        "memory": ("Memory", 1, "MB"),
        "component_time": ("Time per event of one algorithm", 1000, "ms"),
        "component_init": ("Initialisation of one algorithm or service", 1, "s"),
    }
    assert units.keys() == engine.EFFECT_FLOOR.keys()
    for family, (name, scale, unit) in units.items():
        relative = f"{engine.EFFECT_FLOOR[family] * 100:.0f} %"
        absolute = f"{engine.ABS_DELTA_FLOOR[family] * scale:.0f} {unit}"
        assert f"| {name} | {relative} and {absolute} |" in rules


def test_reliability_page_states_the_checks_limits():
    checks = _section("results/reliability.md", "How the nightly runs are checked")
    assert f"below {reliability.MIN_CPU_EFFICIENCY * 100:.0f} %" in checks
    assert f"above {reliability.MAX_CPU_STEAL_PCT:.0f} %" in checks
    assert reliability.MAX_LOAD_PER_CORE == 1, "the page says one process per core"


def test_reconstruction_guides_python_examples_run(tmp_path, monkeypatch):
    """The code blocks as printed, on a recorded run in place of the reader's."""
    text = (DOCS / "guides/reconstruction.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)
    # The recorded run has no memory pass.
    blocks = [block for block in blocks if "load_component_heap" not in block]
    assert blocks

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "CLDReconstruction").symlink_to(RECO_RUN)
    monkeypatch.chdir(tmp_path)
    exec("\n".join(blocks), {})
