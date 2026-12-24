"""The report job's upload of a report and of what belongs to it
(``.github/scripts/regression_report.sh``), run against stand-in XRootD clients."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "regression_report.sh"

#: What the stand-in answers, by case: whether ``rm`` succeeds, and ``stat``'s
#: exit code and error.
_EOS = {
    "removed": (0, 0, ""),
    "absent": (54, 54, "[ERROR] Server responded with an error: [3011] Unable to stat: No such file or directory"),
    "still there": (54, 0, ""),
    "unknown": (54, 54, "[ERROR] Server responded with an error: [3012] operation expired"),
}


def _part(start: str, end: str) -> str:
    """The script from *start* up to *end*."""
    text = SCRIPT.read_text()
    begin = text.index(start)
    return text[begin:text.index(end, begin)]


def _run(tmp_path: Path, script: str, *, file: str = "", case: str = "absent"):
    """Run *script* in a directory holding tonight's files, on an EOS that holds
    none of them, except that it answers for *file* as in *case*. Returns the
    process and what it did to EOS, in order."""
    (tmp_path / "report").mkdir()
    for name in ("report", "summary", "blame"):
        (tmp_path / "report" / f"{name}.json").write_text("{}")
    calls = tmp_path / "calls"
    calls.touch()

    def answer(rm: int, stat: int, error: str) -> str:
        return (f'if [[ "$2" == rm ]]; then exit {rm}; fi\n'
                f'echo "{error}" >&2; exit {stat}\n')

    clients = {
        "xrdfs": f'echo "$2 ${{3##*/}}" >> "{calls}"\n'
                 f'if [[ "$3" == */{file or "none"} ]]; then\n{answer(*_EOS[case])}fi\n'
                 f'{answer(*_EOS["absent"])}',
        "xrdcp": f'echo "copy ${{@: -1}}" | sed "s|root.*/||" >> "{calls}"\n',
        "timeout": "exit 0\n",
    }
    for name, body in clients.items():
        client = tmp_path / "bin" / name
        client.parent.mkdir(exist_ok=True)
        client.write_text(f"#!/bin/bash\n{body}")
        client.chmod(0o755)
    done = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{script}"], cwd=tmp_path,
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
             "EOS_FQDN": "eos.example", "EOS_REPORT_DIR": "/eos/reports/sim/2026-12-14",
             "K4BENCH_SUITE": "sim", "K4BENCH_DATA_URL": "https://data.example"},
        capture_output=True, text=True,
    )
    return done, calls.read_text().splitlines()


def _upload() -> str:
    """Step 5, from the removal of the old files to the uploads."""
    return _part("# The summary of a report this one replaces", "# The indexes the dashboard")


@pytest.mark.parametrize(("case", "replaced"), [
    ("removed", True), ("absent", True), ("still there", False), ("unknown", False),
])
def test_a_report_is_replaced_only_once_its_old_summary_is_gone(tmp_path, case, replaced):
    done, calls = _run(tmp_path, _upload(), file="summary.json", case=case)
    assert (done.returncode == 0) is replaced
    assert ("copy report.json?eos.atomic=1" in calls) is replaced


@pytest.mark.parametrize("case", list(_EOS))
def test_an_old_sidecar_goes_first_but_never_costs_the_report(tmp_path, case):
    done, calls = _run(tmp_path, _upload(), file="blame.json", case=case)
    assert done.returncode == 0, done.stderr
    assert calls.index("rm blame.json") < calls.index("copy report.json?eos.atomic=1")


def test_every_file_of_a_night_appears_only_once_complete(tmp_path):
    sidecar = _part('echo "::group::5b. Blame sidecar"', "# ── 5c.")
    done, calls = _run(tmp_path, _upload() + sidecar)
    assert done.returncode == 0, done.stderr
    assert [call for call in calls if call.startswith("copy")] == [
        f"copy {name}.json?eos.atomic=1" for name in ("report", "summary", "blame")
    ]
