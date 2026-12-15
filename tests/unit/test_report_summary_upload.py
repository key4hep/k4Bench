"""The report job's removal of a replaced report's summary
(``.github/scripts/regression_report.sh``), run against a stand-in ``xrdfs``."""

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


def _removal() -> str:
    """The script's lines that remove the old summary."""
    text = SCRIPT.read_text()
    start = text.index('if ! RM_ERROR="$(xrdfs "${EOS_FQDN}" rm "${EOS_REPORT_DIR}/summary.json"')
    return text[start:text.index("fi\nfi\n", start) + len("fi\nfi\n")]


@pytest.mark.parametrize(("case", "replaced"), [
    ("removed", True), ("absent", True), ("still there", False), ("unknown", False),
])
def test_a_report_is_replaced_only_once_its_old_summary_is_gone(tmp_path, case, replaced):
    rm, stat, error = _EOS[case]
    fake = tmp_path / "xrdfs"
    fake.write_text(
        "#!/bin/bash\n"
        f'if [[ "$2" == rm ]]; then exit {rm}; fi\n'
        f'echo "{error}" >&2; exit {stat}\n'
    )
    fake.chmod(0o755)
    done = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{_removal()}echo replaced\n"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
             "EOS_FQDN": "eos.example", "EOS_REPORT_DIR": "/eos/reports/sim/2026-12-14"},
        capture_output=True, text=True,
    )
    assert ("replaced" in done.stdout) is replaced
    assert (done.returncode == 0) is replaced
