"""What the workflows below ``.github/workflows`` may do and how they keep the
credentials they are given."""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


@pytest.mark.parametrize(("name", "job"), [
    ("benchmark-detector.yml", "run"), ("regression-report.yml", "regression-report"),
])
def test_the_eos_key_is_private_from_the_moment_it_is_written(tmp_path, name, job):
    [step] = [s for s in _workflow(name)["jobs"][job]["steps"]
              if s.get("name") == "Set up EOS service certificate"]
    assert "secrets." not in step["run"]
    # Without the closing chmod, the modes are those the files are created with.
    script = "\n".join(line for line in step["run"].splitlines() if not line.startswith("chmod"))
    encoded = {key: base64.b64encode(key.encode()).decode() for key in step["env"]}
    subprocess.run(
        ["bash", "-e", "-c", f"umask 022\n{script}"], check=True,
        env={"PATH": os.environ["PATH"], "RUNNER_TEMP": str(tmp_path), **encoded},
    )
    auth = tmp_path / "eos-auth"
    assert auth.stat().st_mode & 0o077 == 0
    for file, key in (("usercert.pem", "EOS_CERT"), ("userkey.pem", "EOS_KEY")):
        assert (auth / file).read_text() == key
        assert (auth / file).stat().st_mode & 0o077 == 0


def test_the_pipeline_only_reads_the_repository():
    assert set(_workflow("ci.yml")["permissions"].values()) == {"read"}


def test_the_action_that_publishes_to_pypi_is_pinned_to_a_commit():
    [action] = [s["uses"] for s in _workflow("on-release-main.yml")["jobs"]["publish"]["steps"]
                if s.get("uses", "").startswith("pypa/")]
    assert len(action.partition("@")[2]) == 40
