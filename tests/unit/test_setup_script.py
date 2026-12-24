"""Unit tests for the parts of setup.sh that need neither a stack nor a network."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SETUP = (Path(__file__).resolve().parents[2] / "setup.sh").read_text()

#: What setup.sh runs from here on writes the .env file.
ENV_FILE_PART = SETUP[SETUP.index("ENV_FILE="):]
#: The block downloading cvmfs-venv, up to its closing "fi".
_DOWNLOAD = SETUP.index("# Download cvmfs-venv")
DOWNLOAD_PART = SETUP[_DOWNLOAD:SETUP.index("\nfi\n", _DOWNLOAD) + 4]


def _bash(script: str, cwd: Path, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", script], cwd=cwd, env={"PATH": os.environ["PATH"]} | env,
        check=False, capture_output=True, text=True,
    )


@pytest.mark.parametrize(("value", "quoted"), [
    ("plain", '"plain"'),
    ("", '""'),
    ("-DA=1 -DB=2", '"-DA=1 -DB=2"'),
    ("ends with =", '"ends with ="'),
    ("it's", '"it\'s"'),
    ("two\nlines=2", '"two\nlines=2"'),
    # In single quotes, where VS Code and python-dotenv take these literally.
    ('say "hi"', "'say \"hi\"'"),
    (r"a\tb", r"'a\tb'"),
])
def test_env_file_keeps_a_value_whole(tmp_path, value, quoted):
    repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
    repo.mkdir()
    elsewhere.mkdir()
    written = _bash(ENV_FILE_PART, elsewhere, K4BENCH_REPO=str(repo), VALUE=value)
    assert written.returncode == 0, written.stderr

    assert f"\nVALUE={quoted}\n" in "\n" + (repo / ".env").read_text()
    assert not (elsewhere / ".env").exists()


def test_env_file_leaves_out_the_excluded_variables(tmp_path):
    _bash(
        "module() {\n    LOADED=1\n}\nexport -f module\n" + ENV_FILE_PART, tmp_path,
        K4BENCH_REPO=str(tmp_path), PKG_CONFIG_PATH="x", APPTAINER_NAME="x",
        KEPT="run APPTAINER_NAME=x",
    )
    names = {line.split("=")[0] for line in (tmp_path / ".env").read_text().splitlines()}
    assert "KEPT" in names
    assert not names & {"PKG_CONFIG_PATH", "APPTAINER_NAME", "BASH_FUNC_module%%", "    LOADED"}


def test_a_failed_download_of_cvmfs_venv_stops_the_setup_and_is_tried_again(tmp_path):
    """curl reports an HTTP error only when asked to (-f); otherwise the error
    page is saved as the script."""
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    curl = tmp_path / "curl"
    curl.write_text(
        '#!/bin/bash\necho called >> "$HOME/calls"\n'
        'if [[ "$1" == -*f* ]]; then exit 22; fi\n'
        'echo "404: Not Found" > "${@: -1}"\n'
    )
    curl.chmod(0o755)
    path = f"{tmp_path}:{os.environ['PATH']}"
    for _ in range(2):
        sourced = _bash(
            f"setup() {{\n{DOWNLOAD_PART}\necho went on\n}}\nsetup",
            tmp_path, HOME=str(tmp_path), PATH=path,
        )
        assert sourced.returncode == 1
        assert "went on" not in sourced.stdout
    assert not (bin_dir / "cvmfs-venv").exists()
    assert (tmp_path / "calls").read_text().splitlines() == ["called", "called"]
