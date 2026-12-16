"""Contract test against the LCG nightly layout mounted in CI."""

import os
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

from k4bench.provenance.stack import parse_repo, read_stack, stack_identity
from k4bench.staging import ARCHIVE_SUFFIXES

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[2]
_BENCHMARKS = _REPO / ".github/benchmarks"
_VAR_RE = re.compile(r"\$(\w+)|\$\{(\w+)\}")


def _current_lcg_setup(tmp_path):
    output = tmp_path / "resolver-output"
    resolver = Path(__file__).resolve().parents[2] / ".github/scripts/resolve_release.sh"
    subprocess.run(
        ["bash", str(resolver)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "GITHUB_OUTPUT": str(output), "RETRIES": "0"},
    )
    return Path(dict(line.split("=", 1) for line in output.read_text().splitlines())["setup"])


#: The packages .github/blame-comments.yml lets the bot comment on, keyed by the
#: name the LCG manifest gives them. Asserting these by name and URL is what
#: makes this a test of attribution rather than of "some packages were found":
#: commits alone are inert, and a package that loses its ``repo_url`` — because
#: the toolchain parser broke, or it stopped being built from HEAD — silently
#: stops producing blame windows while every weaker assertion still passes.
BLAMED_PACKAGES = {
    "k4geo": "https://github.com/key4hep/k4geo.git",
    "DD4hep": "https://github.com/AIDASoft/DD4hep.git",
    "fcc_config": "https://github.com/HEP-FCC/FCC-config.git",
}


def test_current_lcg_view_exposes_identity_and_provenance(tmp_path):
    setup = _current_lcg_setup(tmp_path)
    release, platform = stack_identity(setup)
    manifest, packages = read_stack(setup)

    assert setup.is_file()
    assert date.fromisoformat(release)
    assert platform == setup.resolve().parent.name
    assert manifest is not None and manifest.is_file()
    assert packages
    assert all(package["version"] and package["commit"] for package in packages.values())


def test_current_lcg_view_carries_the_packages_blame_comments_on(tmp_path):
    _, packages = read_stack(_current_lcg_setup(tmp_path))

    for name, repo_url in BLAMED_PACKAGES.items():
        assert name in packages, f"{name} is not a HEAD package of the view"
        assert packages[name]["repo_url"] == repo_url
        assert parse_repo(packages[name]["repo_url"]) is not None


def _sourced_env(setup: Path) -> dict[str, str]:
    """The environment ``nightly_benchmark.sh`` runs the benchmark in.

    Sourced the same way the script sources it — unset variables tolerated
    (``set +u``), since a view is entitled to read ones the caller has not
    defined. Start with only the system search path so a stack already sourced
    by CI cannot supply missing variables or executables. Propagate the setup's
    exit status before printing the resulting environment.
    """
    done = subprocess.run(
        [
            "/bin/bash", "--noprofile", "--norc", "-c",
            'set +u; source "$1" >/dev/null || exit $?; /usr/bin/env -0', "_", str(setup),
        ],
        env={"PATH": os.defpath}, check=True, capture_output=True, timeout=600,
    )
    return dict(
        entry.split("=", 1)
        for entry in done.stdout.decode().split("\0")
        if "=" in entry
    )


def _expand(value: str, env: dict[str, str]) -> str:
    """*value* with ``$VAR``/``${VAR}`` resolved against *env* — what the
    nightly's ``os.path.expandvars`` does, against the sourced view rather than
    this process."""
    return _VAR_RE.sub(lambda m: env.get(m.group(1) or m.group(2), ""), value)


def test_sourced_env_propagates_setup_failure(tmp_path):
    setup = tmp_path / "setup.sh"
    setup.write_text("return 17\n")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _sourced_env(setup)
    assert failure.value.returncode == 17


def test_sourced_env_does_not_inherit_the_callers_stack(tmp_path, monkeypatch):
    setup = tmp_path / "setup.sh"
    setup.write_text("export VIEW_WAS_SOURCED=yes\n")
    for name in ("KEY4HEP_STACK", "K4GEO", "PYTHONPATH", "LD_LIBRARY_PATH"):
        monkeypatch.setenv(name, "/old-stack")
    monkeypatch.setenv("PATH", "/old-stack/bin:" + os.defpath)
    env = _sourced_env(setup)
    assert env["VIEW_WAS_SOURCED"] == "yes"
    assert all(name not in env for name in (
        "KEY4HEP_STACK", "K4GEO", "PYTHONPATH", "LD_LIBRARY_PATH",
    ))
    assert "/old-stack" not in env["PATH"]


def test_the_view_provides_the_environment_the_nightly_expects(tmp_path):
    """The nightly *sources* the view and then relies on it.

    Locating and parsing a view says nothing about what sourcing it yields, and
    the PR pipeline sources a stable release instead — so without this the
    first thing to find out that ``ddsim`` is missing is the nightly itself.
    """
    env = _sourced_env(_current_lcg_setup(tmp_path))

    # The guard nightly_benchmark.sh fails on immediately after sourcing.
    assert env.get("KEY4HEP_STACK")
    # Relative geometry paths are resolved against it; ddsim runs the benchmark.
    assert Path(env.get("K4GEO", "")).is_dir()
    assert shutil.which("ddsim", path=env.get("PATH", ""))


def _unresolved(record: dict, env: dict[str, str], data_dir: Path) -> list[str]:
    """What of *record*'s geometry and steering file the nightly would not find.

    Nothing is downloaded: an empty file in *data_dir* stands in for each data
    file, where the nightly would fetch it. An archive's contents are unknown
    here, so a steering file that may come from one is left to the smoke test.
    """
    data_dir.mkdir(parents=True)
    sources = record["data_files"].split()
    for source in sources:
        (data_dir / source.rsplit("/", 1)[-1]).touch()
    missing = []
    geometry = Path(env["K4GEO"]) / _expand(record["xml"], env)
    if not geometry.is_file():
        missing.append(f"xml {record['xml']} -> {geometry}")
    if record["steering_file"]:
        steering = Path(_expand(record["steering_file"], {**env, "LOCAL_DATA_DIR": str(data_dir)}))
        unpacked = steering.is_relative_to(data_dir) and any(
            source.endswith(ARCHIVE_SUFFIXES) for source in sources
        )
        if not steering.is_file() and not unpacked:
            missing.append(f"steering_file {record['steering_file']} -> {steering}")
    return missing


@pytest.mark.parametrize(
    "steering, data_files, found",
    [
        ("$VIEW/steer.py", "", True),
        ("$VIEW/absent.py", "", False),
        ("$LOCAL_DATA_DIR/steer.py", "https://example.org/steer.py", True),
        ("${LOCAL_DATA_DIR}/steer.py", "https://example.org/steer.py", True),
        ("$LOCAL_DATA_DIR/steer.py", "https://example.org/other.py", False),
        ("$LOCAL_DATA_DIR/production/steer.py", "https://example.org/steer.py", False),
        ("$LOCAL_DATA_DIR/Config-abc/steer.py", "https://example.org/Config.tar.gz", True),
        ("$VIEW/absent.py", "https://example.org/Config.tar.gz", False),
    ],
)
def test_a_steering_file_is_looked_for_where_the_nightly_finds_it(
    tmp_path, steering, data_files, found,
):
    for name in ("geometry.xml", "steer.py"):
        (tmp_path / name).touch()
    record = {"xml": "geometry.xml", "steering_file": steering, "data_files": data_files}
    env = {"K4GEO": str(tmp_path), "VIEW": str(tmp_path)}
    assert (_unresolved(record, env, tmp_path / "data") == []) is found


def test_every_configured_benchmark_resolves_inside_the_view(tmp_path, monkeypatch):
    """Each job's geometry and steering file, resolved as the nightly resolves
    them: expanded against the sourced view, the geometry then taken relative
    to ``$K4GEO`` when not absolute.

    Driven off the expanded benchmark matrix rather than a fixed list of
    variables, so a detector added with a new ``$VAR`` in its path, or a sample
    overriding one, is covered the day it lands.
    """
    monkeypatch.syspath_prepend(str(_REPO / ".github/scripts"))
    from list_benchmarks import config_paths, expand

    env = _sourced_env(_current_lcg_setup(tmp_path))
    records = [record for path in config_paths(_BENCHMARKS) for record in expand(path)]
    # A matrix that resolved to nothing would pass the assertion below.
    assert records
    missing = [
        f"{record['config']}/{record['sample']}: {problem}"
        for index, record in enumerate(records)
        for problem in _unresolved(record, env, tmp_path / "data" / str(index))
    ]
    assert not missing, "not resolvable in the LCG view:\n" + "\n".join(missing)
