"""Check smoke-test selection and failure handling without a simulation stack."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest
import yaml

SCRIPTS = Path(__file__).parents[2] / ".github/scripts"


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "smoke_benchmarks", SCRIPTS / "smoke_benchmarks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_sample_overrides_are_covered_and_shared_pairs_run_once(smoke, tmp_path):
    config = _config(tmp_path, "sim/IDEA/IDEA_o1_v04.yml", """xml: old/IDEA_o1_v04.xml
steering_file: common.py
n_events: 100
samples:
  - name: gun
  - name: hepmc
    input_files: root://example.org/events.hepmc
  - name: other_steering
    steering_file: other.py
  - name: other_geometry
    xml: other/IDEA_o1_v04.xml
  - name: fetched_steering
    data_files: https://example.org/steer.py
    steering_file: $LOCAL_DATA_DIR/steer.py
""")
    assert smoke.pairs([config]) == {
        ("old/IDEA_o1_v04.xml", "common.py", ""): ("sim/IDEA/IDEA_o1_v04/gun", 5),
        ("old/IDEA_o1_v04.xml", "other.py", ""): ("sim/IDEA/IDEA_o1_v04/other_steering", 5),
        ("other/IDEA_o1_v04.xml", "common.py", ""): ("sim/IDEA/IDEA_o1_v04/other_geometry", 5),
        ("old/IDEA_o1_v04.xml", "$LOCAL_DATA_DIR/steer.py", "https://example.org/steer.py"):
            ("sim/IDEA/IDEA_o1_v04/fetched_steering", 5),
    }


def test_a_benchmark_can_allow_slow_geometry_construction(smoke, tmp_path):
    text = "xml: SiD.xml\nn_events: 1\nsamples:\n  - name: gun\n"
    config = _config(tmp_path, "sim/SiD/SiD.yml", text)
    assert smoke.pairs([config]) == {("SiD.xml", "", ""): ("sim/SiD/SiD/gun", 5)}
    config.write_text(text + "smoke_timeout: 45\n")
    assert smoke.pairs([config]) == {("SiD.xml", "", ""): ("sim/SiD/SiD/gun", 45)}
    config.write_text(text + "smoke_timeout: 0\n")
    with pytest.raises(ValueError, match="smoke_timeout"):
        smoke.pairs([config])


@pytest.fixture
def paths(tmp_path, monkeypatch):
    geometry = tmp_path / "geometry.xml"
    geometry.touch()
    steering = tmp_path / "steering.py"
    steering.touch()
    monkeypatch.setenv("K4GEO", str(tmp_path))
    monkeypatch.setenv("FCCCONFIG", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", "/existing")
    return geometry, steering


def test_nightly_path_resolution_and_sibling_imports(smoke, paths, tmp_path):
    geometry, steering = paths
    args, env = smoke.command("geometry.xml", "$FCCCONFIG/steering.py", tmp_path / "out.root")
    assert args[args.index("--compactFile") + 1] == str(geometry)
    assert args[args.index("--steeringFile") + 1] == str(steering)
    assert env["PYTHONPATH"] == f"{tmp_path}:/existing"
    assert args[args.index("--numberOfEvents") + 1] == "1"
    assert "--enableGun" in args and "--inputFiles" not in args
    args, env = smoke.command(str(geometry), "", tmp_path / "out.root")
    assert "--steeringFile" not in args
    assert env["PYTHONPATH"] == "/existing"


def test_missing_steering_is_a_failure(smoke, paths, tmp_path):
    with pytest.raises(RuntimeError, match="steering file not found"):
        smoke.command("geometry.xml", "$FCCCONFIG/missing.py", tmp_path / "out.root")


def test_a_missing_data_file_is_a_failure_without_steering_too(smoke, paths, tmp_path, monkeypatch):
    monkeypatch.setitem(
        smoke.resolve_steering.__globals__, "LOCAL_DATA_DIR", tmp_path / "data"
    )
    with pytest.raises(RuntimeError, match="data file not found"):
        smoke.command("geometry.xml", "", tmp_path / "out.root", str(tmp_path / "absent.py"))


def test_steering_fetched_as_a_data_file_is_used(smoke, paths, tmp_path, monkeypatch):
    _, steering = paths
    monkeypatch.setitem(
        smoke.resolve_steering.__globals__, "LOCAL_DATA_DIR", tmp_path / "data"
    )
    args, env = smoke.command(
        "geometry.xml", "$LOCAL_DATA_DIR/steering.py", tmp_path / "out.root", str(steering)
    )
    fetched = Path(args[args.index("--steeringFile") + 1])
    assert fetched.is_file() and fetched.parent.parent == tmp_path / "data"
    assert env["PYTHONPATH"] == f"{fetched.parent}:/existing"


@pytest.mark.parametrize("failure", ["exit", "timeout", "missing_output", "empty_output"])
def test_failed_simulation_never_passes(smoke, paths, monkeypatch, failure):
    def run(args, **kwargs):
        assert kwargs["timeout"] == 45 * 60 and kwargs["check"]
        if failure == "exit":
            raise subprocess.CalledProcessError(1, args)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 300)
        if failure == "empty_output":
            Path(args[args.index("--outputFile") + 1]).touch()

    monkeypatch.setattr(smoke.subprocess, "run", run)
    with pytest.raises((subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError)):
        smoke.smoke("geometry.xml", "$FCCCONFIG/steering.py", 45)


def test_k4run_benchmarks_have_no_simulation_to_smoke(smoke, tmp_path):
    reco = _config(tmp_path, "reco/CLD/CLD_o2_v09.yml", """xml: CLD_o2_v09.xml
options: CLDReconstruction.py
samples:
  - name: p8_ee_Zbb_ecm91
    n_events: 100
""")
    assert smoke.pairs([reco]) == {}


@pytest.mark.parametrize("answers", [True, False])
def test_the_workflow_smokes_the_configs_a_bump_changes(tmp_path, answers):
    workflow = yaml.safe_load((SCRIPTS.parent / "workflows" / "ci.yml").read_text())
    [step] = [s for s in workflow["jobs"]["run"]["steps"]
              if s.get("name") == "Smoke-test bumped geometry and steering"]
    pages = [[{"filename": ".github/benchmarks/sim/CLD/CLD_o2_v09.yml", "status": "modified"},
              {"filename": "README.md", "status": "modified"}],
             [{"filename": ".github/benchmarks/sim/SiD/SiD.yml", "status": "removed"}]]
    # gh refuses to slurp pages it is also to filter.
    gh = f"cat <<'EOF'\n{json.dumps(pages)}\nEOF\n" if answers else "exit 1\n"
    for name, body in {
        "gh": f'[[ " $* " != *" --jq "* ]] || exit 1\n{gh}',
        "docker": f'printf %s "$K4BENCH_SMOKE_CONFIGS" > "{tmp_path}/smoked"\n',
    }.items():
        (tmp_path / name).write_text(f"#!/bin/bash\n{body}")
        (tmp_path / name).chmod(0o755)
    # As the runner runs it, its expressions filled in.
    script = step["run"].replace("${{ github.workspace }}", "/ws").replace(
        "${{ env.CONTAINER_IMAGE }}", "image")
    done = subprocess.run(
        ["bash", "-e", "-c", script], capture_output=True, text=True,
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}",
             "GITHUB_REPOSITORY": "key4hep/k4Bench", "PR_NUMBER": "1"},
    )
    smoked = tmp_path / "smoked"
    assert (done.returncode == 0) is answers
    assert smoked.exists() is answers
    if answers:
        assert json.loads(smoked.read_text()) == [".github/benchmarks/sim/CLD/CLD_o2_v09.yml"]
