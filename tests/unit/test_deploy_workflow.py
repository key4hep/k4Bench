"""The dashboard's deploy (``.github/workflows/deploy-dashboard.yml``), its
steps run against a stand-in ``oc``."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/deploy-dashboard.yml").read_text())
IMAGE = "ghcr.io/key4hep/k4bench-dashboard:abcdef0-12-1"

#: Logs each call with the kubeconfig it uses, writes the login there, and fills
#: in an image the way ``oc set image --local`` does.
_OC = """\
#!/bin/bash
echo "${KUBECONFIG:-$HOME/.kube/config} $*" >> "$CALLS"
case "$1 $2 $3" in
    login*) config="${KUBECONFIG:-$HOME/.kube/config}"
            mkdir -p "$(dirname "$config")"; echo token > "$config" ;;
    "set image --local") sed "s|image: .*|image: ${6#dashboard=}|" "$5" ;;
    "apply -f -") cat > "$APPLIED" ;;
esac
"""


def _steps() -> dict[str, dict]:
    return {step.get("name"): step for step in WORKFLOW["jobs"]["deploy"]["steps"]}


def _run(tmp_path: Path, *names: str) -> list[str]:
    """Run the named steps as the runner does; the ``oc`` calls they made."""
    (tmp_path / "bin").mkdir()
    oc = tmp_path / "bin" / "oc"
    oc.write_text(_OC)
    oc.chmod(0o755)
    for name in ("home", "temp"):
        (tmp_path / name).mkdir()
    env_file = tmp_path / "github_env"
    env_file.touch()
    env = {
        "PATH": f"{oc.parent}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"),
        "RUNNER_TEMP": str(tmp_path / "temp"), "GITHUB_ENV": str(env_file),
        "CALLS": str(tmp_path / "calls"), "APPLIED": str(tmp_path / "applied.yaml"),
        "OC_TOKEN": "token", "OC_SERVER": "https://api.example", "IMAGE": IMAGE,
    }
    for name in names:
        env |= dict(line.split("=", 1) for line in env_file.read_text().splitlines())
        subprocess.run(["bash", "-e", "-c", _steps()[name]["run"]], env=env, cwd=ROOT, check=True)
    return (tmp_path / "calls").read_text().splitlines()


def test_the_login_stays_in_the_job_and_is_removed(tmp_path):
    calls = _run(tmp_path, "Log in to CERN OpenShift", "Wait for the rollout",
                 "Remove the OpenShift login")
    assert {call.split()[0] for call in calls} == {str(tmp_path / "temp" / "kubeconfig")}
    assert [*(tmp_path / "home").iterdir(), *(tmp_path / "temp").iterdir()] == []
    assert _steps()["Remove the OpenShift login"]["if"] == "always()"


def test_the_api_certificate_is_verified(tmp_path):
    calls = _run(tmp_path, "Log in to CERN OpenShift")
    assert "insecure" not in calls[0]
    assert _steps()["Test API connectivity"]["run"].split()[:2] == ["curl", "-fv"]


def test_a_deploy_changes_the_deployment_once_with_its_own_image(tmp_path):
    calls = _run(tmp_path, "Apply Deployment / Service / Route", "Wait for the rollout")
    applied = yaml.safe_load((tmp_path / "applied.yaml").read_text())
    [container] = applied["spec"]["template"]["spec"]["containers"]
    assert container["image"] == IMAGE
    changes = [call for call in calls if "--local" not in call
               and (" set image" in call or "deployment.yaml" in call or "apply -f -" in call)]
    assert len(changes) == 1


def test_a_failed_nightly_builds_nothing_and_deploys_run_one_at_a_time():
    jobs = WORKFLOW["jobs"]
    assert "workflow_run.conclusion == 'success'" in jobs["build-and-push"]["if"]
    assert jobs["deploy"]["needs"] == "build-and-push"
    assert WORKFLOW["concurrency"] == {"group": "deploy-dashboard", "cancel-in-progress": False}
