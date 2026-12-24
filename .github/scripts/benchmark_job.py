#!/usr/bin/env python3
"""
Run one nightly benchmark job: resolve its inputs, run k4bench, record the run.

  benchmark_job.py <output_dir>

Called by nightly_benchmark.sh once the Key4hep stack is sourced and k4bench is
installed. The job is its record from list_benchmarks.py, as JSON in
BENCHMARK_JOB; the stack it runs on is the one nightly_benchmark.sh resolved
(K4H_STACK_SETUP, K4H_PLATFORM, K4H_RELEASE). Into <output_dir> it writes the
benchmark's results and logs, machine_info.json and run_info.json.

A job runs ddsim (``k4bench``) or, for a ``tool: k4run`` record, a k4run job
(``k4bench k4run``) on a frozen input.

The exit code is k4bench's: a sweep with one failed configuration still
records its run, so the script that uploads the results can turn the job red
afterwards. A job that cannot start (its geometry, steering file, stage
directory, input or a data file is missing) fails before anything is measured
and records no run_info.json.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import machine_info
import run_info
# After run_info, which puts this checkout first on sys.path.
from k4bench.staging import (
    ARCHIVE_SUFFIXES,
    LOCAL_DATA_DIR,
    LOCAL_INPUT_DIR,
    REMOTE_PREFIXES,
    data_key,
    download_argv,
    input_key,
)

_VARIABLE = re.compile(r"\$(\w+)|\$\{(\w+)\}")


class JobError(RuntimeError):
    """The job cannot run as configured."""


@dataclass(frozen=True)
class Job:
    """A benchmark job's record, resolved against the sourced Key4hep stack.

    *xml_path* is the configured geometry with its ``$VAR``s expanded, still
    relative to ``$K4GEO`` when it came from there; *detector_xml* is the
    compact file the job loads.

    A ddsim job has *ddsim_args*, the arguments as ddsim reads them, with the
    steering file and the local copy of the input in front of the configured
    ones, and runs with *pythonpath*. A k4run job has its stage directory, its
    arguments and variants with their ``$VAR``s expanded, and the local copy of
    its input as *source_input* when it reads exactly one file, which records
    what went into its events.
    """

    record: dict
    xml_path: str
    detector_xml: Path
    steering_path: str = ""
    ddsim_args: str = ""
    pythonpath: str | None = None
    stage_path: str = ""
    k4run_args: str = ""
    variants: dict[str, str] = field(default_factory=dict)
    source_input: str = ""

    @property
    def tool(self) -> str:
        """``ddsim`` or ``k4run``."""
        return self.record.get("tool", "ddsim")

    @property
    def detector(self) -> str:
        """The EOS detector directory: the compact file's basename."""
        return self.detector_xml.name.removesuffix(".xml")

    def k4bench_argv(self, output_dir: Path) -> list[str]:
        """The k4bench command line that benchmarks this job into *output_dir*."""
        rec = self.record
        if self.tool == "k4run":
            argv = [
                "k4run", *rec["options"].split(),
                "--events", rec["n_events"],
                "--output-dir", str(output_dir),
            ]
            if self.stage_path:
                argv += ["--stage-dir", self.stage_path]
            if self.k4run_args:
                argv.append(f"--k4run-args={self.k4run_args}")
            for name, args in self.variants.items():
                argv += ["--variant", f"{name}={args}"]
            if rec["memory_events"]:
                argv += ["--memory-events", rec["memory_events"]]
            if self.source_input:
                argv += ["--source-input", self.source_input]
            if rec["verbose"] == "true":
                argv.append("--verbose")
            return argv

        argv = [
            "--xml", str(self.detector_xml),
            "--events", rec["n_events"],
            "--output-dir", str(output_dir),
        ]
        if rec["sweep"] == "true":
            argv.append("--sweep")
        for flag, key in (
            ("--sweep-detectors", "sweep_detectors"),
            ("--include-only", "include_only"),
            ("--exclude-only", "exclude_only"),
        ):
            if names := rec[key].split():
                argv += [flag, *names]
        if rec["verbose"] == "true":
            argv.append("--verbose")
        if self.ddsim_args:
            argv.append(f"--ddsim-args={self.ddsim_args}")
        return argv


def resolve(record: dict[str, str], env: dict[str, str]) -> Job:
    """*record* resolved against the sourced stack's *env*, fetching its input.

    Paths may reference Key4hep variables (``$K4GEO``, ``$FCCCONFIG``,
    ``$DD4hepINSTALL``, ...), so they are expanded here, after the stack is
    sourced; a geometry path that is not absolute is relative to ``$K4GEO``.
    """
    xml_path = os.path.expandvars(record["xml"])
    detector_xml = Path(xml_path) if xml_path.startswith("/") else Path(env["K4GEO"]) / xml_path
    if not detector_xml.is_file():
        raise JobError(f"XML not found: {detector_xml}")
    if record.get("tool") == "k4run":
        job = _resolve_k4run(record, env, xml_path, detector_xml)
        print(f"Detector : {job.detector}")
        print(f"XML      : {job.detector_xml}")
        print(f"Stage    : {job.stage_path or '<none>'}")
        print(f"Args     : {job.k4run_args or '<none>'}")
        for name, args in job.variants.items():
            print(f"Variant  : {name}={args}")
        return job

    ddsim_args = record["ddsim_args"]
    pythonpath = None
    steering_path = resolve_steering(record["steering_file"], record["data_files"], env)
    if steering_path:
        # In front, so a sample-level --steeringFile in ddsim_args overrides it.
        ddsim_args = f"--steeringFile {steering_path} {ddsim_args}"
        # ddsim exec()s the steering file without putting its directory on
        # sys.path, so a steering file importing a sibling module (CLDConfig's
        # cld_arc_steer.py does `from cld_steer import *`) needs it there.
        pythonpath = f"{os.path.dirname(steering_path) or '.'}:{env.get('PYTHONPATH', '')}"

    if record["input_files"]:
        # HepMC inputs can't be streamed over xrootd (ROOT mis-parses the text
        # as a ROOT file and crashes), so each is fetched to a local path.
        sources = record["input_files"].split()
        local_inputs = [f"/tmp/{os.path.basename(source)}" for source in sources]
        if len(local_inputs) != len(set(local_inputs)):
            raise JobError(f"input files share a file name: {' '.join(sources)}")
        for source, local in zip(sources, local_inputs):
            subprocess.run(["xrdcp", "--force", source, local], check=True)
        ddsim_args = f"--inputFiles {' '.join(local_inputs)} {ddsim_args}"

    job = Job(record, xml_path, detector_xml, steering_path, ddsim_args, pythonpath)
    print(f"Detector : {job.detector}")
    print(f"XML      : {job.detector_xml}")
    print(f"Steering : {job.steering_path or '<none>'}")
    print(f"ddsim    : {job.ddsim_args or '<none>'}")
    return job


def resolve_steering(steering_file: str, data_files: str, env: Mapping[str, str]) -> str:
    """The path of a ddsim job's steering file, or ``""`` when it has none.

    The job's data files are fetched first, so a steering file the stack does
    not ship can be one of them, named through ``$LOCAL_DATA_DIR``."""
    data_dir = _fetch_data(data_files.split())
    if not steering_file:
        return ""
    path = _expand(steering_file, {**env, "LOCAL_DATA_DIR": data_dir})
    if not Path(path).is_file():
        raise JobError(f"steering file not found: {path}")
    return path


def _resolve_k4run(
    record: dict, env: dict[str, str], xml_path: str, detector_xml: Path,
) -> Job:
    """A k4run record resolved: its inputs and data files copied locally, its
    stage directory, and its arguments with ``$VAR``s expanded, including the
    three through which the job names its geometry, inputs and data files,
    ``$DETECTOR_XML``, ``$LOCAL_INPUT_FILES`` and ``$LOCAL_DATA_DIR``. The
    stage directory may itself lie in ``$LOCAL_DATA_DIR``, for a job whose
    configuration is fetched as an archive rather than taken from the stack."""
    data_dir = _fetch_data(record["data_files"].split())
    stage_path = _expand(record["stage_dir"], {**env, "LOCAL_DATA_DIR": data_dir})
    if stage_path and not Path(stage_path).is_dir():
        raise JobError(f"stage directory not found: {stage_path}")
    inputs = [_fetch(source) for source in record["input_files"].split()]
    if len(inputs) > 1:
        print("Note     : more than one input file, so no event source is recorded")
    names = {
        **env,
        "DETECTOR_XML": str(detector_xml),
        "LOCAL_INPUT_FILES": " ".join(inputs),
        "LOCAL_DATA_DIR": data_dir,
    }
    return Job(
        record,
        xml_path,
        detector_xml,
        stage_path=stage_path,
        k4run_args=_expand(record["k4run_args"], names),
        variants={name: _expand(args, names) for name, args in record["variants"].items()},
        source_input=inputs[0] if len(inputs) == 1 else "",
    )


def _fetch(source: str) -> str:
    """A local copy of one k4run input: fetched from a ``root://`` or
    ``https://`` URL (WebEOS serves EOS without credentials), or the local path
    itself, made absolute since the job runs from its own working directory.

    Each URL gets its own directory, named by a hash of the URL, so two inputs
    that share a file name never overwrite each other."""
    if not source.startswith(REMOTE_PREFIXES):
        if not Path(source).is_file():
            raise JobError(f"input not found: {source}")
        return str(Path(source).resolve())
    directory = LOCAL_INPUT_DIR / input_key(source)
    directory.mkdir(parents=True, exist_ok=True)
    local = str(directory / os.path.basename(source))
    _download(source, local)
    return local


def _fetch_data(sources: list[str]) -> str:
    """The local directory holding a job's data files, or ``""`` when it has
    none: each of *sources* fetched into it like an input (a local path is
    copied), and an archive (:data:`~k4bench.staging.ARCHIVE_SUFFIXES`)
    unpacked there instead of kept. All files share the one directory, for
    jobs that read their data from a single folder, so two sources must not
    share a file name.

    The directory is named by a hash of the sources and emptied first, so it
    holds exactly what this job configures."""
    if not sources:
        return ""
    if len(names := [os.path.basename(s) for s in sources]) != len(set(names)):
        raise JobError(f"data files share a file name: {' '.join(sources)}")
    directory = LOCAL_DATA_DIR / data_key(sources)
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    for source in sources:
        local = directory / os.path.basename(source)
        if source.startswith(REMOTE_PREFIXES):
            _download(source, str(local))
        elif Path(source).is_file():
            shutil.copy(source, local)
        else:
            raise JobError(f"data file not found: {source}")
        if local.name.endswith(ARCHIVE_SUFFIXES):
            subprocess.run(["tar", "-xzf", str(local), "-C", str(directory)], check=True)
            local.unlink()
    return str(directory)


def _download(source: str, local: str) -> None:
    """Copy the ``root://`` (xrdcp) or ``http(s)://`` (curl) *source* to *local*."""
    subprocess.run(download_argv(source, local), check=True)


def _expand(value: str, names: Mapping[str, str]) -> str:
    """*value* with ``$VAR`` and ``${VAR}`` taken from *names*; like
    :func:`os.path.expandvars`, an unknown variable is left as written."""
    return _VARIABLE.sub(lambda m: names.get(m[1] or m[2], m[0]), value)


def run(job: Job, output_dir: Path, env: dict[str, str]) -> int:
    """Benchmark *job* into *output_dir* with k4bench and return its exit code.

    The runner's CPU set, when it has one, pins k4bench and everything it starts.
    """
    pin = ["taskset", "-c", env["RUNNER_CPU_SET"]] if env.get("RUNNER_CPU_SET") else []
    command = [*pin, "k4bench", *job.k4bench_argv(output_dir)]
    job_env = dict(env)
    if job.pythonpath is not None:
        job_env["PYTHONPATH"] = job.pythonpath
    print(f"$ {' '.join(command)}", flush=True)
    return subprocess.run(command, env=job_env).returncode


def _group(title: str) -> None:
    print(f"::endgroup::\n::group::{title}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.exit(f"usage: {Path(sys.argv[0]).name} <output_dir>")
    output_dir = Path(args[0])
    env = dict(os.environ)
    record = json.loads(env["BENCHMARK_JOB"])

    print("::group::5. Resolve inputs", flush=True)
    try:
        job = resolve(record, env)
    except (JobError, subprocess.CalledProcessError) as exc:
        print("::endgroup::")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    # Once, so run_info.json and the upload path agree even if the benchmark
    # runs across midnight.
    date = time.strftime("%Y-%m-%d")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    _group("6. Collect machine info (start)")
    machine_info.cmd_start(output_dir)
    _group("7. Run benchmark")
    returncode = run(job, output_dir, env)
    _group("8. Write run metadata")
    # run_info.json last: nightly_benchmark.sh uploads only once it exists.
    machine_info.cmd_finalize(output_dir)
    run_info.write_run_info(output_dir, job, env, date=date, started=started)
    print("::endgroup::", flush=True)
    return returncode


if __name__ == "__main__":
    sys.exit(main())
