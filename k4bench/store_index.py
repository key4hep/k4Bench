"""The store's indexes: what its largest directories hold, in one small file each.

WebEOS takes about 50 ms per entry to list a directory it has not listed
lately, so a reader that browses the whole history waits the longer the more
nights there are, up to the gateway's 30 s limit. A file takes a tenth of a
second however long it is. Two kinds of directory therefore carry an
``index.json`` (:func:`k4bench.layout.index_path`)::

    runs/{suite}/{concept}/{detector}/{platform}/index.json
        {"schema": 1, "releases": {stack: {sample: [date, ...]}}}
    reports/{suite}/index.json
        {"schema": 1, "nights": [night, ...]}

An index holds names only, never a measurement, and repeats what the directories
say. A reader that finds none, or cannot make sense of it, lists the directories
instead (:mod:`k4bench.remote`). One that is out of date it cannot tell from a
current one, so whoever adds or removes a directory writes the index again::

    python -m k4bench.store_index STORE --run-info run_info.json   # one job's
    python -m k4bench.store_index STORE --suite sim                # all of a suite's

*STORE* is the store's XRootD URL, ``root://HOST//path``. Each index is built from
a fresh listing of everything below it, never from the index before, and the
directories are listed again once it is written: where they have changed,
because another job was uploading, it is written again. So of several
jobs writing one index at once, the last leaves it complete. One that cannot be
written is removed, which costs its readers time and nothing else.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from k4bench.labels import RELEASE_PREFIX
from k4bench.layout import (
    SUITES, concept_of, concept_path, index_path, report_path, run_path,
)

#: The version of the format above; a reader ignores an index of another.
SCHEMA = 1

_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

#: What ``xrdfs`` puts before every command it reads, and before its farewell.
_PROMPT = re.compile(r"\[[^]]+\] \S+ > ")

#: How often an index is written before the directories are taken to change
#: faster than they can be listed.
_ATTEMPTS = 5

#: Seconds one XRootD client may take.
_TIMEOUT = 300


class StoreError(RuntimeError):
    """The store could not be listed or written."""


@dataclass(frozen=True)
class Store:
    """The store as the XRootD clients reach it."""

    #: ``root://HOST``
    host: str
    #: The store root's absolute path there.
    root: str

    @classmethod
    def at(cls, url: str) -> Store:
        """The store at *url*, ``root://HOST//path``."""
        match = re.fullmatch(r"(root://[^/]+)/+(.+?)/*", url)
        if match is None:
            raise ValueError(f"not a root://HOST//path URL: {url!r}")
        return cls(match[1], f"/{match[2]}")

    def names(self, directories: Iterable[str]) -> dict[str, list[str]]:
        """What each of the store-relative *directories* holds, sorted, hidden
        names left out, read over one connection.

        ``xrdfs`` reads commands from its standard input, prompting for each,
        and exits with 0 whatever became of them. So a session that did not
        prompt for every command and then take its leave, or that reported any
        error, fails the whole reading: a directory that could not be listed
        must never pass for an empty one. (The commands it echoes say less: it
        scrolls a long one to the width of a terminal.)
        """
        wanted = {f"{self.root}/{directory}": directory for directory in directories}
        if not wanted:
            return {}
        done = _run(["xrdfs", self.host], "".join(f"ls {path}\n" for path in wanted))
        lines = done.stdout.splitlines()
        prompts = [line for line in lines if _PROMPT.match(line)]
        if "[ERROR]" in done.stderr or "[FATAL]" in done.stderr:
            raise StoreError(f"could not list {self.host}: {done.stderr.strip()[-500:]}")
        if len(prompts) != len(wanted) + 1 or not prompts[-1].endswith("Goodbye."):
            raise StoreError(f"could not list {self.host}: the session ended early")
        found: dict[str, list[str]] = {directory: [] for directory in wanted.values()}
        for line in lines:
            parent, _, name = line.rpartition("/")
            if parent in wanted and not name.startswith("."):
                found[wanted[parent]].append(name)
        return {directory: sorted(names) for directory, names in found.items()}

    def write(self, path: str, content: str) -> None:
        """Put *content* in the store-relative file *path*. Its name appears,
        or its content changes, only once all of it is there."""
        with tempfile.TemporaryDirectory() as scratch:
            local = Path(scratch, "index.json")
            local.write_text(content)
            _run(["xrdcp", "--force", "--silent", str(local),
                  f"{self.host}/{self.root}/{path}?eos.atomic=1"])

    def remove(self, path: str) -> None:
        """Remove the store-relative file *path*."""
        _run(["xrdfs", self.host, "rm", f"{self.root}/{path}"])


def _run(command: list[str], stdin: str = "") -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command, input=stdin, capture_output=True, text=True, timeout=_TIMEOUT, check=True,
        )
    except subprocess.CalledProcessError as err:
        raise StoreError(f"{command[0]} failed: {err.stderr.strip()[-500:]}") from err
    except (OSError, subprocess.TimeoutExpired) as err:
        raise StoreError(f"{command[0]} failed: {err}") from err


def runs_index(store: Store, directory: str) -> dict:
    """The index of one detector's and platform's run *directory*."""
    stacks = [
        f"{directory}/{name}" for name in store.names([directory])[directory]
        if name.startswith(RELEASE_PREFIX)
    ]
    samples = store.names(stacks)
    dates = store.names(f"{stack}/{name}" for stack in stacks for name in samples[stack])
    return {"schema": SCHEMA, "releases": {
        stack.rpartition("/")[2]: {
            name: [day for day in dates[f"{stack}/{name}"] if _DAY.fullmatch(day)]
            for name in samples[stack]
        }
        for stack in stacks
    }}


def reports_index(store: Store, directory: str) -> dict:
    """The index of one suite's report *directory*."""
    nights = store.names([directory])[directory]
    return {"schema": SCHEMA, "nights": [night for night in nights if _DAY.fullmatch(night)]}


def refresh(store: Store, directory: str, build: Callable[[Store, str], dict]) -> None:
    """Write the index of the store-relative *directory*, as *build* reads it.

    Raises :class:`StoreError` when that fails, having removed the index
    there was: it no longer says what the store holds.
    """
    path = index_path(directory)
    try:
        index = build(store, directory)
        for _ in range(_ATTEMPTS):
            store.write(path, json.dumps(index, separators=(",", ":")))
            written, index = index, build(store, directory)
            if index == written:
                return
        raise StoreError(f"{directory} kept changing")
    except StoreError as err:
        try:
            store.remove(path)
        except StoreError as left:
            # Either there was none, or it is still there, out of date.
            raise StoreError(f"{err}; the index there was is not removed: {left}") from err
        raise


def platform_directories(store: Store, suite: str) -> list[str]:
    """Every directory of *suite*'s run tree that carries an index."""
    root = run_path(suite)
    concepts = store.names([root])[root]
    detectors = store.names(concept_path(suite, concept) for concept in concepts)
    named = [
        run_path(suite, detector)
        for concept, names in zip(concepts, detectors.values(), strict=True)
        for detector in names if concept_of(detector) == concept
    ]
    platforms = store.names(named)
    return [f"{directory}/{name}" for directory in named for name in platforms[directory]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m k4bench.store_index",
        description="Write the indexes the dashboard browses the benchmark store by.",
    )
    parser.add_argument("store", type=Store.at, help="the store, root://HOST//path")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--run-info", type=Path, metavar="FILE",
                      help="the index of the detector and platform of this run_info.json")
    what.add_argument("--suite", choices=SUITES, help="every index of the suite")
    args = parser.parse_args(argv)

    try:
        if args.run_info is not None:
            run = json.loads(args.run_info.read_text())
            targets = [(run_path(run["suite"], run["detector"], run["platform"]), runs_index)]
        else:
            targets = [(report_path(args.suite), reports_index)]
            targets += [(d, runs_index) for d in platform_directories(args.store, args.suite)]
    except StoreError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    failed = False
    for directory, build in targets:
        try:
            refresh(args.store, directory, build)
            print(f"Indexed: {directory}")
        except StoreError as err:
            print(f"ERROR: {directory} has no current index: {err}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
