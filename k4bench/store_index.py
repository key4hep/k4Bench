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

from k4bench.layout import (
    SUITES, concept_of, concept_path, index_path, report_path, run_path,
)

#: The version of the format above; a reader ignores an index of another.
SCHEMA = 1

#: What ``xrdfs`` puts before every command it reads, and before its farewell.
_PROMPT = re.compile(r"\[[^]]+\] \S+ > ")

#: One entry of ``ls -l``: its mode, owner, group, size and time, then its path.
_ENTRY = re.compile(r"(?P<type>[a-z-])[rwxsStT-]{9}\S* [^/]* (?P<path>/.*)")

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
        """The directories each of the store-relative *directories* holds,
        sorted, hidden ones left out, read over one connection.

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
        out, error = _run(["xrdfs", self.host], "".join(f"ls -l {path}\n" for path in wanted))
        lines = out.split("\n")
        prompts = [line for line in lines if _PROMPT.match(line)]
        if "[ERROR]" in error or "[FATAL]" in error:
            raise StoreError(f"could not list {self.host}: {error.strip()[-500:]}")
        if len(prompts) != len(wanted) + 1 or not prompts[-1].endswith("Goodbye."):
            raise StoreError(f"could not list {self.host}: the session ended early")
        found: dict[str, list[str]] = {directory: [] for directory in wanted.values()}
        for line in lines:
            if _PROMPT.match(line) or self.root not in line:
                continue
            entry = _ENTRY.fullmatch(line)
            parent, _, name = entry["path"].rpartition("/") if entry else ("", "", "")
            if parent not in wanted:
                raise StoreError(f"cannot read what {self.host} listed: {line!r}")
            if entry["type"] == "d" and not name.startswith("."):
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


def _run(command: list[str], stdin: str = "") -> tuple[str, str]:
    """Run an XRootD client; its standard output and error, as it wrote them:
    the carriage return of a scrolled echo starts no line."""
    try:
        done = subprocess.run(command, input=stdin.encode(), capture_output=True, timeout=_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as err:
        raise StoreError(f"{command[0]} failed: {err}") from err
    out, error = done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace")
    if done.returncode:
        raise StoreError(f"{command[0]} failed: {error.strip()[-500:]}")
    return out, error


def runs_index(store: Store, directory: str) -> dict:
    """The index of one detector's and platform's run *directory*."""
    stacks = [f"{directory}/{name}" for name in store.names([directory])[directory]]
    samples = store.names(stacks)
    dates = store.names(f"{stack}/{name}" for stack in stacks for name in samples[stack])
    return {"schema": SCHEMA, "releases": {
        stack.rpartition("/")[2]: {name: dates[f"{stack}/{name}"] for name in samples[stack]}
        for stack in stacks
    }}


def reports_index(store: Store, directory: str) -> dict:
    """The index of one suite's report *directory*."""
    return {"schema": SCHEMA, "nights": store.names([directory])[directory]}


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

    if args.run_info is not None:
        run = json.loads(args.run_info.read_text())
        directory = run_path(run["suite"], run["detector"], run["platform"])
        return int(not _refreshed(args.store, directory, runs_index))
    # The reports first: tonight's must not stay unseen because the run tree
    # could not be walked.
    done = [_refreshed(args.store, report_path(args.suite), reports_index)]
    try:
        platforms = platform_directories(args.store, args.suite)
    except StoreError as err:
        print(f"ERROR: the indexes of {args.suite}'s runs are left as they were: {err}",
              file=sys.stderr)
        return 1
    done += [_refreshed(args.store, directory, runs_index) for directory in platforms]
    return int(not all(done))


def _refreshed(store: Store, directory: str, build: Callable[[Store, str], dict]) -> bool:
    """:func:`refresh`, saying how it went instead of raising."""
    try:
        refresh(store, directory, build)
    except StoreError as err:
        print(f"ERROR: {directory} has no current index: {err}", file=sys.stderr)
        return False
    print(f"Indexed: {directory}")
    return True


if __name__ == "__main__":
    sys.exit(main())
