"""Tests for the store's indexes: written by :mod:`k4bench.store_index` to a
local directory standing in for EOS, and read back by :mod:`k4bench.remote`."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from k4bench import remote
from k4bench.layout import RECO, SIM, index_path, report_path, run_path
from k4bench.store_index import Store, StoreError, main, refresh, runs_index

URL = "root://eos.example//eos/test/k4bench"
PLAT = "x86_64-el9-gcc16-opt"
OLD, NEW = "key4hep-2026-12-12", "key4hep-2026-12-14"
CLD = run_path(SIM, "CLD_o2_v08", PLAT)

# The XRootD clients over a local directory, as the real ones behave: a session
# prompts for every command, echoes a long one scrolled, after a carriage return,
# reports an error on stderr, and exits with 0 regardless.
XRDFS = """#!/bin/bash
shift
if [[ "${1:-}" == rm ]]; then rm "${EOS_LOCAL}$2" 2>/dev/null || exit 54; exit 0; fi
echo session >> "${EOS_LOCAL}/sessions"
prompt="[eos.example:1094] / > "
while read -r _ option path; do
    if [[ "${option}" != -l ]]; then path="${option}"; fi
    if [[ -n "${STOPS_AT:-}" && "${path}" == *"${STOPS_AT}" ]]; then exit 0; fi
    echo "${prompt}"$'\\r<'"${path}"
    if [[ -d "${EOS_LOCAL}${path}" && "${path}" != *"${LS_FAILS:-none}" ]]; then
        mode="%M jbeirer zh %10s 2026-12-15 12:57:05 "
        if [[ "${option}" != -l ]]; then mode=""; fi
        find "${EOS_LOCAL}${path}" -mindepth 1 -maxdepth 1 \\
            -printf "${ENTRY_MODE-${mode}}${path}/%f\\n"
    else
        echo "[ERROR] Server responded with an error: [3011] No such file; ${path}" >&2
    fi
done
echo "${prompt}Goodbye."
"""
XRDCP = """#!/bin/bash
[[ -z "${COPY_FAILS:-}" ]] || { echo "[ERROR] no space left" >&2; exit 51; }
dest="${4#root://eos.example/}"
[[ "${dest}" == *"?eos.atomic=1" ]] || exit 50
cp "$3" "${EOS_LOCAL}${dest%%\\?*}"
echo "${dest%%\\?*}" >> "${EOS_LOCAL}/writes"
"""


class Eos:
    """A store on a local directory, behind fake XRootD clients."""

    def __init__(self, local: Path):
        self.local = local
        self.root = local / "eos/test/k4bench"
        self.store = Store.at(URL)

    def run(self, detector: str, stack: str, sample: str, *dates: str, suite: str = SIM) -> None:
        for day in dates:
            (self.root / run_path(suite, detector, PLAT, stack, sample, day)).mkdir(parents=True)

    def index(self, directory: str) -> dict | None:
        path = self.root / index_path(directory)
        return json.loads(path.read_text()) if path.exists() else None

    def count(self, log: str) -> int:
        path = self.local / log
        return len(path.read_text().splitlines()) if path.exists() else 0


@pytest.fixture
def eos(tmp_path: Path, monkeypatch) -> Eos:
    clients = tmp_path / "bin"
    clients.mkdir()
    for name, script in (("xrdfs", XRDFS), ("xrdcp", XRDCP)):
        (clients / name).write_text(script)
        (clients / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{clients}:{os.environ['PATH']}")
    eos = Eos(tmp_path / "local")
    monkeypatch.setenv("EOS_LOCAL", str(eos.local))
    eos.run("CLD_o2_v08", OLD, "single_e", "2026-12-12", "2026-12-13")
    eos.run("CLD_o2_v08", NEW, "single_e", "2026-12-14")
    eos.run("CLD_o2_v08", NEW, "Zbb", "2026-12-14")
    for night in ("2026-12-13", "2026-12-14"):
        (eos.root / report_path(SIM, night)).mkdir(parents=True)
    return eos


RELEASES = {
    OLD: {"single_e": ["2026-12-12", "2026-12-13"]},
    NEW: {"Zbb": ["2026-12-14"], "single_e": ["2026-12-14"]},
}


# ── Writing ──────────────────────────────────────────────────────────────────


def test_the_index_says_what_the_directories_hold(eos: Eos):
    refresh(eos.store, CLD, runs_index)
    assert eos.index(CLD) == {"schema": 1, "releases": RELEASES}
    # Neither the index itself nor a hidden file of an upload is a release.
    (eos.root / CLD / ".sys.a#.index.json").touch()
    refresh(eos.store, CLD, runs_index)
    assert eos.index(CLD) == {"schema": 1, "releases": RELEASES}


def test_an_index_takes_one_session_per_level_however_long_the_history(eos: Eos):
    for day in range(1, 12):
        eos.run("CLD_o2_v08", f"key4hep-2026-11-{day:02}", "single_e", f"2026-11-{day:02}")
    runs_index(eos.store, CLD)
    assert eos.count("sessions") == 3


def test_a_job_indexes_its_own_platform_alone(eos: Eos, tmp_path: Path):
    eos.run("CLD_o3_v01", NEW, "single_e", "2026-12-14")
    run_info = tmp_path / "run_info.json"
    run_info.write_text(json.dumps({"suite": SIM, "detector": "CLD_o2_v08", "platform": PLAT}))
    assert main([URL, "--run-info", str(run_info)]) == 0
    assert eos.index(CLD) == {"schema": 1, "releases": RELEASES}
    assert eos.index(run_path(SIM, "CLD_o3_v01", PLAT)) is None


def test_a_suite_indexes_every_platform_and_its_reports(eos: Eos):
    eos.run("SiD", NEW, "single_e", "2026-12-14")
    eos.run("CLD_o2_v09", NEW, "single_e", "2026-12-14", suite=RECO)
    assert main([URL, "--suite", SIM]) == 0
    assert eos.index(CLD)["releases"] == RELEASES
    assert eos.index(run_path(SIM, "SiD", PLAT))["releases"] == {NEW: {"single_e": ["2026-12-14"]}}
    assert eos.index(report_path(SIM)) == {"schema": 1, "nights": ["2026-12-13", "2026-12-14"]}
    # No suite writes in another's tree.
    assert eos.index(run_path(RECO, "CLD_o2_v09", PLAT)) is None


def test_a_new_night_is_indexed_though_the_platforms_cannot_be_found(eos: Eos, monkeypatch, capsys):
    assert main([URL, "--suite", SIM]) == 0
    (eos.root / report_path(SIM, "2026-12-15")).mkdir()
    monkeypatch.setenv("LS_FAILS", "runs/sim/CLD")
    assert main([URL, "--suite", SIM]) == 1
    assert eos.index(report_path(SIM))["nights"][-1] == "2026-12-15"
    assert "runs/sim/CLD" in capsys.readouterr().err


def test_a_file_is_not_a_run_a_release_or_a_night(eos: Eos):
    (eos.root / CLD / NEW / "Zbb" / "2026-12-15").touch()
    (eos.root / CLD / "key4hep-2026-12-15").touch()
    (eos.root / report_path(SIM) / "2026-12-15").touch()
    assert main([URL, "--suite", SIM]) == 0
    assert eos.index(CLD)["releases"] == RELEASES
    assert eos.index(report_path(SIM))["nights"] == ["2026-12-13", "2026-12-14"]


@pytest.mark.parametrize("mode", ["", "2026-12-15 dir "])
def test_entries_in_a_form_it_does_not_know_are_not_taken_for_none(eos: Eos, monkeypatch, mode):
    monkeypatch.setenv("ENTRY_MODE", mode)
    with pytest.raises(StoreError, match="cannot read"):
        eos.store.names([CLD])


def test_a_run_another_job_files_meanwhile_is_not_lost(eos: Eos):
    # The other job's directory appears between this job's listing and its
    # write, which would replace the other's index with one lacking that run.
    readings = []

    def build(store: Store, directory: str) -> dict:
        index = runs_index(store, directory)
        if not readings:
            eos.run("CLD_o2_v08", NEW, "muon", "2026-12-14")
        readings.append(index)
        return index

    refresh(eos.store, CLD, build)
    assert eos.index(CLD)["releases"][NEW]["muon"] == ["2026-12-14"]
    assert eos.count("writes") == 2


def test_an_index_that_never_settles_is_removed(eos: Eos):
    days = iter(range(1, 30))

    def build(store: Store, directory: str) -> dict:
        eos.run("CLD_o2_v08", NEW, f"sample{next(days)}", "2026-12-14")
        return runs_index(store, directory)

    with pytest.raises(StoreError, match="kept changing"):
        refresh(eos.store, CLD, build)
    assert eos.index(CLD) is None


@pytest.mark.parametrize("failure", [
    # A session that ends early, saying nothing; a copy that does not land.
    {"STOPS_AT": f"{NEW}/single_e"}, {"COPY_FAILS": "1"},
])
def test_an_index_that_cannot_be_written_is_removed(eos: Eos, monkeypatch, capsys, failure):
    assert main([URL, "--suite", SIM]) == 0
    for name, value in failure.items():
        monkeypatch.setenv(name, value)
    assert main([URL, "--suite", SIM]) == 1
    assert eos.index(CLD) is None
    assert f"{CLD} has no current index" in capsys.readouterr().err


def test_a_directory_that_cannot_be_listed_is_not_an_empty_one(eos: Eos):
    with pytest.raises(StoreError, match="No such file"):
        eos.store.names([CLD, run_path(SIM, "CLD_o2_v08", "nope")])
    (eos.root / "empty").mkdir()
    assert eos.store.names(["empty"]) == {"empty": []}


def test_a_client_that_does_not_run_is_a_store_error(eos: Eos, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(StoreError, match="xrdfs failed"):
        eos.store.names([CLD])


@pytest.mark.parametrize("url", ["/eos/test", "https://eos.example/x", "root://eos.example"])
def test_a_store_is_named_by_its_xrootd_url(url):
    with pytest.raises(ValueError, match="not a root://"):
        Store.at(url)


# ── Reading ──────────────────────────────────────────────────────────────────


class Web:
    """The local store over HTTP, as WebEOS serves it."""

    BASE = "https://store.example"

    def __init__(self, root: Path):
        self.root = root
        self.listed: list[str] = []
        self.fails: int | None = None

    def get(self, url: str, timeout=None) -> remote.requests.Response:
        response = remote.requests.Response()
        response.url, path = url, self.root / url.removeprefix(self.BASE).strip("/")
        response.status_code = 200
        if url.endswith("index.json") and self.fails:
            response.status_code = self.fails
        elif path.is_dir():
            self.listed.append(url)
            names = (f"{p.name}/" if p.is_dir() else p.name for p in sorted(path.iterdir()))
            response._content = "".join(f'<a href="{n}">{n}</a>' for n in names).encode()
        elif path.is_file():
            response._content = path.read_bytes()
        else:
            response.status_code = 404
        return response


@pytest.fixture
def web(eos: Eos, monkeypatch) -> Web:
    web = Web(eos.root)
    monkeypatch.setattr(remote, "_get_session", lambda: web)
    return web


def _browse(web: Web, **kwargs) -> list:
    """Everything the dashboard browses the history for, key order included."""
    answers = [
        remote.list_stacks(web.BASE, SIM, "CLD_o2_v08", PLAT, **kwargs),
        remote.scan_stack_samples(web.BASE, SIM, "CLD_o2_v08", PLAT, strict=True, **kwargs),
        *(remote.list_run_dates_all_stacks(
            web.BASE, SIM, "CLD_o2_v08", PLAT, sample, strict=True, **kwargs,
        ) for sample in ("single_e", "Zbb", "absent")),
        remote.list_report_dates(web.BASE, SIM, **kwargs),
    ]
    return [list(a.items()) if isinstance(a, dict) else a for a in answers]


def test_the_index_answers_as_the_listings_do(eos: Eos, web: Web):
    # A release whose directory is empty is listed, and holds no sample.
    (eos.root / CLD / "key4hep-2026-12-10").mkdir()
    listed = _browse(web)
    assert web.listed
    main([URL, "--suite", SIM])
    web.listed.clear()
    assert _browse(web, indexed=True) == listed
    assert web.listed == []


@pytest.mark.parametrize("content", [
    None, "", "{", "[]", "null", '{"schema": 2, "releases": {}, "nights": []}', '{"schema": 1}',
    '{"schema": 1, "releases": {"key4hep-2026-12-14": ["single_e"]}, "nights": [1]}',
    '{"schema": 1, "releases": {"key4hep-2026-12-14": {"single_e": "x"}}, "nights": {}}',
])
def test_without_an_index_it_understands_a_reader_lists_the_store(eos: Eos, web: Web, content):
    if content is not None:
        for directory in (CLD, report_path(SIM)):
            (eos.root / index_path(directory)).write_text(content)
    assert _browse(web, indexed=True) == _browse(web)


@pytest.mark.parametrize("status", [403, 500, 504])
def test_an_index_that_does_not_arrive_is_read_off_the_store(eos: Eos, web: Web, status):
    main([URL, "--suite", SIM])
    web.fails = status
    assert _browse(web, indexed=True) == _browse(web)


def test_only_a_caller_that_asks_reads_the_index(eos: Eos, web: Web):
    # The nightly report judges what the store holds, whatever an index says.
    main([URL, "--suite", SIM])
    shutil.rmtree(eos.root / CLD / OLD)
    assert remote.list_stacks(web.BASE, SIM, "CLD_o2_v08", PLAT) == [NEW]
    assert remote.list_stacks(web.BASE, SIM, "CLD_o2_v08", PLAT, indexed=True) == [NEW, OLD]


def test_a_platform_never_benchmarked_is_absent_either_way(web: Web):
    for indexed in (False, True):
        with pytest.raises(remote.requests.HTTPError):
            remote.list_stacks(web.BASE, SIM, "CLD_o2_v08", "nope", indexed=indexed)


