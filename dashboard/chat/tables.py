"""The tables the chat's SQL reads (:mod:`chat.query`): what each holds, and
how it is made from the store's data.

Three kinds:

* **report** tables, from the nightly regression reports the pages read
  (shared, cached): ``verdicts`` — every judged metric of every run group, its
  value, baseline and verdict — and ``report_groups`` — the run groups
  themselves. One night or a few; the quick and the broad ones.
* **run** tables, the dashboard's own per-run tables (the trend views'), over a
  group's newest releases: what a report does not judge — per-event
  distributions, every component counter, heap, collections, hosts.
* **file**: any CSV or JSON file of the store, for everything else.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import pandas as pd

from k4bench.labels import RELEASE_PREFIX
from k4bench.layout import RECO, SIM
from k4bench.regression.models import NightlyReport, RunGroupReport
from k4bench.regression.render import window_token


@dataclass(frozen=True)
class Totals:
    """How a run table keeps a whole beside its parts: its rows with *column*
    NULL are totals. They get a ``row_kind`` column — *total* or *part* — so
    a query never adds the two up together; with *drop*, they hold no
    measurement and are left out."""

    column: str
    total: str = ""
    part: str = ""
    drop: bool = False


@dataclass(frozen=True)
class RunTable:
    name: str
    suites: tuple[str, ...]
    #: What one row is and its main columns, for the model.
    description: str
    totals: Totals | None = None


#: The per-run tables, as the dashboard store builds them
#: (:meth:`chat.store.DashboardStore.run_table`).
RUN_TABLES: tuple[RunTable, ...] = (
    RunTable("results", (SIM, RECO),
             "one row per run and config: wall_time_s, user_cpu_s, sys_cpu_s, peak_rss_mb, "
             "peak_vmem_mb, n_events, events_per_sec, output_size_mb, returncode"),
    RunTable("event_timing", (SIM, RECO),
             "one row per run and config: per-event time (mean/median/p95/std/trimmed_mean"
             "_time_s) and RSS statistics"),
    RunTable("regions", (SIM,),
             "one row per run, config, attribution and sub-detector: Geant4 time per event "
             "spent in each sub-detector (median_time_s, mean_time_s). Every time appears "
             "twice, once per attribution ('at_location': where the step happened, "
             "'by_birth': where its track was born): always filter on one"),
    RunTable("components", (RECO,),
             "one row per run, config and component (algorithm or service): seconds_per_"
             "event, seconds, coverage, p50_s, p95_s, cpu_s_per_event, instructions_per_"
             "event, cycles_per_event; heap allocation traffic: allocations_per_event, "
             "allocated_bytes_per_event (bytes allocated, most freed again) ...",
             Totals("component", drop=True)),
    RunTable("algorithm_timing", (RECO,),
             "one row per run, config and algorithm: its per-event time distribution "
             "(mean/median/p95/std_time_s)"),
    RunTable("phases", (RECO,),
             "per run, config and phase (configure/initialize/start/execute/finalize ...): "
             "row_kind 'phase_total' (component NULL, the whole phase) and, for some phases, "
             "row_kind 'component' rows with each component's own seconds in it. Never sum "
             "both kinds: a phase total already contains its components",
             Totals("component", "phase_total", "component")),
    RunTable("heap", (RECO,),
             "the heap held, not what is allocated (that is in components): per run and "
             "config, row_kind 'job_total' (component NULL, the whole job) and row_kind "
             "'component' rows: typical_mb, largest_mb, working_set_median/p95/max_mb, "
             "growth_mb_per_event (held heap growing per event), retained_mb, leak, "
             "stepped_mb. Never sum both kinds",
             Totals("component", "job_total", "component")),
    RunTable("collections", (SIM, RECO),
             "per run, config and output file: row_kind 'file_total' (collection NULL, the "
             "whole event) and row_kind 'collection' rows: compressed_kb, uncompressed_kb, "
             "type. Never sum both kinds",
             Totals("collection", "file_total", "collection")),
    RunTable("machine", (SIM, RECO),
             "one row per run: hostname, cpu_model, cores, load averages, RAM, swap, "
             "cpu_steal_pct, thermal_throttle_events"),
)
RUN_TABLE_NAMES = tuple(t.name for t in RUN_TABLES)

#: Columns a run table names its own way, renamed to the names the report
#: tables use, so the two join: a sim region table's ``detector`` is a
#: sub-detector, ``k4h_release_date`` the release a run measured, ``label`` its
#: config.
_RENAMED = {"detector": "subdetector", "k4h_release_date": "release", "label": "config"}
#: Frame columns that only serve the dashboard's plots, or repeat another:
#: ``k4h_release`` is ``release`` with its prefix.
_DROPPED = frozenset({"x_date", "k4h_release"})

VERDICT_COLUMNS = (
    "suite", "night", "detector", "platform", "sample", "release", "run_id", "config",
    "metric", "family", "component", "value", "baseline_median", "baseline_mad",
    "change_pct", "z_score", "severity", "direction", "window", "window_base",
    "window_onset", "window_base_run", "window_onset_run", "group_reliable", "reason",
)
GROUP_COLUMNS = (
    "suite", "night", "detector", "platform", "sample", "release", "run_id", "reliable",
    "n_confirmed", "n_watch", "n_failure", "job_failures", "notes", "ci_run",
)
#: The most of a verdict's reason kept: what the engine saw, not an essay.
REASON_CHARS = 200


def _val(x):
    return getattr(x, "value", x)


def release_of(group: RunGroupReport) -> str | None:
    """The Key4hep release *group* measured, as a date. Not its ``run_date``:
    that is the night the benchmark ran, which re-measures a release whenever
    no new one was published."""
    return group.k4h_release.removeprefix(RELEASE_PREFIX) or None


def verdict_rows(suite: str, night: str, report: NightlyReport, keep=lambda g: True) -> Iterator[tuple]:
    """Every verdict of *report*'s groups that *keep* keeps, in
    :data:`VERDICT_COLUMNS` order. ``window`` is the change window as the
    dashboard writes it (``REL..REL@RUN..RUN`` inside one release), so two
    windows of one release stay apart."""
    for g in report.groups:
        if not keep(g):
            continue
        for v in g.verdicts:
            window = (window_token(v.last_accepted_run_date, v.onset_run_date,
                                   v.last_accepted_run_id, v.onset_run_id)
                      if v.onset_run_date else None)
            yield (
                suite, night, g.detector, g.platform, g.sample, v.run_date, v.run_id, v.label,
                v.metric, v.metric_family, v.sub_detector, v.value, v.baseline_median,
                v.baseline_mad, None if v.pct_change is None else v.pct_change * 100,
                v.z_score, _val(v.severity), _val(v.direction), window,
                v.last_accepted_run_date, v.onset_run_date, v.last_accepted_run_id,
                v.onset_run_id, g.reliable, (v.reason or "")[:REASON_CHARS] or None,
            )


def group_rows(suite: str, night: str, report: NightlyReport, keep=lambda g: True) -> Iterator[tuple]:
    """Every run group of *report* that *keep* keeps, in :data:`GROUP_COLUMNS` order."""
    for g in report.groups:
        if keep(g):
            yield (
                suite, night, g.detector, g.platform, g.sample, release_of(g), g.run_id,
                g.reliable, len(g.regressions), len(g.watches), len(g.failures),
                " | ".join(m[:300] for m in g.job_failures[:5]) or None,
                " | ".join(m[:300] for m in g.notes[:5]) or None,
                g.github_run_url,
            )


@dataclass(frozen=True)
class FrameRows:
    """One run group's part of a run table, its rows not yet read."""

    columns: list[str]
    n_rows: int
    #: Runs, and releases, with at least one row.
    n_runs: int
    releases: frozenset[str]
    rows: Iterator[tuple]


def frame_rows(table: RunTable, frame: pd.DataFrame, group: dict[str, str]) -> FrameRows:
    """*frame*, a run table *table*, as columns and rows: led by the *group*
    columns that say which run group they are of, with its totals told from
    its parts (:class:`Totals`). The rows are read only when iterated."""
    totals = table.totals
    if totals is not None and totals.column in frame.columns:
        whole = frame[totals.column].isna()
        if totals.drop:
            frame = frame[~whole]
        else:
            frame = frame.assign(row_kind=whole.map({True: totals.total, False: totals.part}))
    frame = frame.drop(columns=[c for c in frame.columns if c in _DROPPED])
    frame = frame.rename(columns={c: _RENAMED[c] for c in frame.columns if c in _RENAMED})
    # A column the group columns already give (``results`` has ``platform``).
    frame = frame.drop(columns=[c for c in frame.columns if c in group])
    keys = [c for c in ("release", "run_id") if c in frame.columns]
    runs = frame[keys].drop_duplicates() if keys and len(frame) else frame.iloc[0:0]
    releases = (frozenset(str(_date(r)) for r in frame["release"].dropna().unique())
                if "release" in frame.columns else frozenset())
    lead = tuple(group.values())
    return FrameRows(
        [*group, *map(str, frame.columns)], len(frame), len(runs), releases,
        (lead + tuple(r) for r in frame.itertuples(index=False, name=None)),
    )


def _date(v):
    return v.date().isoformat() if isinstance(v, pd.Timestamp) else v


def file_rows(
    data: bytes, path: str, select=None, max_cells: int | None = None,
) -> tuple[list[str], Iterator[tuple]]:
    """A store file as a table: a CSV as it is; a JSON document — or the part
    *select* picks of it — as a list of records (one row each), an object of
    records (one row each, its key in ``key``), or one object (one row). Rows
    are read as they are iterated; a JSON table past *max_cells* values is
    refused before it is built."""
    if path.endswith((".csv", ".tsv")):
        text = data.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text), delimiter="\t" if path.endswith(".tsv") else ",")
        header = next(reader, None)
        if not header:
            raise ValueError(f"{path} is empty")

        def rows() -> Iterator[tuple]:
            for n, r in enumerate(reader, 2):
                if not r:
                    continue  # a blank line
                if len(r) > len(header):
                    raise ValueError(f"line {n} of {path} has {len(r)} cells for {len(header)} columns")
                yield _typed(r + [""] * (len(header) - len(r)))
        return header, rows()
    if not path.endswith(".json"):
        raise ValueError("only .csv, .tsv and .json files load as tables; read others with "
                         "read_store_file")
    doc = json.loads(data)
    doc = select(doc) if select else doc
    if isinstance(doc, list):
        records = [r if isinstance(r, dict) else {"value": r} for r in doc]
    elif isinstance(doc, dict) and doc and all(isinstance(v, dict) for v in doc.values()):
        records = [{"key": k, **v} for k, v in doc.items()]
    elif isinstance(doc, dict):
        records = [doc]
    else:
        raise ValueError("that part of the document is a single value, not a table")
    if max_cells is not None:
        # The columns json_normalize(max_level=1) makes: an object's keys
        # become columns of their own.
        keys = {f"{k}.{kk}" if isinstance(v, dict) and v else k
                for r in records for k, v in r.items()
                for kk in (v if isinstance(v, dict) and v else (None,))}
        if len(records) * max(1, len(keys)) > max_cells:
            raise ValueError(f"{path}: {len(records):,} records of {len(keys)} keys are more than "
                             f"this question's tables may hold; select a part with json_path")
    frame = pd.json_normalize(records, max_level=1)
    frame = frame.map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return [str(c) for c in frame.columns], frame.itertuples(index=False, name=None)


def _typed(row: Sequence[str]) -> tuple:
    out = []
    for cell in row:
        try:
            out.append(int(cell))
        except ValueError:
            try:
                out.append(float(cell))
            except ValueError:
                out.append(cell if cell != "" else None)
    return tuple(out)
