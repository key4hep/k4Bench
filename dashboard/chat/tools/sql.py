"""Store data loaded as SQL tables (:mod:`chat.tables`) and queried
(:mod:`chat.query`): for questions that need many values at once."""

from __future__ import annotations

import json

from chat.query import MAX_ROWS
from chat.tables import (
    GROUP_COLUMNS,
    FrameRows,
    RUN_TABLE_NAMES,
    RUN_TABLES,
    VERDICT_COLUMNS,
    file_rows,
    frame_rows,
    group_rows,
    verdict_rows,
)
from chat.tools.base import (
    DETECTOR,
    MAX_RESULT_CHARS,
    PLATFORM,
    SAMPLE,
    SUITE,
    Context,
    Tool,
    ToolError,
    clean,
    obj,
    rounded,
)
from chat.tools.files import MAX_FILE_BYTES, select, store_path


#: Report nights one table may span: each is a parsed report the pages share.
MAX_TABLE_NIGHTS = 14
MAX_TABLE_RELEASES = 15
#: Run groups one run table may span, and group-releases in all: each is a
#: listing and, the first time, a download of its runs (1-3 s each), so this
#: bounds a cold load to about half a minute.
MAX_RUN_GROUPS = 8
MAX_GROUP_RELEASES = 24


def load_table(
    ctx: Context, table: str, suite: str | None = None, nights: int = 1, until: str | None = None,
    detector: str | None = None, platform: str | None = None, sample: str | None = None,
    releases: int = 3, path: str | None = None, json_path: str | None = None,
    name: str | None = None,
) -> dict:
    name = (name or table).lower()
    if table == "file":
        if not path:
            raise ToolError("give the path of a .csv or .json store file")
        path = store_path(path)
        data, truncated = ctx.store.read_file(path, MAX_FILE_BYTES)
        if truncated:
            raise ToolError(f"{path} is larger than {MAX_FILE_BYTES // 2**20} MB")
        try:
            columns, rows = file_rows(data, path, lambda d: select(d, json_path),
                                      max_cells=ctx.db.room(name))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return _loaded(ctx, name, columns, rows, f"file {path}")
    suite = ctx.suite(suite or "")
    if table in ("verdicts", "report_groups"):
        return _load_report_table(ctx, table, name, suite, nights, until, detector, platform, sample)
    if table not in RUN_TABLE_NAMES:
        raise ToolError(f"table must be one of verdicts, report_groups, {', '.join(RUN_TABLE_NAMES)}, file")
    return _load_run_table(ctx, table, name, suite, detector, platform, sample, releases)


def _load_report_table(
    ctx: Context, table: str, name: str, suite: str, nights: int, until: str | None,
    detector: str | None, platform: str | None, sample: str | None,
) -> dict:
    all_nights = ctx.store.report_nights(suite)
    start = all_nights.index(ctx.night(suite, until))
    chosen = tuple(all_nights[start: start + max(1, min(int(nights), MAX_TABLE_NIGHTS))])
    reports = ctx.store.read_reports(suite, chosen)
    if not reports:
        raise ToolError(f"none of the {suite} reports {list(chosen)} could be read")
    columns, build = ((VERDICT_COLUMNS, verdict_rows) if table == "verdicts"
                      else (GROUP_COLUMNS, group_rows))

    def keep(g) -> bool:
        return ((not detector or g.detector == detector) and (not platform or g.platform == platform)
                and (not sample or g.sample == sample))

    # Counted before a row is built, so a load too large is refused at once.
    n = sum(len(g.verdicts) if table == "verdicts" else 1
            for night in chosen if night in reports for g in reports[night].groups if keep(g))
    if n * len(columns) > ctx.db.room(name):
        raise ToolError(f"{n:,} rows of {len(columns)} columns are more than this question's "
                        "tables may hold: ask for fewer nights or narrow the groups")
    rows = (r for night in chosen if night in reports for r in build(suite, night, reports[night], keep))
    unread = [n for n in chosen if n not in reports]
    scope = f"{suite} {table}, nights {chosen[-1]}..{chosen[0]}"
    out = _loaded(ctx, name, columns, rows, scope)
    if unread:
        out["unread_nights"] = unread
    return out


def _load_run_table(
    ctx: Context, table: str, name: str, suite: str, detector: str | None, platform: str | None,
    sample: str | None, releases: int,
) -> dict:
    spec = next(t for t in RUN_TABLES if t.name == table)
    if suite not in spec.suites:
        raise ToolError(f"{table} exists for {'/'.join(spec.suites)} runs only")
    latest = ctx.report(suite, ctx.night(suite, None))
    groups = sorted({
        (g.detector, g.platform, g.sample) for g in latest.groups
        if (not detector or g.detector == detector) and (not platform or g.platform == platform)
        and (not sample or g.sample == sample)
    })
    if not groups:
        raise ToolError(
            f"no {suite} run group matches; detectors: "
            f"{sorted({g.detector for g in latest.groups})}, samples: "
            f"{sorted({g.sample for g in latest.groups})}, platforms: "
            f"{sorted({g.platform for g in latest.groups})}"
        )
    if len(groups) > MAX_RUN_GROUPS:
        raise ToolError(
            f"{len(groups)} run groups match, more than {MAX_RUN_GROUPS} per table: give a "
            "detector, sample or platform (for one value across every group, the verdicts "
            "table is quicker)"
        )
    releases = max(1, min(int(releases), MAX_TABLE_RELEASES))
    if len(groups) * releases > MAX_GROUP_RELEASES:
        raise ToolError(
            f"{len(groups)} run groups x {releases} releases is more than "
            f"{MAX_GROUP_RELEASES} group-releases per table: ask for fewer releases or "
            "narrow the groups"
        )
    parts: list[FrameRows] = []
    empty: list[str] = []
    incomplete: list[dict] = []
    read: set[str] = set()
    group_columns = {"suite": suite}
    for det, plat, smp in groups:
        frame, coverage = ctx.store.run_table(table, suite, det, plat, smp, releases)
        group = f"{det}/{plat}/{smp}"
        part = (frame_rows(spec, frame, {**group_columns, "detector": det, "platform": plat, "sample": smp})
                if frame is not None else None)
        # Coverage as the rows built show it: a run downloaded but without
        # this table's data (a missing or malformed file, a run older than the
        # measurement) is not counted as covered.
        with_data = part.n_runs if part else 0
        listed = coverage.get("runs_listed", 0)
        got = len(part.releases) if part else 0
        if got < releases or with_data < listed:
            incomplete.append({
                "group": group, "releases": f"{got} of {releases}",
                "runs": f"{with_data} of {listed} with {table} data "
                        f"({coverage.get('runs_read', 0)} downloaded)",
            })
        if part is None or part.n_rows == 0:
            empty.append(group)
            continue
        read.update(part.releases)
        parts.append(part)
    if not parts:
        raise ToolError(f"no {table} data in the newest {releases} releases of {', '.join(empty)}")
    # Groups of one table can differ in columns (a counter some runs lack):
    # every group is aligned on all of them, NULL where it has none.
    columns = list(dict.fromkeys(c for p in parts for c in p.columns))
    n = sum(p.n_rows for p in parts)
    if n * len(columns) > ctx.db.room(name):
        raise ToolError(f"{n:,} rows of {len(columns)} columns are more than this question's "
                        "tables may hold: ask for fewer releases or narrow the groups")
    out = _loaded(ctx, name, columns, _aligned(parts, columns),
                  f"{suite} {table} runs, newest {releases} releases")
    out["releases"] = sorted(read, reverse=True)
    if empty:
        out["groups_without_data"] = empty
    if incomplete:
        # Fewer releases than asked (the sample ran in fewer), runs that could
        # not be downloaded, or runs without this table's data: an answer must
        # say what it stands on.
        out["incomplete"] = incomplete
        out["incomplete_note"] = ("These groups have less data than asked for: say so, "
                                  "with the numbers, in the answer.")
    return out


def _aligned(parts: list[FrameRows], columns: list[str]):
    """Every part's rows, as they are read, in the order of *columns*."""
    for part in parts:
        if part.columns == columns:
            yield from part.rows
            continue
        at = [part.columns.index(c) if c in part.columns else None for c in columns]
        for r in part.rows:
            yield tuple(None if i is None else r[i] for i in at)


def _loaded(ctx: Context, name: str, columns, rows, source: str) -> dict:
    info = ctx.db.load(name, columns, rows, source)
    example = ctx.db.query(f'SELECT * FROM "{info.name}" LIMIT 2')[1] if info.rows else []
    return clean({
        "table": info.name, "source": source, "rows": info.rows,
        "columns": [f"{c} {t}" for c, t in info.columns],
        "example": [dict(zip((c for c, _ in info.columns), map(rounded, r))) for r in example],
        "note": None if info.rows else "the table is empty: nothing matched",
    })


def run_sql(ctx: Context, query: str, max_rows: int = 50) -> dict:
    max_rows = max(1, min(int(max_rows), MAX_ROWS))
    columns, rows, more = ctx.db.query(query, max_rows)
    rows = [[rounded(v) for v in r] for r in rows]
    out = {"columns": columns, "rows": rows, "more_rows": more or None}
    # Fit the result in what one tool may hand the model by dropping rows,
    # never by cutting the text: a cut table reads as a whole one.
    while rows and len(json.dumps(out, ensure_ascii=False, default=str)) > MAX_RESULT_CHARS - 200:
        if len(rows) > 1:
            del rows[len(rows) // 2:]
        else:
            rows.clear()
        out["more_rows"] = True
    out["n_rows"] = len(rows)
    if not out["more_rows"]:
        del out["more_rows"]
    return out


LOAD_TABLE = Tool(
    "load_table",
    "Load data as an SQL table for the sql tool, to filter, join, aggregate and rank "
    "it exactly: the way to answer anything that needs many values (slowest, largest, "
    "how many, averages, trends, comparisons). Returns its columns and two example rows. "
    "Tables last for this question only; loading a name again replaces it. Tables:\n"
    "- verdicts: every judged metric of every run group on the newest `nights` report "
    "nights: night, detector, platform, sample, release, config ('baseline', "
    "'no_<Subdetector>', reco 'variant_*'), metric, component (reco algorithm or "
    "service; NULL for the whole job), value, baseline_median, change_pct, z_score, "
    "severity, direction, window (the change window as the dashboard writes it: "
    "BASE..ONSET, or REL..REL@RUN..RUN inside one release; group by it to keep windows "
    "apart), window_base, window_onset, window_base_run, window_onset_run, "
    "group_reliable, reason. Metrics "
    "include wall_time_s, mean_time_s (per event), peak_vmem_mb, mean_rss_anon_mb, "
    "event_size_kb, initialize_s and, per reco component, seconds_per_event.\n"
    "- report_groups: one row per run group and night: release, reliable, n_confirmed, "
    "n_watch, n_failure, job_failures, notes, ci_run.\n"
    + "".join(f"- {t.name} ({'/'.join(t.suites)} runs): {t.description}.\n" for t in RUN_TABLES)
    + "Run tables read every run of the newest `releases` releases of the run groups "
    "matching detector/platform/sample (at most " + str(MAX_RUN_GROUPS) + " groups and "
    + str(MAX_GROUP_RELEASES) + " group-releases; the first load of a run takes seconds), "
    "and carry suite, detector, platform, sample, run_id, run_date (the night it ran), "
    "release (the Key4hep release it measured) and, except machine, config columns.\n"
    "- file: any .csv or .json store file by path (json_path selects a part).",
    obj({
        "table": {"type": "string", "enum": ["verdicts", "report_groups", *RUN_TABLE_NAMES, "file"]},
        "suite": SUITE,
        "nights": {"type": "integer", "description": f"report tables: newest nights, default 1, at most {MAX_TABLE_NIGHTS}"},
        "until": {"type": "string", "description": "report tables: last night YYYY-MM-DD, default latest"},
        "detector": DETECTOR, "platform": PLATFORM, "sample": SAMPLE,
        "releases": {"type": "integer", "description": f"run tables: newest releases, default 3, at most {MAX_TABLE_RELEASES}"},
        "path": {"type": "string", "description": "file: store-relative path"},
        "json_path": {"type": "string", "description": "file: part of a JSON document, e.g. 'groups.0'"},
        "name": {"type": "string", "description": "table name, default the table's"},
    }, ["table"]),
    lambda a: f"Loading {a.get('table', '')}"
    + (f" of {a['detector']}" if a.get("detector") else "")
    + (f" ({a.get('suite')})" if a.get("suite") else ""),
    load_table,
)


SQL = Tool(
    "sql",
    "Run one SQLite SELECT over the tables loaded this question (WITH, JOIN, GROUP BY, "
    "window functions; aggregates median(x), stdev(x), percentile(x, p) besides SQLite's "
    "own). Returns at most max_rows rows; say ORDER BY and LIMIT for a ranking.",
    obj({
        "query": {"type": "string"},
        "max_rows": {"type": "integer", "description": f"default 50, at most {MAX_ROWS}"},
    }, ["query"]),
    lambda a: "Querying the loaded data",
    run_sql,
)
