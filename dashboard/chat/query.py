"""The chat's SQL: tables of store data the model loads, then queries.

A question such as "which reco algorithm is the slowest overall?" needs every
one of hundreds of numbers, far more than a model can read in its prompt, and
an exact sort over them. So the model loads the data as tables
(:mod:`chat.tables`) into a database of its own and asks for the rows it
wants; only those come back to it.

The database is SQLite in memory, one per question, dropped with it. Its SQL
comes from a model anyone can talk to, so it may only read:

* an authorizer refuses everything but reading tables and calling functions —
  no writes, no ``ATTACH`` (a file on disk), no ``PRAGMA``;
* one statement per call, at most :data:`MAX_SQL_CHARS` long;
* a query running longer than :data:`QUERY_SECONDS` is interrupted;
* no string or blob it builds exceeds :data:`MAX_VALUE_BYTES`, and SQLite as a
  whole never holds more than :data:`HEAP_LIMIT_BYTES` (process-wide, so the
  chat can never take the dashboard's memory);
* a question's tables hold at most :data:`MAX_CELLS` values between them.
"""

from __future__ import annotations

import math
import re
import sqlite3
import statistics
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

QUERY_SECONDS = 5.0
MAX_SQL_CHARS = 8000
MAX_VALUE_BYTES = 1_000_000
#: SQLite's own memory, every connection of the process together: the tables
#: of the questions being answered and the scratch space of their queries.
HEAP_LIMIT_BYTES = 256 * 1024 * 1024
#: Values (rows times columns) one question's tables may hold together.
MAX_CELLS = 3_000_000
MAX_TABLES = 12
#: Rows a query hands back.
MAX_ROWS = 200

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
#: What a query may do: read tables, call functions, recurse in a CTE.
_ALLOWED = frozenset({
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
})


class QueryError(Exception):
    """A load or query that could not be done; the message says why."""


@dataclass(frozen=True)
class TableInfo:
    name: str
    columns: tuple[tuple[str, str], ...]
    rows: int
    #: What was loaded, in the words of the load that made it.
    source: str


class QueryDB:
    """One question's tables (see the module docstring)."""

    def __init__(self) -> None:
        self._db = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self._db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        self._db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, MAX_SQL_CHARS * 4)
        self._db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        self._db.execute(f"PRAGMA hard_heap_limit = {HEAP_LIMIT_BYTES}")
        self._db.execute("PRAGMA temp_store = MEMORY")
        self._db.create_aggregate("median", 1, _Median)
        self._db.create_aggregate("stdev", 1, _Stdev)
        self._db.create_aggregate("percentile", 2, _Percentile)
        self.tables: dict[str, TableInfo] = {}

    def close(self) -> None:
        self._db.close()

    # ── loading ──────────────────────────────────────────────────────────────

    def load(
        self, name: str, columns: Sequence[str], rows: Iterable[Sequence], source: str,
    ) -> TableInfo:
        """Make table *name* — replacing one of that name — from *rows*, each
        a sequence of plain values in the order of *columns*."""
        if not _NAME.match(name):
            raise QueryError("a table name is lower-case letters, digits and _, starting with a letter")
        if name not in self.tables and len(self.tables) >= MAX_TABLES:
            raise QueryError(f"at most {MAX_TABLES} tables per question; reuse a name to replace one")
        columns = _column_names(columns)
        rows = [tuple(_plain(v) for v in r) for r in rows]
        held = sum(t.rows * len(t.columns) for n, t in self.tables.items() if n != name)
        if held + len(rows) * len(columns) > MAX_CELLS:
            raise QueryError(
                f"too much data: {len(rows)} rows of {len(columns)} columns would pass this "
                f"question's {MAX_CELLS:,} values; load a narrower scope"
            )
        types = tuple(_affinity(r[i] for r in rows) for i in range(len(columns)))
        quoted = ", ".join(f'"{c}" {t}' for c, t in zip(columns, types))
        marks = ", ".join("?" * len(columns))
        try:
            self._db.execute(f'DROP TABLE IF EXISTS "{name}"')
            self._db.execute(f'CREATE TABLE "{name}" ({quoted})')
            self._db.executemany(f'INSERT INTO "{name}" VALUES ({marks})', rows)
        except sqlite3.Error as exc:
            self._db.execute(f'DROP TABLE IF EXISTS "{name}"')
            self.tables.pop(name, None)
            raise QueryError(f"could not load {name}: {exc}") from exc
        info = TableInfo(name, tuple(zip(columns, types)), len(rows), source)
        self.tables[name] = info
        return info

    # ── querying ─────────────────────────────────────────────────────────────

    def query(self, sql: str, max_rows: int = MAX_ROWS) -> tuple[list[str], list[tuple], bool]:
        """The columns and first *max_rows* rows of one read-only statement,
        and whether it had more."""
        sql = (sql or "").strip().rstrip(";").strip()
        if not sql:
            raise QueryError("give one SELECT statement")
        if len(sql) > MAX_SQL_CHARS:
            raise QueryError(f"a query is at most {MAX_SQL_CHARS} characters")
        if not self.tables:
            raise QueryError("no table is loaded yet: call load_table first")
        deadline = time.monotonic() + QUERY_SECONDS
        self._db.set_authorizer(_authorize)
        self._db.set_progress_handler(lambda: int(time.monotonic() > deadline), 20_000)
        try:
            cursor = self._db.execute(sql)
            columns = [d[0] for d in cursor.description or ()]
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as exc:
            if time.monotonic() > deadline:
                raise QueryError(f"the query ran longer than {QUERY_SECONDS:.0f} s: simplify it") from exc
            raise QueryError(self._explain(exc)) from exc
        except (sqlite3.DatabaseError, sqlite3.Warning, sqlite3.ProgrammingError) as exc:
            raise QueryError(self._explain(exc)) from exc
        finally:
            self._db.set_progress_handler(None, 0)
            self._db.set_authorizer(None)
        if not columns:
            raise QueryError("only a SELECT returns rows")
        return columns, rows[:max_rows], len(rows) > max_rows

    def _explain(self, exc: Exception) -> str:
        """SQLite's message, and the loaded tables' columns when the query
        named something that is not there: a model fixes its query from that."""
        text = str(exc)
        if "no such" in text or "not authorized" in text:
            known = "; ".join(
                f"{t.name}({', '.join(c for c, _ in t.columns)})" for t in self.tables.values()
            )
            hint = " (only reading is allowed)" if "not authorized" in text else ""
            return f"{text}{hint}. Loaded: {known}"
        return text


def _authorize(action: int, *_args) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def _column_names(columns: Sequence[str]) -> list[str]:
    """*columns* as SQL can name them: ``"`` cannot occur, and repeats are numbered."""
    out: list[str] = []
    for c in columns:
        name = str(c).replace('"', "'") or "column"
        base, n = name, 2
        while name in out:
            name, n = f"{base}_{n}", n + 1
        out.append(name)
    return out


def _plain(v):
    """*v* as a value SQLite stores: numbers, text or NULL."""
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, pd.Timestamp):
        if v is pd.NaT:
            return None
        # A date as the store writes dates, so a filter on one matches.
        return v.date().isoformat() if v == v.normalize() else v.isoformat()
    if v is pd.NA or v is pd.NaT:
        return None
    item = getattr(v, "item", None)  # numpy scalars
    if callable(item):
        try:
            return _plain(item())
        except (TypeError, ValueError):
            pass
    return str(v)


def _affinity(values: Iterable) -> str:
    """The column type of *values*: INTEGER or REAL when every non-null one is
    a number, else TEXT."""
    kind = ""
    for v in values:
        if v is None:
            continue
        if isinstance(v, str):
            return "TEXT"
        kind = "REAL" if isinstance(v, float) or kind == "REAL" else "INTEGER"
    return kind or "TEXT"


class _Values:
    def __init__(self) -> None:
        self.values: list[float] = []

    def step(self, value, *_):
        if isinstance(value, (int, float)) and math.isfinite(value):
            self.values.append(float(value))


class _Median(_Values):
    def finalize(self):
        return statistics.median(self.values) if self.values else None


class _Stdev(_Values):
    def finalize(self):
        return statistics.stdev(self.values) if len(self.values) > 1 else None


class _Percentile(_Values):
    """``percentile(x, p)``: the *p*-th percentile (0-100) of *x*, interpolated."""

    def __init__(self) -> None:
        super().__init__()
        self.p: float | None = None

    def step(self, value, p=None):
        super().step(value)
        if isinstance(p, (int, float)):
            self.p = float(p)

    def finalize(self):
        if not self.values or self.p is None or not 0 <= self.p <= 100:
            return None
        s = sorted(self.values)
        k = (len(s) - 1) * self.p / 100
        lo = math.floor(k)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)
