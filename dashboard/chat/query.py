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
* no table or result has more than :data:`MAX_COLUMNS` columns, since a result's
  row is built whole, outside that limit, before any of it can be cut;
* a question's tables hold at most :data:`MAX_CELLS` values between them.
"""

from __future__ import annotations

import math
import re
import sqlite3
import statistics
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import pandas as pd

QUERY_SECONDS = 5.0
MAX_SQL_CHARS = 8000
MAX_VALUE_BYTES = 1_000_000
#: Above the widest files of the store: a run's ``run_info.json`` has a column
#: per package of its stack, about 200. With :data:`MAX_VALUE_BYTES`, a limit on
#: UTF-8 bytes, a result's row holds at most 300 MB of text, which Python can
#: need up to 1.2 GB for: one emoji makes it store every character in 4 bytes.
MAX_COLUMNS = 300
#: SQLite's own memory, every connection of the process together: the tables
#: of the questions being answered and the scratch space of their queries.
HEAP_LIMIT_BYTES = 256 * 1024 * 1024
#: Values (rows times columns) one question's tables may hold together.
MAX_CELLS = 3_000_000
MAX_TABLES = 12
#: Rows a query hands back, the characters they may take together, and the
#: most of one text value kept: a result is fetched row by row against these,
#: so no query can make the process hold more than a small result.
MAX_ROWS = 200
MAX_RESULT_BYTES = 200_000
MAX_RESULT_VALUE_CHARS = 2000
#: Values the median, stdev and percentile aggregates of one query may gather
#: between them. They keep their values in Python, outside SQLite's heap
#: limit: about 32 MB at most.
MAX_AGGREGATE_VALUES = 1_000_000

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
#: What a query may do: read tables, call functions, recurse in a CTE.
_ALLOWED = frozenset({
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
})


#: Why SQLite ran out of :data:`HEAP_LIMIT_BYTES`, which every question shares.
_MEMORY_FULL = "the memory for SQL is full: work on fewer rows or columns, or try again in a moment"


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
        self._db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, MAX_COLUMNS)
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
        if not columns:
            raise QueryError(f"{source} has no columns: nothing to load")
        width = len(columns)
        if width > MAX_COLUMNS:
            raise QueryError(f"{source} has {width:,} columns and a table holds at most {MAX_COLUMNS}: "
                             "load a smaller part of it (json_path selects one of a JSON file)")
        budget = [self.room(name)]
        kinds = [""] * width
        count = [0]

        def converted() -> Iterator[tuple]:
            # One row at a time, straight into the table: no copy of the
            # input is held, and a load past the budget stops there.
            for r in rows:
                if len(r) != width:
                    raise QueryError(f"{source} has rows of other widths than its {width} columns")
                budget[0] -= width
                if budget[0] < 0:
                    raise QueryError(
                        f"too much data: more than {count[0]:,} rows of {width} columns would "
                        f"pass this question's {MAX_CELLS:,} values; load a narrower scope"
                    )
                row = tuple(_plain(v) for v in r)
                for i, v in enumerate(row):
                    kinds[i] = _kind(kinds[i], v)
                count[0] += 1
                yield row

        bare = ", ".join(f'"{c}"' for c in columns)
        marks = ", ".join("?" * width)
        # All or nothing: a load that fails leaves the table it was to replace
        # as it was, never half replaced. The rows stream into a staging table
        # without types, since a column's type is known only once every value
        # is seen, and are then copied into one declaring them: SQL on a REAL
        # column then divides and compares as on numbers.
        self._db.execute("SAVEPOINT load")
        try:
            self._db.execute(f'DROP TABLE IF EXISTS "{_STAGING}"')
            self._db.execute(f'CREATE TABLE "{_STAGING}" ({bare})')
            self._db.executemany(f'INSERT INTO "{_STAGING}" VALUES ({marks})', converted())
            typed = ", ".join(f'"{c}" {_AFFINITY[k]}' for c, k in zip(columns, kinds))
            self._db.execute(f'DROP TABLE IF EXISTS "{name}"')
            self._db.execute(f'CREATE TABLE "{name}" ({typed})')
            self._db.execute(f'INSERT INTO "{name}" SELECT * FROM "{_STAGING}"')
            self._db.execute(f'DROP TABLE "{_STAGING}"')
        except BaseException as exc:
            # Out of memory, SQLite may have rolled the load back by itself.
            if self._db.in_transaction:
                self._db.execute("ROLLBACK TO load")
                self._db.execute("RELEASE load")
            if isinstance(exc, QueryError):
                raise
            if isinstance(exc, MemoryError):
                raise QueryError(f"could not load {name}: {_MEMORY_FULL}") from exc
            if isinstance(exc, (sqlite3.Error, OverflowError, ValueError, TypeError)):
                raise QueryError(f"could not load {name}: {exc}") from exc
            raise
        self._db.execute("RELEASE load")
        info = TableInfo(name, tuple(zip(columns, (k or "TEXT" for k in kinds))), count[0], source)
        self.tables[name] = info
        return info

    def room(self, name: str) -> int:
        """The values a table loaded as *name* may still hold: the question's
        budget less every other table's."""
        return MAX_CELLS - sum(t.rows * len(t.columns) for n, t in self.tables.items() if n != name)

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
        _AGGREGATE.left = MAX_AGGREGATE_VALUES
        self._db.set_authorizer(_authorize)
        self._db.set_progress_handler(lambda: int(time.monotonic() > deadline), 20_000)
        try:
            cursor = self._db.execute(sql)
            columns = [d[0] for d in cursor.description or ()]
            rows, size, more = [], 0, False
            for row in cursor:
                row = tuple(_clip(v) for v in row)
                size += sum(len(v) if isinstance(v, str) else 8 for v in row)
                if len(rows) == max_rows or size > MAX_RESULT_BYTES:
                    more = True
                    break
                rows.append(row)
        except sqlite3.OperationalError as exc:
            if time.monotonic() > deadline:
                raise QueryError(f"the query ran longer than {QUERY_SECONDS:.0f} s: simplify it") from exc
            raise QueryError(self._explain(exc)) from exc
        except (sqlite3.DatabaseError, sqlite3.Warning, sqlite3.ProgrammingError) as exc:
            raise QueryError(self._explain(exc)) from exc
        except MemoryError as exc:
            raise QueryError(_MEMORY_FULL) from exc
        finally:
            self._db.set_progress_handler(None, 0)
            self._db.set_authorizer(None)
        if not columns:
            raise QueryError("only a SELECT returns rows")
        return columns, rows, more

    def _explain(self, exc: Exception) -> str:
        """SQLite's message, and the loaded tables' columns when the query
        named something that is not there: a model fixes its query from that."""
        text = str(exc)
        if "user-defined aggregate" in text:
            return f"{text}: a query's aggregates take at most {MAX_AGGREGATE_VALUES:,} values; aggregate fewer rows"
        if "too many columns" in text:
            return f"{text}: name the columns you need, at most {MAX_COLUMNS}"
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
    """*columns* as SQL can name them: ``"`` cannot occur, and repeats — which
    SQL tells apart regardless of case — are numbered."""
    out: list[str] = []
    seen: set[str] = set()
    for c in columns:
        name = str(c).replace('"', "'") or "column"
        base, n = name, 2
        while name.lower() in seen:
            name, n = f"{base}_{n}", n + 1
        out.append(name)
        seen.add(name.lower())
    return out


def _plain(v):
    """*v* as a value SQLite stores: numbers, text or NULL."""
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        # SQLite's integers are 64-bit: a larger one is kept as a number.
        return v if -(2**63) <= v < 2**63 else float(v)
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


#: Where a load first puts its rows; never a table name (see :data:`_NAME`).
_STAGING = "_staging"
#: The column type each kind of column is declared with. A column of numbers
#: and text both declares none, so each value keeps its own type.
_AFFINITY = {"": "TEXT", "INTEGER": "INTEGER", "REAL": "REAL", "TEXT": "TEXT", "MIXED": ""}


def _kind(kind: str, v) -> str:
    """A column's kind so far, *kind*, given one more value *v*: INTEGER or
    REAL while every non-null value is a number, TEXT while every one is
    text, else MIXED."""
    if v is None or kind == "MIXED":
        return kind
    if isinstance(v, str):
        return "TEXT" if kind in ("", "TEXT") else "MIXED"
    if kind == "TEXT":
        return "MIXED"
    return "REAL" if isinstance(v, float) or kind == "REAL" else "INTEGER"


def _clip(v):
    """*v* as a result hands it back: a text value cut to
    :data:`MAX_RESULT_VALUE_CHARS`."""
    if isinstance(v, bytes):
        return f"<{len(v)} bytes>"
    if isinstance(v, str) and len(v) > MAX_RESULT_VALUE_CHARS:
        return v[:MAX_RESULT_VALUE_CHARS] + "…"
    return v


#: What the aggregates of the query running in this thread may still keep:
#: one budget for all of them — every aggregate of a query, in every group —
#: set when a query starts (:meth:`QueryDB.query`).
_AGGREGATE = threading.local()


class _Values:
    """An aggregate that keeps its values: in Python, outside SQLite's heap
    limit, so a query's aggregates keep :data:`MAX_AGGREGATE_VALUES` at most
    between them."""

    def __init__(self) -> None:
        self.values: list[float] = []

    def step(self, value, *_):
        if isinstance(value, (int, float)) and math.isfinite(value):
            _AGGREGATE.left = getattr(_AGGREGATE, "left", MAX_AGGREGATE_VALUES) - 1
            if _AGGREGATE.left < 0:
                raise ValueError("too many values for this query's aggregates")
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
