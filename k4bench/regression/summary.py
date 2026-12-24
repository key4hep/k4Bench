"""The night summary: what comparing many nights takes from each one's report.

A night's ``report.json`` holds everything known about every verdict — the
metric's history, the hosts behind it, the event profile — and is read whole or
not at all. Comparing nights takes one value and one severity per metric, and the
confirmed regressions without their evidence. So each report has a small
``summary.json`` beside it::

    reports/{suite}/{night}/summary.json
        {"schema": 2, "suite": ..., "generated_at": ...,
         "groups": {column: [...]}, "values": {column: [...]},
         "regressions": {column: [...]}}

``groups`` has one entry per run group of the report, whatever became of it, and
``values`` one per metric of a whole run that has a value, naming its group by
position. A component's or region's values are left out: they count towards
their group's ``state`` and are read from the report. ``regressions`` has every
confirmed verdict of the report, components' and regions' included, with each of
its fields but the evidence behind it (:data:`EVIDENCE`). The model is the
report's own, so any suite's report is summarized and read back by the code below.

A summary says nothing its report does not, and a reader that finds none makes it
from the report (:meth:`NightSummary.of`). One whose report has since been
replaced it cannot tell from a current one, so whoever writes a report writes its
summary after it::

    python -m k4bench.regression.summary REPORT.json [REPORT.json ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from k4bench.regression.models import (
    Direction,
    MetricVerdict,
    NightlyReport,
    Severity,
    Unjudged,
)
from k4bench.regression.render import from_json as report_from_json

#: The version of the format above; a reader ignores a summary of another.
SCHEMA = 2

#: What a summary is called, beside the ``report.json`` it is of.
FILENAME = "summary.json"

#: What every row of :attr:`NightSummary.values` repeats of its group.
_INHERITED = ["detector", "platform", "sample", "k4h_release", "run_date", "reliable"]
_GROUP_COLUMNS = [*_INHERITED, "run_id", "missing_run", "state"]
_VALUE_COLUMNS = ["label", "metric", "value", "severity", "failed", "run_id", "release_date"]

#: The fields of a confirmed verdict that :attr:`NightSummary.regressions`
#: leaves out: the evidence behind it, most of a report's size.
EVIDENCE = frozenset({
    "history", "region_deltas", "event_profile", "component_deltas", "accepted_step",
})

#: The fields :attr:`NightSummary.regressions` keeps, in the verdict's order.
_REGRESSION_COLUMNS = [
    f.name for f in dataclasses.fields(MetricVerdict) if f.name not in EVIDENCE
]

#: What a stored regression's enum fields are read back as.
_ENUMS = {"severity": Severity, "direction": Direction, "unjudged": Unjudged}


def _stored(value: object) -> object:
    """*value* as JSON holds it: an enum by its value, a non-finite number as
    ``None``."""
    if isinstance(value, Severity | Direction | Unjudged):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def summarize(report: NightlyReport) -> dict:
    """The summary of *report*, as it is stored."""
    groups: dict[str, list] = {column: [] for column in _GROUP_COLUMNS}
    values: dict[str, list] = {column: [] for column in ("group", *_VALUE_COLUMNS)}
    for index, group in enumerate(report.groups):
        for column in (*_INHERITED, "run_id"):
            groups[column].append(getattr(group, column))
        groups["missing_run"].append(group.missing_run or group.unread)
        groups["state"].append(group.state.value)
        failed = group.failed_labels
        for verdict in group.verdicts:
            if (
                verdict.sub_detector is not None
                or verdict.value is None
                or not math.isfinite(verdict.value)
            ):
                continue
            values["group"].append(index)
            values["label"].append(verdict.label)
            values["metric"].append(verdict.metric)
            values["value"].append(float(verdict.value))
            values["severity"].append(verdict.severity.value)
            values["failed"].append(verdict.label in failed)
            values["run_id"].append(verdict.run_id)
            values["release_date"].append(verdict.run_date)
    regressions: dict[str, list] = {column: [] for column in _REGRESSION_COLUMNS}
    for verdict in report.regressions:
        for column in _REGRESSION_COLUMNS:
            regressions[column].append(_stored(getattr(verdict, column)))
    return {
        "schema": SCHEMA,
        "suite": report.suite,
        "generated_at": report.generated_at,
        "groups": groups,
        "values": values,
        "regressions": regressions,
    }


def _regressions(stored: dict[str, list]) -> tuple[MetricVerdict, ...]:
    """The confirmed verdicts of a stored ``regressions`` table. A column this
    version does not know is left out, as a report's reader leaves out a key.
    Raises ``ValueError`` for a table whose columns it knows are missing or of
    unequal length: it would list fewer regressions than its report has."""
    columns = {name: entries for name, entries in stored.items() if name in _REGRESSION_COLUMNS}
    if missing := [name for name in _REGRESSION_COLUMNS if name not in columns]:
        raise ValueError(f"summary regressions without {', '.join(missing)}")
    lengths = {len(entries) for entries in columns.values()}
    if len(lengths) != 1:
        raise ValueError(f"summary regression columns of lengths {sorted(lengths)}")
    rows = lengths.pop()
    verdicts = []
    for row in range(rows):
        fields = {name: entries[row] for name, entries in columns.items()}
        for name, enum in _ENUMS.items():
            if fields.get(name) is not None:
                fields[name] = enum(fields[name])
        verdicts.append(MetricVerdict(**fields))
    return tuple(verdicts)


@dataclass(frozen=True)
class NightSummary:
    """One night's summary, as two tables and the night's confirmed regressions.
    Shared by whoever reads the night, so none of them may be modified."""

    #: One row per run group: its identity (``detector``, ``platform``,
    #: ``sample``), the run it was judged on (``k4h_release``, ``run_date``,
    #: ``run_id``), whether the host was ``reliable`` (``None`` without
    #: evidence), its ``state``
    #: (:attr:`~k4bench.regression.models.RunGroupReport.state`) and
    #: ``missing_run``: whether it stands in for a run that never arrived or
    #: could not be read, and so describes no measurement.
    groups: pd.DataFrame
    #: One row per metric of a whole run: ``label``, ``metric``, ``value``, its
    #: verdict's ``severity``, whether the configuration ``failed``, the run it
    #: measured (its ``run_id`` and the
    #: ``release_date`` of the release it ran, as its verdict names them), and
    #: its group's identity, release, ``run_date`` and reliability.
    values: pd.DataFrame
    #: When its report was built: the report's own ``generated_at``, which
    #: tells a summary of one report from a summary of the report replacing it.
    generated_at: str = ""
    #: Every confirmed verdict of the report, as
    #: :attr:`NightlyReport.regressions` lists them, without the evidence
    #: (:data:`EVIDENCE`): what a view listing regressions reads, and not what
    #: one weighing a regression's evidence does.
    regressions: tuple[MetricVerdict, ...] = ()

    @classmethod
    def of(cls, report: NightlyReport) -> NightSummary:
        """The summary of *report*, the same as one stored and read back."""
        return cls.from_json(summarize(report))

    @classmethod
    def from_json(cls, data: dict) -> NightSummary:
        """The stored summary *data*; raises ``KeyError``, ``TypeError``,
        ``ValueError``, ``IndexError`` or ``AttributeError`` for one this
        version cannot read."""
        if data["schema"] != SCHEMA:
            raise ValueError(f"summary schema {data['schema']!r}, not {SCHEMA}")
        stored_groups, stored_values = data["groups"], data["values"]
        groups = pd.DataFrame({column: stored_groups[column] for column in _GROUP_COLUMNS})
        values = pd.DataFrame({column: stored_values[column] for column in _VALUE_COLUMNS})
        values["value"] = values["value"].astype(float)
        of_group = stored_values["group"]
        for column in _INHERITED:
            entries = stored_groups[column]
            values[column] = [entries[index] for index in of_group]
        return cls(
            groups, values, str(data.get("generated_at") or ""),
            _regressions(data["regressions"]),
        )


def _publish(target: Path, content: str) -> None:
    """Write *content* as *target* with one rename: a reader finds the old file
    or all of the new one."""
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(content)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m k4bench.regression.summary",
        description=f"Write the {FILENAME} of each report, beside it.",
    )
    parser.add_argument("reports", type=Path, nargs="+", metavar="REPORT.json")
    failed = 0
    for path in parser.parse_args(argv).reports:
        target = path.with_name(FILENAME)
        if path.name == FILENAME:
            print(f"ERROR: {path} is a summary, not a report", file=sys.stderr)
            failed += 1
            continue
        try:
            summary = summarize(report_from_json(json.loads(path.read_text())))
            _publish(target, json.dumps(summary, separators=(",", ":"), allow_nan=False))
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as err:
            # None is better than one of the report there was before.
            target.unlink(missing_ok=True)
            print(f"ERROR: {path} was not summarized: {err!r}", file=sys.stderr)
            failed += 1
            continue
        print(f"Summarized: {target}")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
