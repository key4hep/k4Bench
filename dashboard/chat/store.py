"""The chat tools' store: the dashboard's own cached readers.

Reading through the same caches as the pages means a night, a blame sidecar or
a stack the viewer already has open costs the chat nothing, and the chat never
sees different data from what the page beside it draws.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

import data
from k4bench.analysis.loader import judgeable_config_rows
from k4bench.labels import RELEASE_PREFIX
from k4bench.provenance.stack import StackSnapshot
from k4bench.regression.models import NightlyReport
from remote_cache import (
    cached_fetch_blame,
    cached_fetch_reports,
    cached_fetch_runs_windowed,
    cached_fetch_store_file,
    cached_list_report_dates,
    cached_list_runs,
    cached_list_stacks,
    cached_list_store_dir,
    list_platform_stacks,
)
from tabs.reports.stack_changes import packages_for_release, snapshot_for_release


#: Each run table (:data:`chat.tables.RUN_TABLES`): the run files it is built
#: from and the trend view's cached builder that builds it.
_RUN_TABLES: dict[str, tuple[data.Artifacts, Callable[[tuple[str, ...]], pd.DataFrame | None]]] = {
    "results": (data.RESULTS, data.cached_load_trend_results),
    "event_timing": (data.EVENTS, data.cached_load_trend_event_timing),
    "regions": (data.REGIONS, data.cached_load_trend_region_timing),
    "components": (data.COMPONENTS, data.cached_load_trend_component_summary),
    "algorithm_timing": (data.COMPONENTS, data.cached_load_trend_algorithm_timing),
    "phases": (data.COMPONENTS, data.cached_load_trend_phases),
    "heap": (data.HEAP, data.cached_load_trend_heap),
    "collections": (data.EVENT_SIZE, data.cached_load_trend_event_size),
    "machine": (data.MACHINE, data.cached_load_trend_machine_info),
}


@dataclass(frozen=True)
class DashboardStore:
    data_url: str
    #: Where downloaded runs are kept, shared with the pages.
    cache_dir: str = ""

    def report_nights(self, suite: str) -> list[str]:
        return cached_list_report_dates(self.data_url, suite)

    def report(self, suite: str, night: str) -> NightlyReport | None:
        return cached_fetch_reports(self.data_url, suite, (night,)).get(night)

    def read_reports(self, suite: str, nights: tuple[str, ...]) -> dict[str, NightlyReport]:
        return cached_fetch_reports(self.data_url, suite, nights)

    def blame(self, suite: str, night: str) -> dict | None:
        return cached_fetch_blame(self.data_url, suite, night)

    def stack(
        self, suite: str, platform: str, release: str, detector: str | None, sample: str | None,
    ) -> StackSnapshot | None:
        return snapshot_for_release(self.data_url, suite, platform, release, detector, sample)

    def packages(self, suite: str, platform: str, release: str) -> dict | None:
        return packages_for_release(self.data_url, suite, platform, release)

    def releases(self, suite: str, platform: str) -> list[str]:
        stacks = list_platform_stacks(self.data_url, suite, platform)
        return [s.removeprefix(RELEASE_PREFIX) for s in stacks]

    def list_dir(self, path: str) -> tuple[list[str], list[str]]:
        return cached_list_store_dir(self.data_url, path)

    def read_file(self, path: str, max_bytes: int) -> tuple[bytes, bool]:
        return cached_fetch_store_file(self.data_url, path, max_bytes)

    def run_table(
        self, table: str, suite: str, detector: str, platform: str, sample: str, releases: int,
    ) -> tuple[pd.DataFrame | None, dict]:
        """The run table *table* of one run group's newest *releases* releases
        that ran *sample*, built as the trend views build it — from only the
        files it reads, downloaded into the pages' run cache — and what it
        covers: ``releases`` read, ``runs_listed`` and ``runs_read``. A
        download that failed leaves runs out, which ``runs_read`` shows; the
        listings and the downloads are the pages' own cached ones.

        As on the pages (:func:`judgeable_config_rows`), a table built from
        other files keeps only the configs whose result says they ran to the
        end: a crashed config's partial measurements, and files no result
        backs, never reach a ranking. ``results`` itself keeps every config,
        so a failure stays visible with its return code."""
        artifacts, build = _RUN_TABLES[table]
        if table != "results":
            artifacts = tuple(dict.fromkeys((*artifacts, *data.RESULTS)))
        stacks = cached_list_stacks(self.data_url, suite, detector, platform)
        window: list[tuple[str, tuple[str, ...]]] = []
        # One listing after another, as every listing of the store is made;
        # a release without the sample is passed over, within a bound.
        for stack in stacks[: releases * 2 + 3]:
            dates = self._runs(suite, detector, platform, stack, sample)
            if dates:
                window.append((stack, tuple(sorted(dates))))
                if len(window) == releases:
                    break
        listed = sum(len(dates) for _, dates in window)
        run_dirs = cached_fetch_runs_windowed(
            self.data_url, suite, detector, platform, sample, self.cache_dir, tuple(window),
            tuple(artifacts),
        ) if window else ()
        coverage = {
            "releases": [stack.removeprefix(RELEASE_PREFIX) for stack, _ in window],
            "runs_listed": listed, "runs_read": len(run_dirs),
        }
        if not run_dirs:
            return None, coverage
        frame = build(run_dirs)
        if table != "results":
            frame = judgeable_config_rows(frame, data.cached_load_trend_results(run_dirs))
        return frame, coverage

    def _runs(self, suite: str, detector: str, platform: str, stack: str, sample: str) -> list[str]:
        try:
            return cached_list_runs(self.data_url, suite, detector, platform, stack, sample)
        except Exception as exc:  # noqa: BLE001 - a release without the sample lists nothing
            if getattr(getattr(exc, "response", None), "status_code", None) == 404:
                return []
            raise
