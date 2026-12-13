"""The chat tools' store: the dashboard's own cached readers.

Reading through the same caches as the pages means a night, a blame sidecar or
a stack the viewer already has open costs the chat nothing, and the chat never
sees different data from what the page beside it draws.
"""

from __future__ import annotations

from dataclasses import dataclass

from k4bench.labels import RELEASE_PREFIX
from k4bench.provenance.stack import StackSnapshot
from k4bench.regression.models import NightlyReport
from remote_cache import (
    cached_fetch_blame,
    cached_fetch_reports,
    cached_fetch_store_file,
    cached_list_report_dates,
    cached_list_store_dir,
    list_platform_stacks,
)
from tabs.reports.stack_changes import packages_for_release, snapshot_for_release


@dataclass(frozen=True)
class DashboardStore:
    data_url: str

    def report_nights(self, suite: str) -> list[str]:
        return cached_list_report_dates(self.data_url, suite)

    def report(self, suite: str, night: str) -> NightlyReport | None:
        return cached_fetch_reports(self.data_url, suite, (night,)).get(night)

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
