"""What changed in the Key4hep stack between two releases."""

from __future__ import annotations

from chat.tools.base import DETECTOR, RELEASE, SAMPLE, SUITE, Context, Tool, ToolError, clean, obj
from k4bench.provenance.diff import diff_release_stacks


def get_stack_changes(
    ctx: Context, suite: str, platform: str, base_release: str, head_release: str,
    detector: str | None = None, sample: str | None = None,
) -> dict:
    """The Stack Changes view's own comparison (:func:`diff_release_stacks`):
    whole measured stacks only when both ends were captured completely."""
    suite = ctx.suite(suite)
    snapshots = [ctx.store.stack(suite, platform, r, detector, sample)
                 for r in (base_release, head_release)]
    packages = [
        snap.packages if snap is not None else ctx.store.packages(suite, platform, r)
        for snap, r in zip(snapshots, (base_release, head_release))
    ]
    missing = [r for r, p in zip((base_release, head_release), packages) if not p]
    if missing:
        known = ctx.store.releases(suite, platform)
        if not known:
            raise ToolError(f"{suite} has benchmarked no release on {platform}")
        raise ToolError(
            f"no recorded stack for release(s) {missing} on {platform}; the releases "
            f"benchmarked there, newest first, start {known[:12]}"
        )
    diff = diff_release_stacks(*packages, *snapshots)
    if diff.measured:
        parts = ["package versions and commits", "externals such as Geant4 and ROOT"]
        parts += [{"datasets": "Geant4 datasets", "os": "the OS"}[c] for c in diff.covered]
        source = "measured stacks: " + ", ".join(parts)
        missing_parts = [{"datasets": "Geant4 datasets", "os": "the OS"}[c]
                         for c in ("datasets", "os") if c not in diff.covered]
        if missing_parts:
            source += f" ({' and '.join(missing_parts)} not recorded at both ends, not compared)"
    else:
        uncaptured = [r for r, snap in zip((base_release, head_release), snapshots)
                      if snap is None or not snap.complete]
        source = (f"tracked git commits only: the measured stack of {', '.join(uncaptured)} "
                  "was not captured whole, so versions, externals such as Geant4 and ROOT, "
                  "and datasets were not compared")
    if diff.unknown_revisions:
        source += (f"; {len(diff.unknown_revisions)} package(s) could not be compared, their "
                   "revision unrecorded at one end, so finding no change among the rest does "
                   "not show the stacks are identical")
    changes = sorted(diff.changes, key=lambda c: (c.loaded is not True, c.name))
    rows = [clean({
        "package": c.name, "kind": c.kind, "before": c.base_value, "after": c.head_value,
        "loaded_by_benchmark": c.loaded, "repo": c.repo_url,
    }) for c in changes[:80]]
    params = {"tab": "Stack Changes", "platform": platform, "from": base_release, "to": head_release}
    if detector:
        params["detector"] = detector
    if sample:
        params["sample"] = sample
    return clean({
        "suite": suite, "platform": platform, "base_release": base_release,
        "head_release": head_release, "source": source, "n_changes": len(changes),
        "not_compared": list(diff.unknown_revisions),
        "changes": rows, "dashboard": ctx.link(suite, **params),
    })


STACK_CHANGES = Tool(
    "get_stack_changes",
    "What changed in the Key4hep stack between two releases on a platform: package "
    "versions and commits, externals such as Geant4 and ROOT, and, with a detector and "
    "sample, whether the benchmark loads each changed package.",
    obj({
        "suite": SUITE, "platform": {"type": "string"},
        "base_release": RELEASE, "head_release": RELEASE,
        "detector": DETECTOR, "sample": SAMPLE,
    }, ["suite", "platform", "base_release", "head_release"]),
    lambda a: f"Comparing the stacks {a.get('base_release', '')} → {a.get('head_release', '')}",
    get_stack_changes,
)
