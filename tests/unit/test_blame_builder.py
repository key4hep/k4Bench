"""Unit tests for :mod:`k4bench.blame.builder` — turning a nightly report plus
injected provenance/GitHub access into a :class:`BlameReport`, offline."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import yaml

from k4bench.blame.builder import build_blame_report, night
from k4bench.blame.builder.night import _detector_switch_boundaries
from k4bench.blame.builder.ranking import _packages_changed
from k4bench.blame.comment import CommentPolicy
from k4bench.blame.github import (
    FilePatch,
    GitHubClient,
    RateLimitError,
    RepoResolution,
    diff_sample,
)
from k4bench.blame.models import CandidatePR, StepAssessment
from k4bench.blame.rank import Ranking, RankResult
from k4bench.blame.rank import StepAssessment as RankStepAssessment
from k4bench.provenance.stack import StackSnapshot
from k4bench.regression.models import (
    AcceptedStep,
    ComponentDelta,
    Direction,
    MetricVerdict,
    NightlyReport,
    RegionDelta,
    ReleasePoint,
    RunGroupReport,
    Severity,
)

_PLAT = "x86_64-almalinux9-gcc14.2.0-opt"
_GH = "https://github.com/key4hep/k4geo.git"
_GL = "https://gitlab.cern.ch/acts/OpenDataDetector.git"


def _verdict(*, onset="2026-07-04", base="2026-07-03", metric="wall_time_s",
             severity=Severity.CONFIRMED, sub=None,
             detector="ALLEGRO_o1_v03", sample="single_e",
             label="baseline") -> MetricVerdict:
    return MetricVerdict(
        detector=detector, platform=_PLAT, sample=sample,
        label=label, metric_family="time", metric=metric, sub_detector=sub,
        run_id="2026-07-05", run_date="2026-07-05", value=120.0,
        baseline_median=100.0, baseline_mad=1.0, pct_change=0.2, z_score=6.0,
        severity=severity, direction=Direction.UP, reason="step",
        onset_run_id=onset, onset_run_date=onset,
        last_accepted_run_id=base, last_accepted_run_date=base,
    )


def _report(verdicts) -> NightlyReport:
    group = RunGroupReport(
        detector="ALLEGRO_o1_v03", platform=_PLAT, sample="single_e",
        k4h_release="key4hep-2026-07-05", run_date="2026-07-05", run_id="2026-07-05",
        verdicts=list(verdicts),
    )
    return NightlyReport(generated_at="2026-07-05T00:00:00", groups=[group])


def _report_groups(*group_verdicts: tuple[str, str, list[MetricVerdict]]) -> NightlyReport:
    """A report with one group per ``(detector, sample, verdicts)`` triple —
    for scenarios spanning more than one run group."""
    groups = [
        RunGroupReport(
            detector=detector, platform=_PLAT, sample=sample,
            k4h_release="key4hep-2026-07-05", run_date="2026-07-05", run_id="2026-07-05",
            verdicts=verdicts,
        )
        for detector, sample, verdicts in group_verdicts
    ]
    return NightlyReport(generated_at="2026-07-05T00:00:00", groups=groups)


def _pkgs(commit: str, url: str = _GH) -> dict:
    return {"commit": commit, "version": "develop", "repo_url": url}


def _provenance(mapping):
    """A ``(platform, release) -> packages`` lookup from an explicit dict."""
    return lambda platform, release: mapping.get((platform, release))


def _stub_resolve(monkeypatch, fn):
    monkeypatch.setattr(night, "resolve_repo_prs", fn)


def test_bounded_window_collects_candidates(monkeypatch):
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40), "dd4hep": _pkgs("d" * 40, _GH)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40), "dd4hep": _pkgs("d" * 40, _GH)},
    })

    def fake_resolve(client, slug, base, head):
        return RepoResolution(candidates=[
            CandidatePR(repo=slug, number=10, title="t", author="a", url="u",
                        files=("FCCee/ALLEGRO/x.xml",), additions=5, deletions=1),
        ])
    _stub_resolve(monkeypatch, fake_resolve)

    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance, github=GitHubClient(),
    )
    assert len(blame.entries) == 1
    entry = blame.entries[0]
    assert entry.onset_release == "2026-07-04" and entry.base_release == "2026-07-03"
    assert entry.n_unchanged == 1  # dd4hep didn't move
    assert [r.package for r in entry.repos] == ["k4geo"]  # only k4geo changed
    cand = entry.candidates[0]
    assert cand.number == 10
    # The builder collects candidates but does not rank them: score/description
    # are left for the ranking stage to fill.
    assert cand.score == 0.0 and cand.description == ""


def test_same_stack_window_without_a_harness_lookup_is_skipped(monkeypatch):
    # A same-release window is attributable only through the harness's own
    # commits — the stack is identical by construction. With no harness lookup
    # injected nobody can look, so the window is dropped rather than recorded
    # as a window where nothing moved. (Injected, it is attributed: see
    # test_a_same_release_window_is_attributed_to_the_harness_alone.)
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    provenance = _provenance({(_PLAT, "2026-07-04"): {"k4geo": _pkgs("a" * 40)}})
    blame = build_blame_report(
        _report([_verdict(onset="2026-07-04", base="2026-07-04")]),
        packages_for_release=provenance, github=GitHubClient(),
    )
    assert blame.entries == ()


def test_open_window_is_skipped(monkeypatch):
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    v = _verdict()
    open_v = dataclasses.replace(
        v, last_accepted_run_date=None, last_accepted_run_id=None,
    )
    blame = build_blame_report(
        _report([open_v]), packages_for_release=_provenance({}), github=GitHubClient(),
    )
    assert blame.entries == ()


def test_a_window_spanning_a_detector_version_switch_is_attributed(monkeypatch):
    # The switch is made in k4Bench's own configuration, so the ranker sees it
    # among the candidates; the window is attributed like any other.
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    switched = dataclasses.replace(
        _verdict(detector="ALLEGRO_o1_v04"), last_accepted_detector="ALLEGRO_o1_v03",
    )
    blame = build_blame_report(
        _report([switched]), packages_for_release=provenance, github=GitHubClient(),
    )
    assert [e.detector for e in blame.entries] == ["ALLEGRO_o1_v04"]


def test_a_detector_switch_inside_the_history_is_no_stack_boundary():
    # An older boundary where the geometry changed is not "no package moved",
    # whatever the release diff says.
    history = (
        ReleasePoint("2026-07-01", 100.0, 1, 1, Severity.OK, Direction.NONE,
                     detector="ALLEGRO_o1_v03"),
        ReleasePoint("2026-07-02", 110.0, 1, 1, Severity.OK, Direction.NONE),
        ReleasePoint("2026-07-03", 110.0, 1, 1, Severity.OK, Direction.NONE),
    )
    v = dataclasses.replace(_verdict(detector="ALLEGRO_o1_v04"), history=history)
    changed = _packages_changed(v, lambda *a: 0)
    assert changed == {"2026-07-01": None, "2026-07-02": None, "2026-07-03": 0}
    assert _detector_switch_boundaries([v]) == {
        (_PLAT, "2026-07-01", _PLAT, "2026-07-02"),
    }


def test_missing_provenance_is_skipped(monkeypatch):
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    # Only the head release is known; the baseline aged off CVMFS → no diff.
    provenance = _provenance({(_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)}})
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance, github=GitHubClient(),
    )
    assert blame.entries == ()


def test_no_github_writes_diffs_without_candidates():
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance, github=None,
    )
    entry = blame.entries[0]
    assert entry.repos[0].package == "k4geo"
    assert entry.repos[0].compare_url  # the diff is still recorded
    assert entry.candidates == []      # but no PRs without a client
    # Nobody looked, which is not the same as finding none.
    assert entry.repos[0].commits_unavailable and not entry.repos[0].searched


def test_no_github_never_reads_as_likely_external(monkeypatch):
    from k4bench.blame.evidence import ExternalChange
    from k4bench.blame.prompt import StepAssessment

    monkeypatch.setattr(
        "k4bench.blame.builder.night._external_facts",
        lambda *a, **k: (ExternalChange("s", "Geant4", "11.4.2", "11.4.3", "pin"),),
    )
    ranker = _FakeRanker(assessment=StepAssessment("real_change", "held"))
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED, github=None, ranker=ranker,
    )
    assert blame.entries[0].external_changes
    assert not blame.entries[0].likely_external
    assert ranker.requests == []       # an incomplete candidate set is not judged


def test_rate_limit_degrades_to_diffs_only(monkeypatch):
    def boom(*a, **k):
        raise RateLimitError("throttled")
    _stub_resolve(monkeypatch, boom)
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance, github=GitHubClient(),
    )
    # The regression is still recorded with its diff; it just has no candidates,
    # and the repo says so — "never asked" must not read as "empty range".
    assert len(blame.entries) == 1
    assert blame.entries[0].candidates == []
    assert blame.entries[0].repos[0].package == "k4geo"
    assert blame.entries[0].repos[0].commits_unavailable is True


def test_rate_limit_midway_marks_remaining_repos_and_suppresses_ranking(monkeypatch):
    calls = []

    def resolve_then_throttle(client, slug, base, head):
        calls.append(slug)
        if len(calls) == 1:
            return RepoResolution(candidates=[
                CandidatePR(repo=slug, number=10, title="t", author="a", url="u"),
            ])
        raise RateLimitError("throttled")
    _stub_resolve(monkeypatch, resolve_then_throttle)
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40),
                                "dd4hep": _pkgs("d" * 40, _GH)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40),
                                "dd4hep": _pkgs("e" * 40, _GH)},
    })
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(90.0, "confident")})
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance,
        github=GitHubClient(), ranker=ranker,
    )
    entry = blame.entries[0]
    flags = {r.package: r.commits_unavailable for r in entry.repos}
    assert sum(flags.values()) == 1        # the throttled repo is flagged …
    assert entry.discovery_incomplete      # … so the entry says it saw a partial set
    # … and the partial candidate set is never ranked: a "most likely" over
    # candidates that were never examined would overclaim.
    assert ranker.requests == []
    assert all(c.score == 0.0 and c.description == "" for c in entry.candidates)


def test_resolution_error_marks_repo_unavailable(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("connection reset")
    _stub_resolve(monkeypatch, boom)
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance, github=GitHubClient(),
    )
    # A transient network/JSON failure is not an empty range either.
    assert blame.entries[0].repos[0].commits_unavailable is True


def test_non_github_repo_gets_diff_but_no_resolution(monkeypatch):
    calls = []
    def spy_resolve(client, slug, base, head):
        calls.append(slug)
        return RepoResolution()
    _stub_resolve(monkeypatch, spy_resolve)
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"opendatadetector": _pkgs("a" * 40, _GL)},
        (_PLAT, "2026-07-04"): {"opendatadetector": _pkgs("c" * 40, _GL)},
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance, github=GitHubClient(),
    )
    repo = blame.entries[0].repos[0]
    assert repo.package == "opendatadetector"
    assert repo.repo is None          # not a GitHub slug
    assert repo.compare_url           # GitLab compare link still resolves
    assert calls == []                # GitHub was never asked


def test_watch_verdict_gets_no_blame():
    # Only CONFIRMED regressions are attributed; a WATCH has no confirmed onset.
    provenance = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    blame = build_blame_report(
        _report([_verdict(severity=Severity.WATCH)]),
        packages_for_release=provenance, github=None,
    )
    assert blame.entries == ()


# ── Ranking stage ─────────────────────────────────────────────────────────────

class _FakeRanker:
    """Records the requests it sees and returns a scripted result (or raises)."""

    def __init__(self, mapping=None, exc=None, assessment=None):
        self.mapping = mapping or {}
        self.exc = exc
        self.assessment = assessment
        self.requests = []

    def rank(self, request):
        self.requests.append(request)
        if self.exc is not None:
            raise self.exc
        return RankResult(rankings=self.mapping, assessment=self.assessment)


_MOVED = _provenance({
    (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
    (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
})


def _two_candidates(monkeypatch):
    def fake_resolve(client, slug, base, head):
        return RepoResolution(
            candidates=[
                CandidatePR(repo=slug, number=10, title="t10", author="a", url="u10"),
                CandidatePR(repo=slug, number=11, title="t11", author="a", url="u11"),
            ],
            patches={10: "diff for 10", 11: "diff for 11"},
        )
    _stub_resolve(monkeypatch, fake_resolve)


def test_a_reco_report_is_ranked_as_a_reco_job_with_its_component_movements(monkeypatch):
    _two_candidates(monkeypatch)
    moved = (ComponentDelta("MyConformalTracking", 2.25, 3.37, 1.12, package="conformaltracking"),)
    verdict = dataclasses.replace(_verdict(metric="mean_time_s"), component_deltas=moved)
    ranker = _FakeRanker()
    build_blame_report(
        dataclasses.replace(_report([verdict]), suite="reco"),
        packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    (request,) = ranker.requests
    assert request.suite == "reco"
    assert request.metrics[0].components == moved


def test_truncation_reason_reaches_sidecar_and_suppresses_ranking(monkeypatch):
    def incomplete_files(client, slug, base, head):
        return RepoResolution(
            candidates=[
                CandidatePR(
                    repo=slug, number=10, title="wide PR", author="a", url="u"
                ),
            ],
            truncation_reasons={"changed_files_incomplete"},
        )

    _stub_resolve(monkeypatch, incomplete_files)
    ranker = _FakeRanker({
        ("key4hep/k4geo", 10): Ranking(99.0, "must never be used"),
    })

    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    repo = blame.entries[0].repos[0]

    assert repo.truncated
    assert repo.truncation_reasons == ("changed_files_incomplete",)
    assert ranker.requests == []
    restored = type(blame).from_json(blame.to_json()).entries[0].repos[0]
    assert restored.truncation_reasons == ("changed_files_incomplete",)


def test_ranker_scores_land_on_the_right_candidate(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(72.0, "raises the step count")})
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    cands = {c.number: c for c in blame.entries[0].candidates}
    assert cands[10].score == 72.0 and cands[10].description == "raises the step count"
    assert cands[10].ranked
    # A candidate a partial response left out stays *unranked* — the "no
    # judgement" state, not a 0/100 the model never gave. Downstream this is
    # what keeps an unasked pull request from clearing a comment threshold.
    assert not cands[11].ranked
    assert cands[11].score == 0.0 and cands[11].description == ""
    # The request carried every candidate, each with its transient patch.
    req = ranker.requests[0]
    patch_by_number = {c.number: c.patch for c in req.candidates}
    assert patch_by_number == {10: "diff for 10", 11: "diff for 11"}


def test_ranker_unknown_keys_are_dropped(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({
        ("key4hep/k4geo", 10): Ranking(50.0, "real"),
        ("key4hep/ghost", 999): Ranking(99.0, "hallucinated"),  # not in the input
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    numbers = {c.number for c in blame.entries[0].candidates}
    assert numbers == {10, 11}  # the ghost PR never materializes
    assert {c.repo for c in blame.entries[0].candidates} == {"key4hep/k4geo"}


def test_ranker_exception_degrades_to_unranked_without_aborting(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker(exc=RuntimeError("model exploded"))
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    # The report is intact — the regression, its diff and its candidates survive.
    assert len(blame.entries) == 1
    assert blame.entries[0].repos[0].package == "k4geo"
    assert all(c.score == 0.0 for c in blame.entries[0].candidates)  # just unranked


def test_ranker_called_once_per_run_group_and_window(monkeypatch):
    # Two confirmed metrics that stepped across the same release boundary share
    # one diff and one candidate set → a single inference, applied to both.
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    report = _report([_verdict(metric="wall_time_s"), _verdict(metric="peak_rss_mb")])
    blame = build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    assert len(ranker.requests) == 1  # one call for the shared window
    assert len(blame.entries) == 2
    for entry in blame.entries:
        assert next(c for c in entry.candidates if c.number == 10).score == 60.0


def test_rank_request_carries_every_metric_sharing_the_window(monkeypatch):
    # The model's judgement must be informed by every metric that stepped, not
    # just whichever verdict happened to reach the ranker first.
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    report = _report([_verdict(metric="wall_time_s"), _verdict(metric="peak_rss_mb")])
    build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    assert [m.metric for m in ranker.requests[0].metrics] == ["wall_time_s", "peak_rss_mb"]


def test_rank_request_counts_moved_packages_that_have_no_pull_request(monkeypatch):
    # k4reco advanced by commits pushed without a pull request, podio left the stack.
    reco = "https://github.com/key4hep/k4Reco"
    _stub_resolve(monkeypatch, lambda _client, slug, *_a: RepoResolution(candidates=[
        CandidatePR(repo=slug, number=10, title="t", author="a", url="u")
    ] if slug == "key4hep/k4geo" else []))
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    build_blame_report(
        _report([_verdict()]),
        packages_for_release=_provenance({
            (_PLAT, "2026-07-03"): {
                "k4geo": _pkgs("a" * 40), "k4reco": _pkgs("a" * 40, reco),
                "podio": _pkgs("a" * 40, "https://github.com/AIDASoft/podio"),
            },
            (_PLAT, "2026-07-04"): {
                "k4geo": _pkgs("b" * 40), "k4reco": _pkgs("b" * 40, reco),
            },
        }),
        github=GitHubClient(), ranker=ranker,
    )
    request = ranker.requests[0]
    assert request.n_moved == 3
    assert sorted(request.moved_without_pr) == ["k4reco", "podio"]


def test_rank_request_samples_the_runs_own_compact_directory_first(monkeypatch):
    # Alphabetically, CMakeLists and the other ALLEGRO variants spend the
    # generic sample before the directory this run loads is reached at all.
    own = "FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/"
    hunks = (
        FilePatch("CMakeLists.txt", "%" * 4000),
        FilePatch("FCCee/ALLEGRO/compact/ALLEGRO_o1_v01/DectDimensions.xml", "!" * 4000),
        FilePatch("FCCee/ALLEGRO/compact/ALLEGRO_o1_v02/DectDimensions.xml", "!" * 4000),
        FilePatch("FCCee/CLD/compact/CLD_o2_v07/x.xml", "@" * 4000),
        FilePatch(own + "DectDimensions.xml", "+ SiWr_nLayers 1"),
    )

    def fake_resolve(client, slug, base, head):
        return RepoResolution(
            candidates=[
                CandidatePR(repo=slug, number=10, title="t10", author="a", url="u10",
                            files=tuple(h.path for h in hunks)),
                CandidatePR(repo=slug, number=11, title="t11", author="a", url="u11"),
            ],
            patches={10: diff_sample(hunks), 11: "diff for 11"},
            files={10: hunks},
        )
    _stub_resolve(monkeypatch, fake_resolve)
    report = _report([_verdict()])
    report.groups[0].geometry_path = own + "ALLEGRO_o1_v03.xml"
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    subject, other = ranker.requests[0].candidates
    assert "SiWr_nLayers" not in diff_sample(hunks)
    headers = [line for line in subject.patch.splitlines() if line.startswith("--- ")]
    assert headers == [
        f"--- {own}DectDimensions.xml ---",
        "--- FCCee/ALLEGRO/compact/ALLEGRO_o1_v01/DectDimensions.xml ---",
        "--- FCCee/ALLEGRO/compact/ALLEGRO_o1_v02/DectDimensions.xml ---",
        "--- CMakeLists.txt ---",
    ]
    # Without per-file hunks the generic sample stands.
    assert other.patch == "diff for 11"


def test_a_run_without_a_geometry_path_keeps_the_generic_sample(monkeypatch):
    hunks = (FilePatch("b.cpp", "+b"), FilePatch("a.cpp", "+a"))
    _stub_resolve(monkeypatch, lambda client, slug, base, head: RepoResolution(
        candidates=[CandidatePR(repo=slug, number=10, title="t", author="a", url="u")],
        patches={10: diff_sample(hunks)}, files={10: hunks},
    ))
    ranker = _FakeRanker({})
    build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED, github=GitHubClient(),
        ranker=ranker,
    )
    assert ranker.requests[0].candidates[0].patch == diff_sample(hunks)


def test_different_detectors_sharing_a_release_boundary_are_not_batched(monkeypatch):
    # Two different detectors can confirm a regression against the exact same
    # platform and release dates (one upstream library regressing several
    # detectors in the same release) — they must never be merged into one
    # ranking prompt labelled with only one of the two detectors.
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    report = _report_groups(
        ("IDEA_o1_v03", "single_mu-", [_verdict(detector="IDEA_o1_v03", sample="single_mu-")]),
        ("CLD_o2_v07", "ttbar", [_verdict(detector="CLD_o2_v07", sample="ttbar",
                                           metric="peak_rss_mb")]),
    )
    blame = build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    assert len(ranker.requests) == 2  # one call per detector, not one shared call
    detectors = {req.detector for req in ranker.requests}
    assert detectors == {"IDEA_o1_v03", "CLD_o2_v07"}
    for req in ranker.requests:
        assert len(req.metrics) == 1  # each detector's own metric only
    by_detector = {e.detector: e for e in blame.entries}
    assert by_detector["IDEA_o1_v03"].metric == "wall_time_s"
    assert by_detector["CLD_o2_v07"].metric == "peak_rss_mb"


def test_different_labels_sharing_a_run_group_and_window_still_collapse(monkeypatch):
    # A detector-removal sweep's "baseline" and "no_HCAL_Barrel" runs are
    # different benchmark configs, but the *same* (detector, platform, sample)
    # run group and the *same* release window — unlike different detectors,
    # these must collapse into one shared ranking, not split. Every metric
    # (from every label) still needs to reach the one prompt.
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    report = _report([
        _verdict(label="baseline", metric="wall_time_s"),
        _verdict(label="no_HCAL_Barrel", metric="wall_time_s"),
    ])
    blame = build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    assert len(ranker.requests) == 1  # one shared call, not one per label
    labels = {m.label for m in ranker.requests[0].metrics}
    assert labels == {"baseline", "no_HCAL_Barrel"}
    assert len(blame.entries) == 2
    for entry in blame.entries:
        assert next(c for c in entry.candidates if c.number == 10).score == 60.0


# ── Evidence handed to the ranker ─────────────────────────────────────────────

def _with_history(verdict: MetricVerdict, points) -> MetricVerdict:
    return dataclasses.replace(verdict, history=tuple(points))


def _release(date, value, severity=Severity.OK, direction=Direction.NONE):
    return ReleasePoint(run_date=date, value=value, n_runs=1, n_judged=1,
                        severity=severity, direction=direction)


def test_the_ranker_is_shown_the_metrics_measurement_and_history(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    verdict = _with_history(_verdict(), [
        _release("2026-07-02", 100.0),
        _release("2026-07-03", 100.0),
        _release("2026-07-04", 120.0, Severity.CONFIRMED, Direction.UP),
    ])
    build_blame_report(
        _report([verdict]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    step = ranker.requests[0].metrics[0]
    assert (step.value, step.baseline_median, step.z_score) == (120.0, 100.0, 6.0)
    assert step.history is not None
    assert [p.release for p in step.history.points] == [
        "2026-07-02", "2026-07-03", "2026-07-04",
    ]


def test_each_history_boundary_is_annotated_with_what_moved_in_the_stack(monkeypatch):
    # The calibration that lets a model say "this series moves this much on its
    # own": between 07-02 and 07-03 nothing in the stack changed at all.
    _two_candidates(monkeypatch)
    provenance = _provenance({
        (_PLAT, "2026-07-02"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    verdict = _with_history(_verdict(), [
        _release("2026-07-02", 100.0),
        _release("2026-07-03", 100.0),
        _release("2026-07-04", 120.0, Severity.CONFIRMED, Direction.UP),
    ])
    build_blame_report(
        _report([verdict]), packages_for_release=provenance,
        github=GitHubClient(), ranker=ranker,
    )
    points = ranker.requests[0].metrics[0].history.points
    # The oldest point has no predecessor in the tail, so its boundary is unread
    # rather than quiet — "nobody looked" and "nothing changed" stay apart.
    assert points[0].packages_changed is None
    assert points[1].packages_changed == 0
    assert points[2].packages_changed == 1


def test_a_boundary_with_no_provenance_stays_unread(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    verdict = _with_history(_verdict(), [
        _release("2026-05-01", 100.0),   # no provenance recorded this far back
        _release("2026-07-03", 100.0),
        _release("2026-07-04", 120.0, Severity.CONFIRMED, Direction.UP),
    ])
    build_blame_report(
        _report([verdict]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    points = ranker.requests[0].metrics[0].history.points
    assert points[1].packages_changed is None


def test_provenance_is_asked_once_per_release_however_many_metrics_ask(monkeypatch):
    # A twelve-release tail per metric per detector would otherwise re-glob the
    # run cache — or refetch over the network — for releases already answered.
    _two_candidates(monkeypatch)
    asked = []

    def counting(platform, release):
        asked.append((platform, release))
        return _MOVED(platform, release)

    tail = [
        _release("2026-07-02", 100.0),
        _release("2026-07-03", 100.0),
        _release("2026-07-04", 120.0, Severity.CONFIRMED, Direction.UP),
    ]
    report = _report([
        _with_history(_verdict(metric="wall_time_s"), tail),
        _with_history(_verdict(metric="peak_rss_mb"), tail),
    ])
    build_blame_report(
        report, packages_for_release=counting, github=GitHubClient(),
        ranker=_FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")}),
    )
    assert len(asked) == len(set(asked))


def test_the_ranker_is_shown_the_configurations_that_stayed_flat(monkeypatch):
    # The cross-configuration evidence the first pass previously had none of.
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    flat = dataclasses.replace(
        _verdict(detector="IDEA_o1_v03", sample="single_e"),
        severity=Severity.OK, direction=Direction.NONE,
        onset_run_id=None, onset_run_date=None,
        last_accepted_run_id=None, last_accepted_run_date=None,
    )
    report = _report_groups(
        ("ALLEGRO_o1_v03", "single_e", [_verdict()]),
        ("IDEA_o1_v03", "single_e", [flat]),
    )
    for group in report.groups:
        group.reliable = True
    build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    assert [o.detector for o in ranker.requests[0].outcomes] == ["IDEA_o1_v03"]


# ── The step assessment on the entry ──────────────────────────────────────────

def test_the_rankers_read_of_the_step_is_stored_on_every_entry(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker(
        {("key4hep/k4geo", 10): Ranking(60.0, "x")},
        assessment=RankStepAssessment("likely_noise", "the series wobbles"),
    )
    report = _report([_verdict(metric="wall_time_s"), _verdict(metric="peak_rss_mb")])
    blame = build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    assert len(blame.entries) == 2
    for entry in blame.entries:
        assert entry.assessment == StepAssessment("likely_noise", "the series wobbles")
        assert entry.assessment.likely_noise is True


def test_no_assessment_leaves_the_entry_unassessed(monkeypatch):
    # Never "real_change": an absent judgement is not a positive one, and the
    # comment gate reads this field.
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    assert blame.entries[0].assessment is None


def test_counter_evidence_reaches_the_sidecar(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({
        ("key4hep/k4geo", 10): Ranking(60.0, "touches HCAL", "no_HCAL moved too"),
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    scored = next(c for c in blame.entries[0].candidates if c.number == 10)
    assert scored.against == "no_HCAL moved too"


def test_the_boundary_counts_are_persisted_for_the_second_pass(monkeypatch):
    # The cross-configuration pass runs from the report and this sidecar, with no
    # provenance access of its own. Without these counts it renders every
    # boundary as unread and loses the sharpest noise measurement there is.
    _two_candidates(monkeypatch)
    provenance = _provenance({
        (_PLAT, "2026-07-02"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    verdict = _with_history(_verdict(), [
        _release("2026-07-02", 100.0),
        _release("2026-07-03", 100.0),
        _release("2026-07-04", 120.0, Severity.CONFIRMED, Direction.UP),
    ])
    blame = build_blame_report(
        _report([verdict]), packages_for_release=provenance,
        github=GitHubClient(), ranker=_FakeRanker(
            {("key4hep/k4geo", 10): Ranking(60.0, "x")}
        ),
    )
    entry = blame.entries[0]
    assert entry.boundary_changes == {"2026-07-03": 0, "2026-07-04": 1}
    # The oldest release has no predecessor in the tail, so its boundary is
    # unread — absent from the map rather than recorded as zero.
    assert "2026-07-02" not in entry.boundary_changes


def test_the_ranker_is_told_how_much_of_the_stack_stood_still(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    # _MOVED moves k4geo only, and records no other package.
    assert ranker.requests[0].n_unchanged == 0


def test_the_ranker_is_told_which_geometry_the_run_loads(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    report = _report([_verdict()])
    report.groups[0].geometry_path = "FCCee/ALLEGRO/compact/x/x.xml"
    build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    assert ranker.requests[0].geometry_tree == "FCCee/ALLEGRO/compact/x/x.xml"


def test_a_high_score_on_a_documentation_only_change_is_flagged(monkeypatch, caplog):
    # A free read on whether the model is reading diffs or matching words: this
    # candidate cannot make a simulation slower whatever its title says.
    def docs_only(client, slug, base, head):
        return RepoResolution(candidates=[
            CandidatePR(repo=slug, number=10, title="Document the HCAL step limit",
                        author="a", url="u", files=("docs/hcal.md", "README.md")),
        ])
    _stub_resolve(monkeypatch, docs_only)
    build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED, github=GitHubClient(),
        ranker=_FakeRanker({("key4hep/k4geo", 10): Ranking(85.0, "sounds related")}),
    )
    assert "documentation/CI-only change(s)" in caplog.text
    assert "key4hep/k4geo#10 (85)" in caplog.text


def test_an_ordinary_high_score_is_not_flagged(monkeypatch, caplog):
    _two_candidates(monkeypatch)
    build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED, github=GitHubClient(),
        ranker=_FakeRanker({("key4hep/k4geo", 10): Ranking(85.0, "raises step count")}),
    )
    assert "documentation/CI-only" not in caplog.text


def test_region_deltas_reach_the_ranker(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    verdict = dataclasses.replace(_verdict(), region_deltas=(
        RegionDelta("HCAL_barrel", 0.31, 4.52, 4.21),
    ))
    build_blame_report(
        _report([verdict]), packages_for_release=_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    assert ranker.requests[0].metrics[0].regions[0].region == "HCAL_barrel"


def test_the_ranker_is_handed_the_sweep_and_the_detectors_each_candidate_reaches(monkeypatch):
    own = "FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/"
    hunk = '@@ -1 +1 @@\n-  <constant name="nLayers" value="2"/>\n+  <constant name="nLayers" value="1"/>'

    def resolve(client, slug, base, head):
        return RepoResolution(
            candidates=[CandidatePR(repo=slug, number=10, title="t10", author="a",
                                    url="u10", files=(own + "Dimensions.xml",))],
            patches={10: hunk},
            files={10: (FilePatch(own + "Dimensions.xml", hunk),)},
        )

    _stub_resolve(monkeypatch, resolve)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    report = _report_groups(
        ("ALLEGRO_o1_v03", "single_e", [_verdict()]),
        ("IDEA_o1_v03", "single_e", [_verdict(detector="IDEA_o1_v03",
                                              severity=Severity.OK)]),
    )
    report.groups[0].geometry_path = own + "ALLEGRO_o1_v03.xml"
    for group in report.groups:
        group.reliable = True
    build_blame_report(
        report, packages_for_release=_MOVED, github=GitHubClient(), ranker=ranker,
    )
    (request,) = ranker.requests
    assert request.sweep.detector == "ALLEGRO_o1_v03"
    assert [s.detector for s in request.window_sweeps] == ["ALLEGRO_o1_v03", "IDEA_o1_v03"]
    (touch,) = request.candidates[0].touches
    assert touch.detector == "ALLEGRO_o1_v03"
    assert touch.changes[0].constants_changed == (("nLayers", "2", "1"),)


# ── On-demand historical evidence ─────────────────────────────────────────────

_HISTORY_PROVENANCE = _provenance({
    (_PLAT, "2026-07-01"): {"k4geo": _pkgs("1" * 40)},
    (_PLAT, "2026-07-02"): {"k4geo": _pkgs("2" * 40)},
    (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
    (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
})


def _tailed(verdict: MetricVerdict = None) -> MetricVerdict:
    """A verdict carrying the release tail the index is built from."""
    return _with_history(verdict or _verdict(), [
        _release("2026-07-01", 100.0),
        _release("2026-07-02", 100.0),
        _release("2026-07-03", 100.0),
        _release("2026-07-04", 120.0, Severity.CONFIRMED, Direction.UP),
    ])


def _ask(index, boundary_id="h1", package="k4geo"):
    """The validated request a model would produce for *index*."""
    from k4bench.blame.history import parse_request
    return parse_request(
        {"historical_evidence_request": {
            "boundary_ids": [boundary_id], "packages": [package],
            "reason": "an earlier step of the same shape",
        }},
        index.boundaries,
    )


def test_the_index_offers_older_boundaries_and_never_the_current_window(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    build_blame_report(
        _report([_tailed()]), packages_for_release=_HISTORY_PROVENANCE,
        github=GitHubClient(), ranker=ranker,
    )
    index = ranker.requests[0].history
    assert index is not None
    windows = [(b.base_release, b.onset_release) for b in index.boundaries]
    # The tail's older boundaries, and not the window being attributed.
    assert windows == [("2026-07-01", "2026-07-02"), ("2026-07-02", "2026-07-03")]
    assert all(b.requestable for b in index.boundaries)


def test_historical_diffs_off_offers_nothing(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    build_blame_report(
        _report([_tailed()]), packages_for_release=_HISTORY_PROVENANCE,
        github=GitHubClient(), ranker=ranker, historical_diffs=False,
    )
    assert ranker.requests[0].history is None


def test_no_github_client_offers_nothing():
    # An index nothing can redeem is an offer the application cannot keep. With
    # no client there are no candidates either, so the ranker is never reached
    # at all — and nothing historical is recorded.
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    blame = build_blame_report(
        _report([_tailed()]), packages_for_release=_HISTORY_PROVENANCE,
        github=None, ranker=ranker,
    )
    assert ranker.requests == []
    assert all(e.historical_evidence == () for e in blame.entries)


def test_a_boundary_whose_provenance_is_missing_is_offered_as_unreadable(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    partial = _provenance({
        (_PLAT, "2026-07-02"): {"k4geo": _pkgs("2" * 40)},
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)},
    })
    build_blame_report(
        _report([_tailed()]), packages_for_release=partial,
        github=GitHubClient(), ranker=ranker,
    )
    by_window = {
        (b.base_release, b.onset_release): b
        for b in ranker.requests[0].history.boundaries
    }
    unread = by_window[("2026-07-01", "2026-07-02")]
    assert unread.provenance_read is False and unread.requestable is False
    assert by_window[("2026-07-02", "2026-07-03")].requestable is True


def test_the_provider_retrieves_bounded_evidence_and_reuses_the_cache(monkeypatch):
    resolved = []

    def fake_resolve(client, slug, base, head):
        resolved.append((slug, base, head))
        return RepoResolution(
            candidates=[CandidatePR(repo=slug, number=99, title="Adjust HCAL",
                                    author="a", url="u", files=("hcal.xml",),
                                    additions=12, deletions=4)],
            patches={99: "@@ -1 +1 @@"},
            bodies={99: "expect ~15% slower"},
        )
    _stub_resolve(monkeypatch, fake_resolve)

    ranker = _FakeRanker({("key4hep/k4geo", 99): Ranking(60.0, "x")})
    build_blame_report(
        _report([_tailed()]), packages_for_release=_HISTORY_PROVENANCE,
        github=GitHubClient(), ranker=ranker,
    )
    index = ranker.requests[0].history
    evidence = index.provider.fetch(_ask(index))
    assert evidence.complete
    pr = evidence.prs[0]
    assert (pr.repo, pr.number, pr.package) == ("key4hep/k4geo", 99, "k4geo")
    assert pr.patch == "@@ -1 +1 @@" and pr.body == "expect ~15% slower"
    assert (pr.base_release, pr.onset_release) == ("2026-07-01", "2026-07-02")

    # A second request for the same range is served from the night's own
    # resolution cache — the same one the current window's candidates used.
    before = len(resolved)
    assert index.provider.fetch(_ask(index)).complete
    assert len(resolved) == before


#: The current window's commit range. Only the *historical* boundary's range is
#: made to misbehave below, so the current window still ranks and the request
#: (with its index) still reaches the fake ranker — which is exactly the state a
#: real refusal happens in.
_CURRENT_RANGE = ("a" * 40, "c" * 40)


def _resolve_history_as(monkeypatch, historical):
    """Resolve the current window cleanly and the older boundary via
    *historical* — a callable or an exception to raise."""
    def resolve(client, slug, base, head):
        if (base, head) == _CURRENT_RANGE:
            return RepoResolution(
                candidates=[CandidatePR(repo=slug, number=10, title="t",
                                        author="a", url="u")],
            )
        if isinstance(historical, Exception):
            raise historical
        return historical(slug)
    _stub_resolve(monkeypatch, resolve)


def _historical_evidence(ranker, monkeypatch, historical):
    """Run one build and redeem the index it offered."""
    _resolve_history_as(monkeypatch, historical)
    build_blame_report(
        _report([_tailed()]), packages_for_release=_HISTORY_PROVENANCE,
        github=GitHubClient(), ranker=ranker,
    )
    index = ranker.requests[0].history
    return index.provider.fetch(_ask(index))


def test_an_incomplete_range_refuses_rather_than_sampling(monkeypatch):
    def truncated(slug):
        resolution = RepoResolution(
            candidates=[CandidatePR(repo=slug, number=99, title="t", author="a",
                                    url="u")],
        )
        resolution.mark_truncated("pull_request_cap")
        return resolution

    evidence = _historical_evidence(
        _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")}),
        monkeypatch, truncated,
    )
    assert evidence.complete is False and evidence.prs == ()
    assert "pull_request_cap" in evidence.reason


def test_an_unreadable_range_refuses(monkeypatch):
    evidence = _historical_evidence(
        _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")}),
        monkeypatch, lambda slug: RepoResolution(commits_unavailable=True),
    )
    assert evidence.complete is False
    assert "commits unavailable" in evidence.reason


def test_a_rate_limited_retrieval_refuses(monkeypatch):
    evidence = _historical_evidence(
        _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")}),
        monkeypatch, RateLimitError("throttled"),
    )
    assert evidence.complete is False and "rate limit" in evidence.reason


def test_the_pr_cap_makes_a_wide_selection_incomplete(monkeypatch):
    from k4bench.blame.history import MAX_PRS

    evidence = _historical_evidence(
        _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")}),
        monkeypatch,
        lambda slug: RepoResolution(candidates=[
            CandidatePR(repo=slug, number=n, title="t", author="a", url="u")
            for n in range(MAX_PRS + 1)
        ]),
    )
    assert evidence.complete is False


def test_used_analogues_are_persisted_as_references_on_every_entry(monkeypatch):
    import json

    from k4bench.blame.history import HistoricalPR

    _two_candidates(monkeypatch)
    analogue = HistoricalPR(
        boundary_id="h1", base_release="2026-07-01", onset_release="2026-07-02",
        package="k4geo", repo="key4hep/k4geo", number=99, title="Adjust HCAL",
        files=("hcal.xml",), additions=12, deletions=4,
        body="secret prose", patch="@@ secret diff",
    )

    class _HistoricalRanker(_FakeRanker):
        def rank(self, request):
            self.requests.append(request)
            return RankResult(rankings=self.mapping, historical=(analogue,))

    ranker = _HistoricalRanker({("key4hep/k4geo", 10): Ranking(60.0, "x"),
                                ("key4hep/k4geo", 11): Ranking(10.0, "y")})
    # Two metrics of one rank group: one call, one selection, and the same
    # references recorded on both entries.
    blame = build_blame_report(
        _report([_tailed(), _tailed(_verdict(metric="user_cpu_s"))]),
        packages_for_release=_HISTORY_PROVENANCE,
        github=GitHubClient(), ranker=ranker,
    )
    assert len(ranker.requests) == 1
    assert len(blame.entries) == 2
    for entry in blame.entries:
        assert len(entry.historical_evidence) == 1
        ref = entry.historical_evidence[0]
        assert (ref.repo, ref.pr, ref.package) == ("key4hep/k4geo", 99, "k4geo")
        assert (ref.boundary_id, ref.base_release) == ("h1", "2026-07-01")
        assert ref.files == ("hcal.xml",)

    # Neither the patch nor the description reaches the artifact, and both
    # survive a round trip out of it.
    serialized = json.dumps(blame.to_json())
    assert "secret diff" not in serialized and "secret prose" not in serialized
    restored = type(blame).from_json(json.loads(serialized))
    assert restored.entries[0].historical_evidence == blame.entries[0].historical_evidence


def test_a_ranking_without_analogues_records_none(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    blame = build_blame_report(
        _report([_tailed()]), packages_for_release=_HISTORY_PROVENANCE,
        github=GitHubClient(), ranker=ranker,
    )
    assert blame.entries[0].historical_evidence == ()
    assert "historical_evidence" in blame.to_json()["entries"][0]


# ── The harness's own movement across the window ─────────────────────────────

_RUN_URL = "https://github.com/key4hep/k4Bench/actions/runs/30603409866"


def _commits(mapping):
    """A harness lookup from a dict keyed exactly like the lookup itself:
    ``(detector, platform, release, sample, run_id)`` — the run-keyed sibling
    of :func:`_provenance`."""
    return lambda *key: mapping.get(key)


def _hkey(release, run_id, detector="ALLEGRO_o1_v03", sample="single_e"):
    """One harness-lookup key, defaulting to :func:`_verdict`'s identity."""
    return (detector, _PLAT, release, sample, run_id)


_HARNESS_MOVED = _commits({
    _hkey("2026-07-03", "2026-07-03"): ("1" * 40, _RUN_URL),
    _hkey("2026-07-04", "2026-07-04"): ("2" * 40, _RUN_URL),
})


def test_the_endpoint_is_the_verdicts_run_not_the_first_run_of_the_release(monkeypatch):
    # The design-pinning case: one release measured by two runs at two
    # different harness commits. The window's base end is the run the verdict
    # names — ``last_accepted_run_id`` — never "the first readable run under
    # the release", which is the assumption the release-keyed package lookup is
    # entitled to and this lookup is not. The mapping deliberately holds no
    # entry whose run id is a bare release date: a lookup asking by release
    # would find nothing and the assertions below would fail.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    v = dataclasses.replace(
        _verdict(),
        last_accepted_run_id="2026-07-03-r2", onset_run_id="2026-07-04-r1",
    )
    lookup = _commits({
        # the release's first run
        _hkey("2026-07-03", "2026-07-03-r1"): ("a" * 40, _RUN_URL),
        # the run the verdict names
        _hkey("2026-07-03", "2026-07-03-r2"): ("b" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-04-r1"): ("c" * 40, _RUN_URL),
    })
    blame = build_blame_report(
        _report([v]), packages_for_release=_MOVED,
        k4bench_commit_for_run=lookup, github=GitHubClient(),
    )
    harness = next(r for r in blame.entries[0].repos if r.package == "k4bench")
    assert harness.base_commit == "b" * 40
    assert harness.head_commit == "c" * 40


def test_a_harness_move_lands_as_a_repo_in_the_entry(monkeypatch):
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        k4bench_commit_for_run=_HARNESS_MOVED, github=GitHubClient(),
    )
    repos = {r.package: r for r in blame.entries[0].repos}
    assert set(repos) == {"k4geo", "k4bench"}
    harness = repos["k4bench"]
    assert harness.repo == "key4hep/k4Bench"  # parsed from the run URL
    assert harness.status == "changed"
    assert harness.compare_url == (
        "https://github.com/key4hep/k4Bench/compare/" + "1" * 40 + "..." + "2" * 40
    )


def test_the_harness_repo_comes_from_the_run_url_with_a_fallback(monkeypatch):
    # A fork running its own benchmarks blames its own pull requests; a run
    # written before ``github_run_url`` existed still lands in the default
    # repository rather than nowhere.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    fork_url = "https://github.com/myfork/bench-fork/actions/runs/1"
    for run_url, slug in ((fork_url, "myfork/bench-fork"), (None, "key4hep/k4Bench")):
        lookup = _commits({
            _hkey("2026-07-03", "2026-07-03"): ("1" * 40, run_url),
            _hkey("2026-07-04", "2026-07-04"): ("2" * 40, run_url),
        })
        blame = build_blame_report(
            _report([_verdict()]), packages_for_release=_MOVED,
            k4bench_commit_for_run=lookup, github=GitHubClient(),
        )
        harness = next(r for r in blame.entries[0].repos if r.package == "k4bench")
        assert harness.repo == slug


def test_an_unmoved_harness_adds_no_repo(monkeypatch):
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    parked = _commits({
        _hkey("2026-07-03", "2026-07-03"): ("1" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-04"): ("1" * 40, _RUN_URL),
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        k4bench_commit_for_run=parked, github=GitHubClient(),
    )
    assert [r.package for r in blame.entries[0].repos] == ["k4geo"]


def test_an_unanswerable_lookup_changes_nothing(monkeypatch):
    # ``None`` — a run that cannot be read — must behave exactly like missing
    # provenance: byte-identical output to a build with no lookup injected.
    _two_candidates(monkeypatch)
    kwargs = dict(
        packages_for_release=_MOVED, github=GitHubClient(),
        generated_at="2026-07-05T00:00:00",
    )
    without = build_blame_report(_report([_verdict()]), **kwargs)
    with_none = build_blame_report(
        _report([_verdict()]), k4bench_commit_for_run=lambda *k: None, **kwargs
    )
    assert with_none.to_json() == without.to_json()


def test_a_quiet_stack_with_a_moved_harness_still_gets_an_entry(monkeypatch):
    # Releases differ but every tracked package is identical — previously an
    # unconditional skip. When the harness moved, that is the high-signal case:
    # its commits are the only thing that can have caused the step.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    quiet = _provenance({
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40)},
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("a" * 40)},
    })
    unattributed = build_blame_report(
        _report([_verdict()]), packages_for_release=quiet, github=GitHubClient(),
    )
    assert unattributed.entries == ()  # without the lookup, still nothing
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=quiet,
        k4bench_commit_for_run=_HARNESS_MOVED, github=GitHubClient(),
    )
    assert [r.package for r in blame.entries[0].repos] == ["k4bench"]
    assert blame.entries[0].n_unchanged == 1  # k4geo stood still


def test_missing_upstream_provenance_skips_even_when_the_harness_moved(monkeypatch):
    # An entry naming only the harness while the stack is unknown would read as
    # "the stack was checked and it was clean" — a lie.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    provenance = _provenance({(_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 40)}})
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=provenance,
        k4bench_commit_for_run=_HARNESS_MOVED, github=GitHubClient(),
    )
    assert blame.entries == ()


def test_the_harness_never_counts_toward_the_stack_denominator(monkeypatch):
    _two_candidates(monkeypatch)
    ranker = _FakeRanker({("key4hep/k4geo", 10): Ranking(60.0, "x")})
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        k4bench_commit_for_run=_HARNESS_MOVED,
        github=GitHubClient(), ranker=ranker,
    )
    # _MOVED moves k4geo only and records no other package: the harness's own
    # movement must not inflate either side of the stack's moved/still split.
    assert ranker.requests[0].n_unchanged == 0
    assert blame.entries[0].n_unchanged == 0
    # The ranker is told which repo is the harness, so the prompt can say so.
    assert ranker.requests[0].harness_repo == "key4hep/k4Bench"


def test_a_rank_group_with_disagreeing_run_ids_takes_the_narrowest_range(
    monkeypatch, caplog
):
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    v1 = dataclasses.replace(
        _verdict(metric="wall_time_s"),
        last_accepted_run_id="2026-07-03-r1", onset_run_id="2026-07-04-r2",
    )
    v2 = dataclasses.replace(
        _verdict(metric="peak_rss_mb"),
        last_accepted_run_id="2026-07-03-r2", onset_run_id="2026-07-04-r1",
    )
    # Only the narrowest endpoints — newest base run, oldest onset run — are
    # mapped: resolving any other pair would yield no harness repo at all and
    # fail the assertions below.
    lookup = _commits({
        _hkey("2026-07-03", "2026-07-03-r2"): ("b" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-04-r1"): ("c" * 40, _RUN_URL),
    })
    blame = build_blame_report(
        _report([v1, v2]), packages_for_release=_MOVED,
        k4bench_commit_for_run=lookup, github=GitHubClient(),
    )
    assert "disagreeing run ids" in caplog.text
    assert len(blame.entries) == 2
    for entry in blame.entries:
        harness = next(r for r in entry.repos if r.package == "k4bench")
        assert (harness.base_commit, harness.head_commit) == ("b" * 40, "c" * 40)


def test_harmless_harness_candidates_are_dropped_but_the_move_is_kept(monkeypatch):
    def resolve(client, slug, base, head):
        if slug == "key4hep/k4Bench":
            return RepoResolution(candidates=[
                CandidatePR(repo=slug, number=134, title="fix the patcher",
                            author="a", url="u",
                            files=("docs/geometry.md",
                                   "k4bench/geometry/patcher.py")),
                CandidatePR(repo=slug, number=138, title="rework the plugin",
                            author="a", url="u",
                            files=("plugin/k4BenchTimingAction.cpp",)),
                CandidatePR(repo=slug, number=140, title="rework the dashboard",
                            author="a", url="u",
                            files=("dashboard/app.py", "dashboard/tabs/trends.py")),
                CandidatePR(repo=slug, number=141, title="no file list",
                            author="a", url="u"),
                CandidatePR(repo=slug, number=142, title="tune the blame retries",
                            author="a", url="u",
                            files=("k4bench/blame/rank.py",
                                   "tests/unit/test_blame_rank.py")),
            ])
        return RepoResolution(candidates=[
            CandidatePR(repo=slug, number=10, title="docs", author="a", url="u",
                        files=("docs/x.md",)),
        ])
    _stub_resolve(monkeypatch, resolve)
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        k4bench_commit_for_run=_HARNESS_MOVED, github=GitHubClient(),
    )
    repos = {r.package: r for r in blame.entries[0].repos}
    # The patcher and plugin changes survive; the dashboard-only and
    # blame/tests-only changes provably cannot move a measurement; a candidate
    # with no file list cannot be proven harmless.
    assert [c.number for c in repos["k4bench"].candidates] == [134, 138, 141]
    # The judgement is the harness's own: an upstream docs-only candidate rides
    # through exactly as it always has.
    assert [c.number for c in repos["k4geo"].candidates] == [10]


def test_the_harness_filter_keeps_everything_that_can_touch_a_measurement():
    # Judged by exclusion, not by an allowlist of "measurement paths": the
    # nightly execution surface — the invocation script, the reusable
    # workflow, the timing plugin, packaging — is exactly what an allowlist
    # forgets first, and a filter that hides the true culprit fails in the
    # direction this feature exists to fix.
    from k4bench.blame.builder.runs import _harness_candidate_signal

    kept = [
        ("k4bench/geometry/patcher.py",),
        ("k4bench/runner/executor.py",),
        ("plugin/k4BenchRegionTimingAction.cpp",),
        (".github/scripts/nightly_benchmark.sh",),
        (".github/workflows/benchmark-detector.yml",),
        (".github/workflows/nightly.yml",),
        (".github/benchmarks/sim/SiD/SiD.yml",),
        ("pyproject.toml",),
        ("docs/x.md", "k4bench/benchmark/metrics.py"),  # one real file keeps it
        (),  # no file list: cannot be proven harmless
    ]
    dropped = [
        ("docs/user-guide/x.md",),
        ("dashboard/app.py", "dashboard/tabs/regressions.py"),
        ("tests/integration/test_geometry_patching.py",),
        ("k4bench/blame/rank.py", "tests/unit/test_blame_rank.py"),
        ("README.md", "assets/logo.svg"),
        ("openshift/deployment.yaml", "mkdocs.yml"),
    ]
    for files in kept:
        assert _harness_candidate_signal(files), files
    for files in dropped:
        assert not _harness_candidate_signal(files), files


def test_each_group_reads_its_own_runs_provenance(monkeypatch):
    # A manual dispatch or a partially failed re-run can leave one night's
    # date directory carrying different harness commits under different
    # benchmark groups. The lookup is keyed down to detector and sample, so
    # each group's window is resolved from its own ``run_info.json`` — never
    # from whichever sibling a glob happened to read first.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    lookup = _commits({
        _hkey("2026-07-03", "2026-07-03", "IDEA_o1_v03", "single_mu-"): ("1" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-04", "IDEA_o1_v03", "single_mu-"): ("2" * 40, _RUN_URL),
        _hkey("2026-07-03", "2026-07-03", "CLD_o2_v07", "ttbar"): ("3" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-04", "CLD_o2_v07", "ttbar"): ("4" * 40, _RUN_URL),
    })
    report = _report_groups(
        ("IDEA_o1_v03", "single_mu-",
         [_verdict(detector="IDEA_o1_v03", sample="single_mu-")]),
        ("CLD_o2_v07", "ttbar",
         [_verdict(detector="CLD_o2_v07", sample="ttbar")]),
    )
    blame = build_blame_report(
        report, packages_for_release=_MOVED,
        k4bench_commit_for_run=lookup, github=GitHubClient(),
    )
    ranges = {
        e.detector: next(r for r in e.repos if r.package == "k4bench")
        for e in blame.entries
    }
    assert ranges["IDEA_o1_v03"].base_commit == "1" * 40
    assert ranges["IDEA_o1_v03"].head_commit == "2" * 40
    assert ranges["CLD_o2_v07"].base_commit == "3" * 40
    assert ranges["CLD_o2_v07"].head_commit == "4" * 40


_UPSTREAM_RUN = "https://github.com/key4hep/k4Bench/actions/runs/1"
_FORK_RUN = "https://github.com/myfork/k4Bench/actions/runs/2"


def test_a_window_spanning_two_repositories_is_not_attributed(monkeypatch, caplog):
    # A base run produced by one fork and an onset run by another have no
    # meaningful compare range between their commits — no entry, never a
    # wrong one. A *missing* workflow URL means the default repository (that is
    # the documented fallback), so it must be resolved before the comparison
    # rather than treated as a wildcard matching whatever the other end says:
    # otherwise an upstream base paired with a fork onset silently becomes a
    # fork-only range and both commits are looked for in the wrong repository.
    for base_url, onset_url in (
        (_UPSTREAM_RUN, _FORK_RUN),   # both recorded, and they disagree
        (None, _FORK_RUN),            # base defaults to upstream, onset a fork
        (_FORK_RUN, None),            # fork base, onset defaults to upstream
    ):
        caplog.clear()
        _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
        lookup = _commits({
            _hkey("2026-07-03", "2026-07-03"): ("1" * 40, base_url),
            _hkey("2026-07-04", "2026-07-04"): ("2" * 40, onset_url),
        })
        blame = build_blame_report(
            _report([_verdict()]), packages_for_release=_MOVED,
            k4bench_commit_for_run=lookup, github=GitHubClient(),
        )
        assert [r.package for r in blame.entries[0].repos] == ["k4geo"]
        assert "different harness repositories" in caplog.text


def test_both_ends_missing_a_url_stay_on_the_default_repository(monkeypatch):
    # Two pre-``github_run_url`` runs agree: both are the default repository,
    # so the window is attributed rather than rejected as cross-repository.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    lookup = _commits({
        _hkey("2026-07-03", "2026-07-03"): ("1" * 40, None),
        _hkey("2026-07-04", "2026-07-04"): ("2" * 40, None),
    })
    blame = build_blame_report(
        _report([_verdict()]), packages_for_release=_MOVED,
        k4bench_commit_for_run=lookup, github=GitHubClient(),
    )
    harness = next(r for r in blame.entries[0].repos if r.package == "k4bench")
    assert harness.repo == "key4hep/k4Bench"


# ── Same-release windows ──────────────────────────────────────────────────────

def test_a_same_release_window_is_attributed_to_the_harness_alone(monkeypatch):
    # Two runs of one release: the upstream stack is identical by construction,
    # so the harness's own commits are the only thing a diff can name — the
    # reviewer's canonical case (PR #132's n_events bump: 719 flags, window
    # 2026-07-29 → 2026-07-29, previously discarded by the gate).
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    v = dataclasses.replace(
        _verdict(base="2026-07-04", onset="2026-07-04"),
        last_accepted_run_id="2026-07-04", onset_run_id="2026-07-05",
    )
    lookup = _commits({
        _hkey("2026-07-04", "2026-07-04"): ("1" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-05"): ("2" * 40, _RUN_URL),
    })
    provenance = _provenance({
        (_PLAT, "2026-07-04"): {"k4geo": _pkgs("a" * 40),
                                "dd4hep": _pkgs("d" * 40, _GH)},
    })
    blame = build_blame_report(
        _report([v]), packages_for_release=provenance,
        k4bench_commit_for_run=lookup, github=GitHubClient(),
    )
    entry = blame.entries[0]
    assert entry.base_release == entry.onset_release == "2026-07-04"
    assert [r.package for r in entry.repos] == ["k4bench"]
    harness = entry.repos[0]
    assert (harness.base_commit, harness.head_commit) == ("1" * 40, "2" * 40)
    # Every tracked package stood still — by construction, and counted.
    assert entry.n_unchanged == 2


def test_a_same_release_window_hands_the_ranker_its_step_as_stepped(monkeypatch):
    # The sweep reads the window by its runs: by releases alone ``(D, D]`` is
    # empty, and the step that formed the window would reach the ranker as one
    # that happened elsewhere.
    _stub_resolve(monkeypatch, lambda client, slug, base, head: RepoResolution(
        candidates=[CandidatePR(repo=slug, number=7, title="Raise n_events",
                                author="a", url="u", files=("k4bench/cli.py",))],
    ))
    v = dataclasses.replace(
        _verdict(base="2026-07-04", onset="2026-07-04"),
        last_accepted_run_id="2026-07-04", onset_run_id="2026-07-05",
    )
    lookup = _commits({
        _hkey("2026-07-04", "2026-07-04"): ("1" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-05"): ("2" * 40, _RUN_URL),
    })
    report = _report([v])
    report.groups[0].reliable = True
    ranker = _FakeRanker({("key4hep/k4Bench", 7): Ranking(60.0, "x")})
    build_blame_report(
        report, packages_for_release=_MOVED, k4bench_commit_for_run=lookup,
        github=GitHubClient(), ranker=ranker,
    )
    (request,) = ranker.requests
    assert request.sweep.row("baseline").stepped_in("wall_time_s")
    assert request.sweep.reading("time").stepped == ("baseline",)
    # Nor is the configuration that stepped offered as a clean control.
    assert request.outcomes == ()


def test_a_same_release_window_without_a_harness_move_stays_unattributed(monkeypatch):
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    v = dataclasses.replace(
        _verdict(base="2026-07-04", onset="2026-07-04"),
        last_accepted_run_id="2026-07-04", onset_run_id="2026-07-05",
    )
    parked = _commits({
        _hkey("2026-07-04", "2026-07-04"): ("1" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-05"): ("1" * 40, _RUN_URL),
    })
    blame = build_blame_report(
        _report([v]), packages_for_release=_MOVED,
        k4bench_commit_for_run=parked, github=GitHubClient(),
    )
    assert blame.entries == ()


def test_a_same_release_window_survives_unreadable_stack_provenance(monkeypatch):
    # Unlike a cross-release window, the stack's stillness is not a claim that
    # needs provenance to back it — the release is the same directory. An
    # unreadable package map costs only the unchanged count.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    v = dataclasses.replace(
        _verdict(base="2026-07-04", onset="2026-07-04"),
        last_accepted_run_id="2026-07-04", onset_run_id="2026-07-05",
    )
    lookup = _commits({
        _hkey("2026-07-04", "2026-07-04"): ("1" * 40, _RUN_URL),
        _hkey("2026-07-04", "2026-07-05"): ("2" * 40, _RUN_URL),
    })
    blame = build_blame_report(
        _report([v]), packages_for_release=_provenance({}),
        k4bench_commit_for_run=lookup, github=GitHubClient(),
    )
    assert [r.package for r in blame.entries[0].repos] == ["k4bench"]
    assert blame.entries[0].n_unchanged == 0


def test_two_run_windows_inside_one_release_get_their_own_harness_range(monkeypatch):
    # The grouping key's whole reason for existing. Metric A stepped between
    # run1 and run2; metric B between run2 and run3. Both windows sit inside
    # release R, so a key built from release dates alone puts them in one group
    # — and the shared range then narrows to max(base)=run2 meeting
    # min(onset)=run2, an empty interval that silently drops the attribution
    # from BOTH metrics. Non-overlapping windows are worse: the narrowing
    # inverts and yields a backwards compare URL.
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    R = "2026-07-04"
    a = dataclasses.replace(
        _verdict(base=R, onset=R, metric="wall_time_s"),
        last_accepted_run_id="2026-07-04", onset_run_id="2026-07-05",
    )
    b = dataclasses.replace(
        _verdict(base=R, onset=R, metric="peak_rss_mb"),
        last_accepted_run_id="2026-07-05", onset_run_id="2026-07-06",
    )
    lookup = _commits({
        _hkey(R, "2026-07-04"): ("1" * 40, _RUN_URL),
        _hkey(R, "2026-07-05"): ("2" * 40, _RUN_URL),
        _hkey(R, "2026-07-06"): ("3" * 40, _RUN_URL),
    })
    blame = build_blame_report(
        _report([a, b]), packages_for_release=_provenance({
            (_PLAT, R): {"k4geo": _pkgs("a" * 40)},
        }),
        k4bench_commit_for_run=lookup, github=GitHubClient(),
    )
    ranges = {
        e.metric: next(r for r in e.repos if r.package == "k4bench")
        for e in blame.entries
    }
    assert len(blame.entries) == 2
    assert (ranges["wall_time_s"].base_commit,
            ranges["wall_time_s"].head_commit) == ("1" * 40, "2" * 40)
    assert (ranges["peak_rss_mb"].base_commit,
            ranges["peak_rss_mb"].head_commit) == ("2" * 40, "3" * 40)


def test_two_run_windows_in_one_release_are_ranked_separately(monkeypatch):
    # Two windows means two candidate sets, so they must not share one
    # inference: a single prompt would describe one range while scoring the
    # other's pull requests.
    def resolve(client, slug, base, head):
        number = {"1" * 40: 10, "2" * 40: 20}.get(base, 99)
        return RepoResolution(candidates=[
            CandidatePR(repo=slug, number=number, title="t", author="a", url="u",
                        files=("k4bench/runner/executor.py",)),
        ])
    _stub_resolve(monkeypatch, resolve)
    R = "2026-07-04"
    a = dataclasses.replace(
        _verdict(base=R, onset=R, metric="wall_time_s"),
        last_accepted_run_id="2026-07-04", onset_run_id="2026-07-05",
    )
    b = dataclasses.replace(
        _verdict(base=R, onset=R, metric="peak_rss_mb"),
        last_accepted_run_id="2026-07-05", onset_run_id="2026-07-06",
    )
    lookup = _commits({
        _hkey(R, "2026-07-04"): ("1" * 40, _RUN_URL),
        _hkey(R, "2026-07-05"): ("2" * 40, _RUN_URL),
        _hkey(R, "2026-07-06"): ("3" * 40, _RUN_URL),
    })
    ranker = _FakeRanker({("key4hep/k4Bench", 10): Ranking(80.0, "x"),
                          ("key4hep/k4Bench", 20): Ranking(70.0, "y")})
    build_blame_report(
        _report([a, b]), packages_for_release=_provenance({
            (_PLAT, R): {"k4geo": _pkgs("a" * 40)},
        }),
        k4bench_commit_for_run=lookup, github=GitHubClient(), ranker=ranker,
    )
    assert len(ranker.requests) == 2   # one call per window, not one shared
    assert [{c.number for c in req.candidates} for req in ranker.requests] == [
        {10}, {20},
    ]


def test_a_degenerate_harness_range_is_refused(monkeypatch, caplog):
    # A cross-release group can still disagree on run ids (its key does not
    # carry them). If the narrowing ever produced a base run at or after the
    # onset run, the compare URL would be reversed — silently, confidently
    # wrong. Refuse instead.
    from k4bench.blame.builder.runs import _harness_change

    v1 = dataclasses.replace(
        _verdict(), last_accepted_run_id="2026-07-03", onset_run_id="2026-07-06",
    )
    v2 = dataclasses.replace(
        _verdict(metric="peak_rss_mb"),
        last_accepted_run_id="2026-07-07", onset_run_id="2026-07-08",
    )
    called = []

    def lookup(*key):
        called.append(key)
        return ("1" * 40, _RUN_URL)

    assert _harness_change(lookup, [v1, v2]) is None
    assert "is not an interval" in caplog.text
    assert called == []  # refused before spending a provenance read


# ── The LCG stack's own shapes, end to end ───────────────────────────────────
#
# LCG differs from Spack in three ways that every downstream stage has to carry
# unchanged: package names spelled as upstream does (``DD4hep``, ``fcc_config``),
# abbreviated commits, and repository URLs read from CERN GitLab — a best-effort
# lookup that records ``None`` when the forge is unreachable. This walks one
# regression through diff → compare link → resolved repo → candidate → the
# comment policy that decides whether a pull request is written to.

_LCG_PLAT = "x86_64-el9-gcc16-opt"
_LCG_ALLOWLIST = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / ".github/blame-comments.yml").read_text()
)


def _lcg_verdict() -> MetricVerdict:
    return dataclasses.replace(_verdict(), platform=_LCG_PLAT)


def test_an_lcg_window_reaches_the_comment_policy(monkeypatch):
    # k4geo moved and DD4hep did not. k4geo's head record lost its repo_url —
    # the GitLab lookup failed that night — which must not cost the window its
    # compare link or its candidates.
    provenance = _provenance({
        (_LCG_PLAT, "2026-07-03"): {
            "k4geo": {"commit": "9e2047a", "version": "HEAD",
                      "repo_url": "https://github.com/key4hep/k4geo.git"},
            "DD4hep": {"commit": "1c3f8ab", "version": "HEAD",
                       "repo_url": "https://github.com/AIDASoft/DD4hep.git"},
        },
        (_LCG_PLAT, "2026-07-04"): {
            "k4geo": {"commit": "b71d904", "version": "HEAD", "repo_url": None},
            "DD4hep": {"commit": "1c3f8ab", "version": "HEAD",
                       "repo_url": "https://github.com/AIDASoft/DD4hep.git"},
        },
    })
    seen: list[tuple[str, str, str]] = []

    def fake_resolve(client, slug, base, head):
        seen.append((slug, base, head))
        return RepoResolution(candidates=[
            CandidatePR(
                repo=slug, number=412, title="Retune the ECal segmentation",
                author="someone", url=f"https://github.com/{slug}/pull/412",
                merged_at="2026-07-04T09:00:00Z",
                files=("FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml",),
                additions=12, deletions=3, score=88.0, ranked=True,
            ),
        ])
    _stub_resolve(monkeypatch, fake_resolve)

    blame = build_blame_report(
        _report([_lcg_verdict()]), packages_for_release=provenance,
        github=GitHubClient(),
    )

    entry, = blame.entries
    repo, = entry.repos
    # The abbreviated shas travel through the diff untouched, and the URL the
    # base release recorded still names the repository.
    assert repo.package == "k4geo"
    assert (repo.base_commit, repo.head_commit) == ("9e2047a", "b71d904")
    assert repo.compare_url == (
        "https://github.com/key4hep/k4geo/compare/9e2047a...b71d904"
    )
    assert entry.n_unchanged == 1                      # DD4hep, LCG spelling
    assert seen == [("key4hep/k4geo", "9e2047a", "b71d904")]

    # …and the candidate that came back clears the repository allowlist, which
    # is written in GitHub's spelling and matched case-insensitively, so the
    # LCG package name never has to agree with it.
    policy = CommentPolicy.from_config(_LCG_ALLOWLIST, "sim")
    candidate, = entry.candidates
    assert policy.allows(candidate)


# ── A window opened on a replaced platform ───────────────────────────────────

_NEW_PLAT = "x86_64-el9-gcc16-opt"


def test_a_migration_window_reads_each_end_under_the_platform_it_ran_on(monkeypatch):
    # The successor's series continues the replaced platform's, so its base run
    # was measured there. Both provenance lookups and the harness lookup must
    # go to the platform that holds each run, or the window cannot be read.
    migration = dataclasses.replace(
        _verdict(), platform=_NEW_PLAT, last_accepted_platform=_PLAT,
    )
    provenance = _provenance({
        # Spack spelling and full shas on the old stack, LCG's on the new one.
        (_PLAT, "2026-07-03"): {
            "k4geo": _pkgs("a" * 40), "dd4hep": _pkgs("d" * 40),
        },
        (_NEW_PLAT, "2026-07-04"): {
            "k4geo": _pkgs("c" * 7), "DD4hep": _pkgs("d" * 7),
        },
    })
    harness_calls = []

    def harness(detector, platform, release, sample, run_id):
        harness_calls.append((platform, release, run_id))
        return ("1" * 40, None) if platform == _PLAT else ("2" * 40, None)

    _stub_resolve(monkeypatch, lambda client, slug, base, head: RepoResolution(candidates=[
        CandidatePR(repo=slug, number=10, title="t", author="a", url="u",
                    files=("src/x.cpp",), additions=5, deletions=1),
    ]))
    report = NightlyReport(generated_at="", groups=[RunGroupReport(
        detector="ALLEGRO_o1_v03", platform=_NEW_PLAT, sample="single_e",
        k4h_release="key4hep-2026-07-05", run_date="2026-07-05", run_id="2026-07-05",
        verdicts=[migration],
    )])
    ranker = _FakeRanker()
    blame = build_blame_report(
        report, packages_for_release=provenance,
        k4bench_commit_for_run=harness, github=GitHubClient(), ranker=ranker,
    )

    assert (ranker.requests[0].base_platform, ranker.requests[0].onset_platform) == (
        _PLAT, None,
    )
    assert len(blame.entries) == 1
    entry = blame.entries[0]
    assert sorted(r.package for r in entry.repos) == ["k4bench", "k4geo"]
    assert entry.n_unchanged == 1   # DD4hep at the same commit, spelled two ways
    assert sorted(harness_calls) == [
        (_PLAT, "2026-07-03", "2026-07-03"), (_NEW_PLAT, "2026-07-04", "2026-07-04"),
    ]


def test_a_migration_history_counts_changes_on_the_platform_that_measured_each_release(
    monkeypatch,
):
    history = (
        ReleasePoint(run_date="2026-07-01", value=100.0, platform=_PLAT),
        ReleasePoint(run_date="2026-07-03", value=100.0, platform=_PLAT),
        ReleasePoint(run_date="2026-07-04", value=120.0),
    )
    migration = dataclasses.replace(
        _verdict(), platform=_NEW_PLAT, last_accepted_platform=_PLAT, history=history,
    )
    provenance = _provenance({
        (_PLAT, "2026-07-01"): {"k4geo": _pkgs("0" * 40), "dd4hep": _pkgs("d" * 40)},
        (_PLAT, "2026-07-03"): {"k4geo": _pkgs("a" * 40), "dd4hep": _pkgs("d" * 40)},
        (_NEW_PLAT, "2026-07-04"): {"k4geo": _pkgs("c" * 7), "DD4hep": _pkgs("d" * 7)},
    })
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    report = NightlyReport(generated_at="", groups=[RunGroupReport(
        detector="ALLEGRO_o1_v03", platform=_NEW_PLAT, sample="single_e",
        k4h_release="key4hep-2026-07-05", run_date="2026-07-05", run_id="2026-07-05",
        verdicts=[migration],
    )])
    blame = build_blame_report(report, packages_for_release=provenance, github=GitHubClient())

    assert blame.entries[0].boundary_changes == {"2026-07-03": 1, "2026-07-04": 1}


def test_external_only_window_is_assessed_without_creating_candidates():
    from tests.unit.test_stack_capture import snapshots
    base, head = snapshots()
    # Fix HEAD revisions, leaving the measured Geant4 version as the only change.
    packages = {"k4geo": {"commit": "e1ba7bc", "version": "HEAD", "repo_url": _GH}}
    v = _verdict(base="2026-10-02", onset="2026-10-03")
    requests = []
    class Ranker:
        def rank(self, request):
            requests.append(request)
            return RankResult(assessment=RankStepAssessment("real_change", "Geant4 re-rolled long events"))
    blame = build_blame_report(
        _report([v]), packages_for_release=lambda *a: packages,
        provenance_for_run=lambda d, p, r, s, run: base if r == "2026-10-02" else head,
        ranker=Ranker(), github=None,
    )
    assert len(requests) == 1
    assert requests[0].candidates == ()
    assert [c.name for c in requests[0].external_changes] == ["Geant4"]
    entry = blame.entries[0]
    assert entry.candidates == [] and entry.repos == ()
    assert entry.assessment.verdict == "real_change"
    assert entry.to_dict()["external_changes"][0]["before"] == "11.4.2"
    assert type(entry).from_dict(entry.to_dict()) == entry
    # A field added by a newer writer is dropped, not fatal to this reader.
    newer = entry.to_dict()
    newer["external_changes"][0]["future_field"] = "ignored"
    assert type(entry).from_dict(newer) == entry


def _loaded_window(moved: str):
    """The real 2026-10-02 → 10-03 HEAD maps and captured endpoint stacks.

    Their five real moves are packages ddsim never loaded; *moved*, one it
    loaded, is moved beside them."""
    import json
    from tests.unit.test_stack_capture import FIXTURES, snapshots
    packages = {
        release: json.loads((FIXTURES / f"HEAD-{release}.json").read_text())
        for release in ("2026-10-02", "2026-10-03")
    }
    packages["2026-10-03"][moved] = {**packages["2026-10-03"][moved], "commit": "c" * 7}
    return packages, *snapshots()


def test_only_changed_packages_a_window_run_loaded_become_candidates(monkeypatch):
    packages, base, head = _loaded_window("k4geo")
    resolved = []
    _stub_resolve(monkeypatch, lambda client, slug, *a: resolved.append(slug) or RepoResolution())

    def build(head_snapshot):
        resolved.clear()
        return build_blame_report(
            _report([_verdict(base="2026-10-02", onset="2026-10-03")]),
            packages_for_release=lambda platform, release: packages[release],
            provenance_for_run=lambda d, p, r, s, run: base if r == "2026-10-02" else head_snapshot,
            github=GitHubClient(),
        ).entries[0]

    entry = build(head)
    assert [r.package for r in entry.repos] == ["k4geo"]
    assert resolved == ["key4hep/k4geo"]
    # A run without a loaded set cannot rule anything out.
    entry = build(dataclasses.replace(head, loaded=None))
    assert sorted(r.package for r in entry.repos) == [
        "acts", "ddml", "k4actstracking", "k4geo", "k4reco", "marlintrkprocessors",
    ]


def test_unmappable_packages_and_unknown_coverage_stay_candidates(monkeypatch):
    packages, base, head = _loaded_window("cldconfig")
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    every = ["acts", "cldconfig", "ddml", "k4actstracking", "k4reco", "marlintrkprocessors"]

    def repos(head_snapshot):
        entry = build_blame_report(
            _report([_verdict(base="2026-10-02", onset="2026-10-03")]),
            packages_for_release=lambda platform, release: packages[release],
            provenance_for_run=lambda d, p, r, s, run: base if r == "2026-10-02" else head_snapshot,
            github=GitHubClient(),
        ).entries[0]
        return sorted(r.package for r in entry.repos)

    # ddsim maps no Python-only package, even one its steering file imports.
    assert repos(dataclasses.replace(head, unmappable=frozenset({"cldconfig"}))) == ["cldconfig"]
    # A capture that cannot say what escaped its maps rules nothing out.
    assert repos(dataclasses.replace(head, unmappable=None)) == every
    # Every run maps stack libraries: an empty loaded set is a failed mapping.
    assert repos(dataclasses.replace(head, loaded=frozenset())) == every


def test_the_harness_is_never_filtered_by_the_loaded_stack(monkeypatch):
    packages, base, head = _loaded_window("k4geo")
    packages["2026-10-03"]["k4geo"] = packages["2026-10-02"]["k4geo"]
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())
    blame = build_blame_report(
        _report([_verdict(base="2026-10-02", onset="2026-10-03")]),
        packages_for_release=lambda platform, release: packages[release],
        provenance_for_run=lambda d, p, r, s, run: base if r == "2026-10-02" else head,
        k4bench_commit_for_run=_commits({
            _hkey("2026-10-02", "2026-10-02"): ("1" * 40, _RUN_URL),
            _hkey("2026-10-03", "2026-10-03"): ("2" * 40, _RUN_URL),
        }),
        github=GitHubClient(),
    )
    # Every stack move was unloaded; the harness is not a stack package at all.
    assert [r.package for r in blame.entries[0].repos] == ["k4bench"]


def test_scopes_sharing_a_release_window_are_filtered_by_their_own_loaded_set(monkeypatch):
    packages, base, head = _loaded_window("SIO")
    _stub_resolve(monkeypatch, lambda *a, **k: RepoResolution())

    def provenance(detector, platform, release, sample, run):
        snapshot = base if release == "2026-10-02" else head
        if detector == "IDEA_o1_v04":
            return dataclasses.replace(snapshot, loaded=snapshot.loaded - {"SIO"})
        return snapshot

    # The scope that never loaded SIO is built first: filtering it must not
    # drop SIO from the release diff the other scope reads from the same cache.
    blame = build_blame_report(
        _report_groups(*(
            (detector, "single_e", [_verdict(base="2026-10-02", onset="2026-10-03",
                                             detector=detector)])
            for detector in ("IDEA_o1_v04", "IDEA_o2_v01")
        )),
        packages_for_release=lambda platform, release: packages[release],
        provenance_for_run=provenance,
        github=GitHubClient(),
    )
    repos = {e.detector: [r.package for r in e.repos] for e in blame.entries}
    # The recorded Geant4 move keeps an entry for the scope with no candidates.
    assert repos == {"IDEA_o1_v04": [], "IDEA_o2_v01": ["SIO"]}


def _shared_step(monkeypatch, *, sid_loaded, sid_verdict=None, sid_unmappable=frozenset(),
                 packages=_MOVED, **kw):
    """ALLEGRO and SiD taking one step in one window, k4geo moved across it and
    only ALLEGRO certain to load it: ALLEGRO's entry."""
    _two_candidates(monkeypatch)
    subject = _verdict()

    def provenance(detector, platform, release, sample, run):
        loaded = {"k4geo", "ROOT"} if detector == subject.detector else sid_loaded
        return StackSnapshot(
            {}, frozenset(loaded) if loaded is not None else None,
            unmappable=sid_unmappable,
        )

    sid = sid_verdict or _verdict(detector="SiD_o2_v04")
    blame = build_blame_report(
        _report_groups(
            (subject.detector, "single_e", [subject]), ("SiD_o2_v04", "single_e", [sid]),
        ),
        packages_for_release=packages, provenance_for_run=provenance,
        github=GitHubClient(), **kw,
    )
    return next(e for e in blame.entries if e.detector == subject.detector)


_SID = f"SiD_o2_v04 · single_e · {_PLAT}"


def test_a_package_the_same_step_happened_without_is_ruled_out(monkeypatch):
    entry = _shared_step(monkeypatch, sid_loaded={"ROOT"})
    assert [(r.package, r.ruled_out_by) for r in entry.repos] == [("k4geo", (_SID,))]
    # Its pull requests stay on record; only their responsibility is excluded.
    assert len(entry.candidates) == 2
    assert all(entry.ruled_out_by(c) == (_SID,) for c in entry.candidates)
    assert type(entry).from_dict(entry.to_dict()) == entry


def test_a_step_confirmed_on_an_earlier_night_rules_a_package_out_too(monkeypatch):
    confirmed = _verdict(detector="SiD_o2_v04")
    settling = dataclasses.replace(
        confirmed, severity=Severity.OK, direction=Direction.NONE,
        value=120.0, baseline_median=120.0, pct_change=0.0,
        onset_run_id=None, onset_run_date=None,
        last_accepted_run_id=None, last_accepted_run_date=None,
        reanchor_run_date="2026-07-04",
        accepted_step=AcceptedStep(
            direction=Direction.UP, value=120.0, baseline_median=100.0, pct_change=0.2,
            first_confirmed_run_id="2026-07-04", onset_run_id="2026-07-04",
            onset_run_date="2026-07-04", last_accepted_run_id="2026-07-03",
            last_accepted_run_date="2026-07-03",
        ),
    )
    entry = _shared_step(monkeypatch, sid_loaded={"ROOT"}, sid_verdict=settling)
    assert entry.repos[0].ruled_out_by == (_SID,)


def test_nothing_is_ruled_out_without_a_witness_known_not_to_load_it(monkeypatch):
    def ruled_out(**kw):
        return [r.ruled_out_by for r in _shared_step(monkeypatch, **kw).repos]

    assert ruled_out(sid_loaded={"ROOT", "k4geo"}) == [()]
    # What the other runs loaded is unknown, or k4geo could have escaped the map.
    assert ruled_out(sid_loaded=None) == [()]
    assert ruled_out(sid_loaded=set()) == [()]
    assert ruled_out(sid_loaded={"ROOT"}, sid_unmappable=None) == [()]
    assert ruled_out(sid_loaded={"ROOT"}, sid_unmappable=frozenset({"k4geo"})) == [()]
    # The other scope measured the window and did not move.
    flat = _verdict(detector="SiD_o2_v04", severity=Severity.OK)
    assert ruled_out(sid_loaded={"ROOT"}, sid_verdict=flat) == [()]


def test_the_harness_is_never_ruled_out(monkeypatch):
    entry = _shared_step(
        monkeypatch, sid_loaded={"ROOT"}, k4bench_commit_for_run=_HARNESS_MOVED,
    )
    by_package = {r.package: r.ruled_out_by for r in entry.repos}
    assert by_package == {"k4geo": (_SID,), "k4bench": ()}


def test_a_pull_request_in_two_packages_is_ruled_out_by_a_scope_that_loaded_neither(monkeypatch):
    entry = _shared_step(monkeypatch, sid_loaded={"ROOT"})
    (out,) = entry.repos

    def ruled_out(first, second):
        return dataclasses.replace(entry, repos=(
            dataclasses.replace(out, ruled_out_by=first),
            dataclasses.replace(out, package="k4geo-data", ruled_out_by=second),
        )).ruled_out_by(out.candidates[0])

    assert ruled_out(("SiD",), ()) == ()
    # SiD loaded the second package and CLD the first: it can have moved both.
    assert ruled_out(("SiD",), ("CLD",)) == ()
    assert ruled_out(("CLD", "SiD"), ("SiD",)) == ("SiD",)


def test_a_package_that_may_ship_the_pull_request_unlisted_keeps_it_in(monkeypatch):
    entry = _shared_step(monkeypatch, sid_loaded={"ROOT"})
    (out,) = entry.repos

    def ruled_out(**sibling):
        return dataclasses.replace(entry, repos=(out, dataclasses.replace(
            out, package="k4geo-data", ruled_out_by=(), **sibling,
        ))).ruled_out_by(out.candidates[0])

    # SiD loaded k4geo-data, whose pull requests could not be read.
    assert ruled_out(candidates=(), commits_unavailable=True) == ()
    assert ruled_out(candidates=(), truncated=True) == ()
    # Read in full without listing it, or from another repository.
    assert ruled_out(candidates=()) == (_SID,)
    assert ruled_out(candidates=(), truncated=True, repo="key4hep/other") == (_SID,)
    # One repository spelled two ways is one pull request.
    assert ruled_out(candidates=tuple(
        dataclasses.replace(c, repo=c.repo.upper()) for c in out.candidates
    )) == ()


def test_two_releases_measured_on_one_date_are_told_apart(monkeypatch):
    # SiD loaded k4geo in the second window only, whose runs carry the same ids.
    _two_candidates(monkeypatch)

    def steps(detector):
        ids = {"last_accepted_run_id": "2026-07-08", "onset_run_id": "2026-07-09"}
        return [
            dataclasses.replace(_verdict(
                detector=detector, metric=metric, base=base, onset=onset,
            ), **ids)
            for metric, base, onset in (
                ("wall_time_s", "2026-07-03", "2026-07-04"),
                ("mean_time_s", "2026-07-05", "2026-07-06"),
            )
        ]

    def provenance(detector, platform, release, sample, run):
        with_k4geo = detector != "SiD_o2_v04" or release >= "2026-07-05"
        return StackSnapshot(
            {}, frozenset({"ROOT", "k4geo"} if with_k4geo else {"ROOT"}),
            unmappable=frozenset(),
        )

    allegro = _verdict().detector
    blame = build_blame_report(
        _report_groups(
            (allegro, "single_e", steps(allegro)),
            ("SiD_o2_v04", "single_e", steps("SiD_o2_v04")),
        ),
        packages_for_release=lambda _platform, release: {
            "k4geo": _pkgs(("a" if release in ("2026-07-03", "2026-07-05") else "c") * 40),
        },
        provenance_for_run=provenance, github=GitHubClient(),
    )
    assert {
        e.metric: e.repos[0].ruled_out_by for e in blame.entries if e.detector == allegro
    } == {"wall_time_s": (_SID,), "mean_time_s": ()}


def test_a_step_across_another_change_rules_nothing_out(monkeypatch):
    def ruled_out(**over):
        sid = dataclasses.replace(_verdict(detector="SiD_o2_v04"), **over)
        return _shared_step(monkeypatch, sid_loaded={"ROOT"}, sid_verdict=sid).repos[0].ruled_out_by

    assert ruled_out() == (_SID,)
    # Between two runs of the release ALLEGRO's step arrived with: the release
    # change had already left this scope flat.
    assert ruled_out(last_accepted_run_date="2026-07-04", onset_run_id="2026-07-05") == ()
    # Overlapping, but this one can have entered a release earlier.
    assert ruled_out(last_accepted_run_date="2026-07-02") == ()
    # Measured on a replaced platform, at both ends or at one.
    old = "x86_64-almalinux9-gcc13-opt"
    assert ruled_out(last_accepted_platform=old, onset_platform=old) == ()
    assert ruled_out(last_accepted_platform=old) == ()
    # Across a geometry version switch, which explains the step alone.
    assert ruled_out(last_accepted_detector="SiD_o1_v03") == ()
