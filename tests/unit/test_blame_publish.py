"""Unit tests for :mod:`k4bench.blame.publish` — the one code path that writes
into a repository k4Bench does not own. Every rule that keeps it from spamming a
pull request is asserted here against a recording fake: upsert instead of
append, no edit without a change, and never post into a thread it could not
read."""

from __future__ import annotations

import dataclasses
import json
from base64 import urlsafe_b64decode, urlsafe_b64encode

import pytest
import requests

from k4bench.blame.comment import (
    CommentPolicy,
    PRComment,
    build_comments,
    facts_digest_of,
    marker_for,
    select,
)
from k4bench.blame.comment import digest as digest_mod
from k4bench.blame.comment import state as state_mod
from k4bench.blame.comment.supersede import (
    Placement,
    moved_before,
    placements,
    supersede_targets,
    superseded_body,
    withdrawal_block,
)
from k4bench.blame.github import GitHubClient, IssueComment, RateLimitError
from k4bench.blame.models import BlameEntry, BlameReport, CandidatePR, RepoBlame
from k4bench.blame.publish import publish, supersede
from k4bench.regression.models import (
    Direction,
    MetricVerdict,
    NightlyReport,
    RunGroupReport,
    Severity,
)

_MARKER = "<!-- k4bench-blame-comment:v1 window=2026-07-03..2026-07-04 -->"
_BOT = "k4bench-bot"


@dataclasses.dataclass(frozen=True)
class _Fixed:
    """A draft whose body is already decided. The upsert rules — markers,
    ownership, digests, failure handling — need no renderer behind them; the
    lineage merge is exercised against really rendered drafts further down."""

    repo: str
    number: int
    marker: str
    body: str
    score: float = 91.0
    facts_digest: str = ""

    @property
    def target(self) -> str:
        return f"{self.repo}#{self.number}"

    def render(self, previous_bodies=()) -> PRComment:
        return PRComment(
            repo=self.repo, number=self.number, marker=self.marker,
            body=self.body, score=self.score, facts_digest=self.facts_digest,
        )


def _comment(body: str = f"{_MARKER}\nbody text", number: int = 7) -> _Fixed:
    return _Fixed(repo="key4hep/k4geo", number=number, marker=_MARKER, body=body)


def _window_comment(
    base: str | None, onset: str, *, number: int = 7, suite: str = "sim",
) -> _Fixed:
    marker = marker_for(base, onset, suite)
    return _Fixed(
        repo="key4hep/k4geo", number=number, marker=marker, body=f"{marker}\nnew body",
    )


def _mine(comment_id: int, body: str, *, updated_at: str = "") -> IssueComment:
    """A comment the bot itself wrote — carries the marker *and* its login."""
    return IssueComment(comment_id, body, author=_BOT, updated_at=updated_at)


def _observation_marker(**overrides) -> str:
    payload = {
        "report_night": "2026-07-03",
        "base_release": "2026-07-01",
        "onset_release": "2026-07-02",
        "regressions": 2,
        "scopes": 1,
        "up": 1,
        "down": 1,
        "none": 0,
        "url": "https://dashboard.example/?report=2026-07-03",
        **overrides,
    }
    encoded = urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()
    ).decode().rstrip("=")
    return f"<!-- k4bench-blame-observation:v1 {encoded} -->"


class _FakeGitHub:
    """Records every call, and answers reads from ``threads``.

    ``threads`` maps a PR number to the comments already on it, or to ``None``
    for a thread that cannot be read. ``write_fails`` makes writes return
    ``None``, and ``raises`` makes the read blow up. ``login`` is the identity
    ``authenticated_login`` reports for this token (``None`` = could not read it).

    ``login_raises`` is the other way identity resolution fails: not "read it and
    found nothing" but "never completed the read" — a timeout, a proxy's HTML
    error page, a rate limit.
    """

    def __init__(self, threads=None, *, write_fails=False, raises=None, login=_BOT,
                 login_raises=None):
        self.threads = threads or {}
        self.write_fails = write_fails
        self.raises = raises
        self.login = login
        self.login_raises = login_raises
        self.created: list[tuple[int, str]] = []
        self.updated: list[tuple[int, str]] = []
        self.reads: list[int] = []
        self.logins = 0


@pytest.fixture(autouse=True)
def _patch_github(monkeypatch):
    """Route the module's GitHub calls to whichever fake a test builds."""
    import k4bench.blame.publish as pub

    def _login(client):
        client.logins += 1
        if client.login_raises is not None:
            raise client.login_raises
        return client.login

    def _list(client, slug, number):
        client.reads.append(number)
        if client.raises is not None:
            raise client.raises
        return client.threads.get(number, [])

    def _create(client, slug, number, body):
        client.created.append((number, body))
        return None if client.write_fails else "https://x/new"

    def _update(client, slug, comment_id, body):
        client.updated.append((comment_id, body))
        return None if client.write_fails else "https://x/edited"

    monkeypatch.setattr(pub, "authenticated_login", _login)
    monkeypatch.setattr(pub, "list_issue_comments", _list)
    monkeypatch.setattr(pub, "create_issue_comment", _create)
    monkeypatch.setattr(pub, "update_issue_comment", _update)


def test_posts_when_the_pr_has_no_comment_of_ours():
    gh = _FakeGitHub({7: [IssueComment(1, "an unrelated review comment")]})
    result = publish(gh, [_comment()])
    assert result.created == ["key4hep/k4geo#7"]
    assert gh.created and not gh.updated


def test_edits_in_place_when_the_body_changed():
    # A regression that still stands with a refreshed likelihood is one comment
    # edited, never a second one appended to the thread.
    gh = _FakeGitHub({7: [_mine(42, f"{_MARKER}\nyesterday's body")]})
    result = publish(gh, [_comment()])
    assert result.updated == ["key4hep/k4geo#7"]
    assert gh.updated == [(42, f"{_MARKER}\nbody text")]
    assert not gh.created


def test_an_expanding_window_adopts_and_rewrites_its_predecessor():
    previous = marker_for("2026-07-01", "2026-07-03")
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({7: [_mine(42, f"{previous}\nyesterday's body")]})

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert gh.updated == [(42, current.body)]
    assert gh.updated[0][1].splitlines()[0] == current.marker
    assert not gh.created


def test_a_reco_comment_never_takes_over_a_sim_comment_on_the_same_pull_request():
    # The sim comment's window contains the reco one, which for one suite would
    # make it the lineage to rewrite. Two suites' findings are two comments.
    sim = marker_for("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({7: [_mine(42, f"{sim}\nthe sim finding")]})
    reco = _window_comment("2026-07-02", "2026-07-04", suite="reco")

    result = publish(gh, [reco])

    assert result.created == ["key4hep/k4geo#7"]
    assert not gh.updated
    assert gh.created[0][1].splitlines()[0] == reco.marker


def test_a_reco_comment_continues_its_own_lineage():
    previous = marker_for("2026-07-01", "2026-07-03", "reco")
    sim = marker_for("2026-07-01", "2026-07-03")
    gh = _FakeGitHub({7: [_mine(41, f"{sim}\nsim"), _mine(42, f"{previous}\nreco")]})
    reco = _window_comment("2026-07-01", "2026-07-04", suite="reco")

    publish(gh, [reco])

    assert gh.updated == [(42, reco.body)]
    assert not gh.created


def test_migration_rewrites_the_marker_even_when_the_facts_are_unchanged():
    previous = marker_for("2026-07-01", "2026-07-03")
    current_marker = marker_for("2026-07-01", "2026-07-04")
    digest = "abc123"
    current = _Fixed(
        repo="key4hep/k4geo", number=7, marker=current_marker,
        body=(
            f"{current_marker}\n<!-- k4bench-blame-facts:{digest} -->\nnew wording"
        ),
        score=91.0, facts_digest=digest,
    )
    posted = f"{previous}\n<!-- k4bench-blame-facts:{digest} -->\nold wording"
    gh = _FakeGitHub({7: [_mine(42, posted)]})

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert gh.updated == [(42, current.body)]
    assert not gh.created


def _observations_of(body: str) -> list[dict]:
    """The observations a rendered body carries in its hidden markers."""
    prefix = "<!-- k4bench-blame-observation:v1 "
    return [
        json.loads(
            urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        )
        for encoded in (
            line.removeprefix(prefix).removesuffix(" -->")
            for line in body.splitlines()
            if line.startswith(prefix)
        )
    ]


def _observed(base: str, onset: str, *, night: str, metrics=("wall_time_s",), pct=0.20):
    """A really rendered draft confirming *metrics* in ``(base, onset]`` on
    *night* — the observation it records is exactly what its rows say."""
    verdicts = [
        _verdict(metric=metric, base=base, onset=onset, pct=pct) for metric in metrics
    ]
    return _rendered(verdicts, dict.fromkeys(metrics, 91.0), night=night)


def _observation(night: str, base: str, onset: str, regressions: int) -> dict:
    return {
        "report_night": night,
        "base_release": base,
        "onset_release": onset,
        "regressions": regressions,
        "scopes": 1,
        "up": regressions,
        "down": 0,
        "none": 0,
        "url": f"{_DASH}?tab=Overview&view=Nightly+Report&report={night}",
    }


def test_a_created_comment_writes_its_current_observation():
    comment = _observed(
        "2026-07-01", "2026-07-03", night="2026-07-04",
        metrics=("wall_time_s", "mean_time_s"),
    )
    gh = _FakeGitHub({7: []})

    result = publish(gh, [comment])

    assert result.created == ["key4hep/k4geo#7"]
    body = gh.created[0][1]
    # A first comment has nothing to compare its observation against, so the
    # visible section is withheld — but the marker that carries it into the
    # next night is written, and holds the night's counts exactly.
    assert "Observation history" not in body
    assert _observations_of(body) == [
        _observation("2026-07-04", "2026-07-01", "2026-07-03", 2),
    ]


def test_an_expanding_update_carries_the_previous_observation_forward():
    previous = _observed(
        "2026-07-01", "2026-07-03", night="2026-07-04",
        metrics=("wall_time_s", "mean_time_s"),
    )
    first_run = _FakeGitHub({7: []})
    assert publish(first_run, [previous]).created
    posted = first_run.created[0][1]

    current = _observed(
        "2026-07-01", "2026-07-05", night="2026-07-06",
        metrics=("peak_rss_mb", "mean_rss_mb", "user_cpu_s"),
    )
    second_run = _FakeGitHub({7: [_mine(42, posted)]})

    result = publish(second_run, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    body = second_run.updated[0][1]
    assert "Observation history</b> — 2 material updates" in body
    assert _observations_of(body) == [
        _observation("2026-07-06", "2026-07-01", "2026-07-05", 3),
        _observation("2026-07-04", "2026-07-01", "2026-07-03", 2),
    ]
    assert "| 3 | 1 | 3 UP · 0 DOWN |" in body
    assert "| 2 | 1 | 2 UP · 0 DOWN |" in body


def test_observation_history_is_bounded_and_counts_omitted_updates():
    posted = ""
    for day in range(1, 26):
        # A step that moves visibly every night, so every night is material.
        comment = _observed(
            "2026-06-29", "2026-06-30", night=f"2026-07-{day:02d}",
            pct=0.10 + day / 100,
        )
        gh = _FakeGitHub({7: [] if not posted else [_mine(42, posted)]})
        assert publish(gh, [comment]).failed == []
        posted = (gh.created or gh.updated)[0][1]

    nights = [item["report_night"] for item in _observations_of(posted)]
    assert len(nights) == 20
    assert nights[0] == "2026-07-25" and nights[-1] == "2026-07-06"
    assert posted.count("k4bench-blame-observations-omitted:v1") == 1
    assert "20 material updates · 5 earlier updates omitted" in posted
    assert len(posted.encode()) < 65_536


@pytest.mark.parametrize(
    "overrides",
    [
        {"report_night": 123},
        {"onset_release": ["2026-07-02"]},
        {"regressions": True},
        {"url": "https://dashboard.example/) [pwn](https://evil.example"},
    ],
    ids=["non-string-date", "non-string-onset", "boolean-count", "markdown-url"],
)
def test_invalid_observation_metadata_is_ignored(overrides):
    current = _observed("2026-07-01", "2026-07-02", night="2026-07-04")
    previous = (
        f"{current.marker}\n<!-- k4bench-blame-facts:old -->\n"
        f"{_observation_marker(**overrides)}"
    )
    gh = _FakeGitHub({7: [_mine(42, previous)]})

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    body = gh.updated[0][1]
    assert body.count("k4bench-blame-observation:v1") == 1
    assert "evil.example" not in body


def test_a_same_night_rerun_replaces_instead_of_duplicating_its_observation():
    previous = _observed(
        "2026-07-01", "2026-07-03", night="2026-07-04",
        metrics=("wall_time_s", "mean_time_s"),
    )
    first_run = _FakeGitHub({7: []})
    assert publish(first_run, [previous]).created

    current = _observed("2026-07-01", "2026-07-03", night="2026-07-04")
    gh = _FakeGitHub({7: [_mine(42, first_run.created[0][1])]})

    assert publish(gh, [current]).updated
    body = gh.updated[0][1]
    assert _observations_of(body) == [
        _observation("2026-07-04", "2026-07-01", "2026-07-03", 1),
    ]


def test_an_unchanged_night_does_not_append_history_or_trigger_an_edit():
    previous = _observed("2026-07-01", "2026-07-03", night="2026-07-04")
    first_run = _FakeGitHub({7: []})
    assert publish(first_run, [previous]).created

    unchanged = _observed("2026-07-01", "2026-07-03", night="2026-07-05")
    gh = _FakeGitHub({7: [_mine(42, first_run.created[0][1])]})

    result = publish(gh, [unchanged])

    assert result.unchanged == ["key4hep/k4geo#7"]
    assert not gh.updated


def test_an_exact_marker_wins_over_an_older_contained_marker():
    previous = marker_for("2026-07-01", "2026-07-03")
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, f"{previous}\nolder body"),
            _mine(42, f"{current.marker}\nyesterday's body"),
        ],
    })

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert gh.updated == [(42, current.body)]
    assert not gh.created


def test_the_unique_latest_contained_marker_is_migrated():
    oldest = marker_for("2026-07-01", "2026-07-02")
    latest = marker_for("2026-07-01", "2026-07-03")
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, f"{oldest}\noldest body"),
            _mine(42, f"{latest}\nlatest body"),
        ],
    })

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert gh.updated == [(42, current.body)]
    assert not gh.created


def test_a_narrowing_window_adopts_and_rewrites_its_wider_lineage_comment():
    previous = marker_for("2026-07-01", "2026-07-05")
    current = _window_comment("2026-07-01", "2026-07-03")
    gh = _FakeGitHub({7: [_mine(42, f"{previous}\nwider body")]})

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert gh.updated == [(42, current.body)]
    assert not gh.created


def test_a_narrowing_window_migrates_the_unique_nearest_container():
    widest = marker_for(None, "2026-07-06")
    nearest = marker_for("2026-07-01", "2026-07-05")
    current = _window_comment("2026-07-02", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, f"{widest}\nwidest body"),
            _mine(42, f"{nearest}\nnearest body"),
        ],
    })

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert gh.updated == [(42, current.body)]
    assert not gh.created


@pytest.mark.parametrize(
    ("first", "second", "current_window"),
    [
        ((None, "2026-06-01"), ("2026-06-20", "2026-07-01"),
         (None, "2026-07-01")),
        (("2026-07-01", "2026-07-04"), ("2026-07-02", "2026-07-05"),
         ("2026-07-02", "2026-07-04")),
        (("2026-07-02", "2026-07-03"), ("2026-07-01", "2026-07-05"),
         ("2026-07-02", "2026-07-04")),
    ],
    ids=["converging-open-window", "incomparable-containers", "both-sides"],
)
def test_ambiguous_lineage_migrates_the_most_recently_updated_comment(
    first, second, current_window,
):
    first_marker = marker_for(*first)
    second_marker = marker_for(*second)
    current = _window_comment(*current_window)
    gh = _FakeGitHub({
        7: [
            _mine(
                41, f"{first_marker}\nfirst body",
                updated_at="2026-07-09T00:00:00Z",
            ),
            _mine(
                42, f"{second_marker}\nsecond body",
                updated_at="2026-07-08T00:00:00Z",
            ),
        ],
    })

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert result.failed == []
    assert gh.updated == [(41, current.body)]
    assert not gh.created

    rerun = _FakeGitHub({
        7: [
            _mine(41, current.body, updated_at="2026-07-10T00:00:00Z"),
            _mine(42, f"{second_marker}\nsecond body"),
        ],
    })
    rerun_result = publish(rerun, [current])
    assert rerun_result.unchanged == ["key4hep/k4geo#7"]
    assert rerun_result.failed == []
    assert not rerun.created and not rerun.updated


def test_duplicate_predecessor_markers_fail_closed():
    previous = marker_for("2026-07-01", "2026-07-03")
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, f"{previous}\nfirst body"),
            _mine(42, f"{previous}\nsecond body"),
        ],
    })

    result = publish(gh, [current])

    assert result.failed == ["key4hep/k4geo#7"]
    assert not gh.created and not gh.updated


def test_a_non_containing_marker_remains_a_separate_comment():
    separate = marker_for("2026-06-01", "2026-06-02")
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({7: [_mine(42, f"{separate}\nseparate finding")]})

    result = publish(gh, [current])

    assert result.created == ["key4hep/k4geo#7"]
    assert not gh.updated


def test_a_foreign_predecessor_marker_is_never_adopted():
    previous = marker_for("2026-07-01", "2026-07-03")
    current = _window_comment("2026-07-01", "2026-07-04")
    foreign = IssueComment(42, f"{previous}\nnot ours", author="mallory")
    gh = _FakeGitHub({7: [foreign]})

    result = publish(gh, [current])

    assert result.created == ["key4hep/k4geo#7"]
    assert not gh.updated


def test_unchanged_body_performs_no_write_at_all():
    # An edit re-surfaces the comment for everyone watching the PR, so an
    # identical body must not produce one.
    body = f"{_MARKER}\nbody text"
    gh = _FakeGitHub({7: [_mine(42, body)]})
    result = publish(gh, [_comment(body)])
    assert result.unchanged == ["key4hep/k4geo#7"]
    assert not gh.created and not gh.updated


def test_unreadable_thread_is_skipped_rather_than_duplicated():
    gh = _FakeGitHub({7: None})
    result = publish(gh, [_comment()])
    assert result.failed == ["key4hep/k4geo#7"]
    assert not gh.created


def test_a_failed_write_is_recorded_not_raised():
    gh = _FakeGitHub({7: []}, write_fails=True)
    result = publish(gh, [_comment()])
    assert result.failed == ["key4hep/k4geo#7"]
    assert result.created == []


def test_one_bad_pr_does_not_stop_the_others():
    gh = _FakeGitHub({7: None, 8: []})
    result = publish(gh, [_comment(number=7), _comment(number=8)])
    assert result.failed == ["key4hep/k4geo#7"]
    assert result.created == ["key4hep/k4geo#8"]


def test_rate_limit_aborts_the_run():
    # Past a rate limit nothing else will succeed; stop rather than hammer.
    gh = _FakeGitHub({7: []}, raises=RateLimitError("throttled"))
    with pytest.raises(RateLimitError):
        publish(gh, [_comment()])


def test_a_quoted_marker_from_another_author_is_not_edited():
    # Someone pasting the hidden marker into their own comment must not divert
    # the edit: with no comment of the bot's own on the thread, it posts a fresh
    # one rather than trying (and failing) to PATCH a comment it does not own.
    quoted = IssueComment(9, f"look what the bot said: {_MARKER}", author="mallory")
    gh = _FakeGitHub({7: [quoted]})
    result = publish(gh, [_comment()])
    assert result.created == ["key4hep/k4geo#7"]
    assert not gh.updated


def test_the_login_is_resolved_once_for_the_whole_run():
    gh = _FakeGitHub({7: [], 8: []})
    publish(gh, [_comment(number=7), _comment(number=8)])
    assert gh.logins == 1


def test_an_unreadable_login_fails_closed_and_posts_nothing():
    # An off-repository write must never guess at ownership: if the bot cannot
    # establish its own login, it edits nothing and reads no thread at all.
    gh = _FakeGitHub({7: [_mine(42, f"{_MARKER}\nyesterday")]}, login=None)
    result = publish(gh, [_comment()])
    assert result.failed == ["key4hep/k4geo#7"]
    assert not gh.created and not gh.updated and not gh.reads


def test_a_marker_only_in_the_body_not_the_first_line_is_not_ours():
    # The marker identifies our comment only as its first line; the same string
    # quoted deeper in a comment (even one authored by the bot) is not a match.
    quoted = IssueComment(9, f"as noted:\n{_MARKER}\ntext", author=_BOT)
    gh = _FakeGitHub({7: [quoted]})
    result = publish(gh, [_comment()])
    assert result.created == ["key4hep/k4geo#7"]
    assert not gh.updated


def test_dry_run_writes_nothing_and_says_so():
    gh = _FakeGitHub({7: []})
    result = publish(gh, [_comment()], dry_run=True)
    assert result.planned == ["key4hep/k4geo#7"]
    assert (result.created, result.updated, result.unchanged) == ([], [], [])
    assert not gh.reads  # not even a read: a dry run touches GitHub not at all
    assert "dry run" in result.summary


def test_client_type_is_the_shared_github_client():
    # The fake stands in for a real client; keep the seam honest.
    assert publish(GitHubClient(token=None), [], dry_run=True).planned == []


# ── The facts digest ──────────────────────────────────────────────────────────
# Part of a comment is model prose, regenerated every night and never repeating
# itself word for word. What decides an edit is the hidden digest of the
# *benchmark facts* underneath it, so a rephrased summary of the same
# regressions notifies nobody.

def _digested(digest: str, text: str, *, number: int = 7) -> _Fixed:
    body = f"{_MARKER}\n<!-- k4bench-blame-facts:{digest} -->\n{text}"
    return _Fixed(
        repo="key4hep/k4geo", number=number, marker=_MARKER, body=body,
        score=91.0, facts_digest=digest,
    )


def test_the_same_facts_worded_differently_are_not_edited():
    posted = _digested("abc123", "Only ALLEGRO moved.")
    gh = _FakeGitHub({7: [_mine(42, posted.body)]})
    result = publish(gh, [_digested("abc123", "ALLEGRO alone shows the step.")])
    assert result.unchanged == ["key4hep/k4geo#7"]
    assert not gh.updated


def test_changed_facts_are_edited():
    gh = _FakeGitHub({7: [_mine(42, _digested("abc123", "Only ALLEGRO moved.").body)]})
    result = publish(gh, [_digested("def456", "Only ALLEGRO moved.")])
    assert result.updated == ["key4hep/k4geo#7"]


def test_a_standing_comment_with_no_readable_digest_is_rewritten():
    # Nothing to compare against, so the whole-body rule applies: erring towards
    # an edit beats leaving a body nobody can verify is current.
    gh = _FakeGitHub({7: [_mine(42, f"{_MARKER}\nan older body")]})
    result = publish(gh, [_digested("abc123", "Only ALLEGRO moved.")])
    assert result.updated == ["key4hep/k4geo#7"]
    assert "k4bench-blame-facts:abc123" in gh.updated[0][1]


# ── Fail-closed on identity, duplicates and size ──────────────────────────────
# Three ways a run can be in a state where *writing anything* is the wrong move.
# Each records a failure and performs no write, rather than guessing.

@pytest.mark.parametrize(
    "failure",
    [
        requests.Timeout("GET /user timed out"),
        ValueError("Expecting value: line 1 column 1 (char 0)"),
        RuntimeError("proxy returned an HTML error page"),
    ],
    ids=["timeout", "malformed-json", "unexpected"],
)
def test_a_login_that_raises_fails_closed_like_one_that_is_unreadable(failure):
    # The publisher's contract is that only a rate limit escapes it. Identity
    # resolution runs before the per-comment guard, so a raising GET /user would
    # otherwise take the whole run down with a traceback — and, worse, do so
    # having decided nothing about the comments it was holding.
    gh = _FakeGitHub(
        {7: [_mine(42, f"{_MARKER}\nyesterday")]}, login_raises=failure,
    )
    result = publish(gh, [_comment(number=7), _comment(number=8)])
    assert result.failed == ["key4hep/k4geo#7", "key4hep/k4geo#8"]
    assert (result.created, result.updated, result.unchanged) == ([], [], [])
    # No thread is even read once ownership cannot be established.
    assert not gh.reads


def test_a_rate_limited_login_still_aborts_the_run():
    # The one exception to fail-closed-and-continue: past a rate limit nothing
    # will succeed, and the caller wants to know the night stopped.
    gh = _FakeGitHub({7: []}, login_raises=RateLimitError("throttled"))
    with pytest.raises(RateLimitError):
        publish(gh, [_comment()])
    assert not gh.reads


def test_two_owned_comments_for_one_window_are_never_silently_edited():
    # The upsert's identity assumption is broken. Editing an arbitrary one
    # leaves the other standing with stale reasoning, and posting a third makes
    # it worse — so the pull request is skipped and the duplicates named.
    body = f"{_MARKER}\nyesterday"
    gh = _FakeGitHub({7: [_mine(42, body), _mine(43, body)]})
    result = publish(gh, [_comment()])
    assert result.failed == ["key4hep/k4geo#7"]
    assert not gh.created and not gh.updated


def test_a_body_over_githubs_limit_fails_before_the_write():
    # GitHub rejects an oversized body outright rather than truncating it. The
    # renderer's caps are meant to stay clear of that; if one is mis-sized, the
    # failure should name the comment here rather than arrive as a 422.
    huge = f"{_MARKER}\n" + "x" * 70_000
    gh = _FakeGitHub({7: []})
    result = publish(gh, [_comment(huge)])
    assert result.failed == ["key4hep/k4geo#7"]
    assert not gh.created


def test_a_body_at_the_limit_is_measured_in_bytes_not_characters():
    # Multi-byte prose (a model summary, a detector name) costs more than one
    # byte per character, and GitHub counts bytes.
    body = f"{_MARKER}\n" + "é" * 40_000  # 40k chars, ~80k bytes
    assert len(body) < 65536 < len(body.encode())
    gh = _FakeGitHub({7: []})
    assert publish(gh, [_comment(body)]).failed == ["key4hep/k4geo#7"]


# ── Nearest-lineage duplicates ────────────────────────────────────────────────

def test_duplicates_behind_a_unique_nearest_comment_do_not_block_the_write():
    # Two stale duplicates at ..07-02 are an anomaly for a human to clear, but
    # the ..07-03 comment is the unambiguous survivor: refusing to write would
    # leave this pull request permanently unwritable over comments the migration
    # does not even touch.
    distant = marker_for("2026-07-01", "2026-07-02")
    nearest = marker_for("2026-07-01", "2026-07-03")
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, f"{distant}\nfirst duplicate"),
            _mine(42, f"{distant}\nsecond duplicate"),
            _mine(43, f"{nearest}\nnearest body"),
        ],
    })

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert result.failed == []
    assert gh.updated == [(43, current.body)]
    assert not gh.created


def test_duplicates_at_the_nearest_window_still_fail_closed():
    # Here the migration target itself is ambiguous: editing one would leave the
    # other standing with stale reasoning.
    nearest = marker_for("2026-07-01", "2026-07-03")
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, f"{nearest}\nfirst body"),
            _mine(42, f"{nearest}\nsecond body"),
        ],
    })

    result = publish(gh, [current])

    assert result.failed == ["key4hep/k4geo#7"]
    assert not gh.created and not gh.updated


def test_duplicate_exact_current_markers_still_fail_closed():
    current = _window_comment("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, f"{current.marker}\nfirst body"),
            _mine(42, f"{current.marker}\nsecond body"),
        ],
    })

    result = publish(gh, [current])

    assert result.failed == ["key4hep/k4geo#7"]
    assert not gh.created and not gh.updated


def test_a_migration_past_distant_duplicates_settles_on_the_next_run():
    # The night after the migration, the exact marker matches and the duplicates
    # behind it are simply not in the lineage any more: no write at all.
    distant = marker_for("2026-07-01", "2026-07-02")
    nearest = marker_for("2026-07-01", "2026-07-03")
    digest = "settled"
    marker = marker_for("2026-07-01", "2026-07-04")
    current = _Fixed(
        repo="key4hep/k4geo", number=7, marker=marker,
        body=f"{marker}\n<!-- k4bench-blame-facts:{digest} -->\nbody",
        score=91.0, facts_digest=digest,
    )
    first_run = _FakeGitHub({
        7: [
            _mine(41, f"{distant}\nfirst duplicate"),
            _mine(42, f"{distant}\nsecond duplicate"),
            _mine(43, f"{nearest}\nnearest body"),
        ],
    })
    assert publish(first_run, [current]).updated == ["key4hep/k4geo#7"]

    rerun = _FakeGitHub({
        7: [
            _mine(41, f"{distant}\nfirst duplicate"),
            _mine(42, f"{distant}\nsecond duplicate"),
            _mine(43, first_run.updated[0][1]),
        ],
    })
    result = publish(rerun, [current])

    assert result.unchanged == ["key4hep/k4geo#7"]
    assert not rerun.created and not rerun.updated


# ── Against a really rendered comment ─────────────────────────────────────────

_PLAT = "x86_64-almalinux9-gcc14.2.0-opt"
_DASH = "https://k4bench-dashboard.app.cern.ch"


def _verdict(*, metric, onset, pct, severity=Severity.CONFIRMED, base="2026-07-01"):
    return MetricVerdict(
        detector="ALLEGRO_o1_v03", platform=_PLAT, sample="single_e-_10GeV",
        label="baseline", metric_family="time", metric=metric, sub_detector=None,
        run_id="2026-07-05", run_date=onset, value=120.0, baseline_median=100.0,
        baseline_mad=1.0, pct_change=pct, z_score=6.0, severity=severity,
        direction=Direction.UP, reason="step",
        onset_run_id=onset, onset_run_date=onset,
        last_accepted_run_id=base, last_accepted_run_date=base,
        first_confirmed_run_id="2026-07-05",
    )


def _night(verdicts, scores, *, night="2026-07-05", number=7):
    """One night's report and sidecar for these verdicts, each attributed to
    ``key4hep/k4geo#<number>`` at ``scores[metric]``."""
    group = RunGroupReport(
        detector="ALLEGRO_o1_v03", platform=_PLAT, sample="single_e-_10GeV",
        k4h_release="key4hep-2026-07-04", run_date=night, run_id=night,
        verdicts=list(verdicts), reliable=True,
    )
    report = NightlyReport(generated_at=f"{night}T00:00:00", groups=[group])
    entries = tuple(
        BlameEntry(
            detector=v.detector, platform=v.platform, sample=v.sample,
            label=v.label, metric=v.metric, sub_detector=v.sub_detector,
            base_release=v.last_accepted_run_date,
            onset_release=v.onset_run_date,
            repos=(
                RepoBlame(
                    package="k4geo", repo="key4hep/k4geo",
                    base_commit="a" * 40, head_commit="c" * 40,
                    compare_url="https://github.com/key4hep/k4geo/compare/a...c",
                    status="CHANGED",
                    candidates=(
                        CandidatePR(
                            repo="key4hep/k4geo", number=number,
                            title="Add a per-step material lookup", author="alice",
                            url=f"https://github.com/key4hep/k4geo/pull/{number}",
                            merged_at="2026-07-04T09:00:00Z",
                            files=("src/a.cpp",), additions=40, deletions=2,
                            score=scores[v.metric], description="A lookup.",
                            ranked=True,
                        ),
                    ),
                ),
            ),
            n_unchanged=18,
        )
        for v in verdicts
        if v.severity is Severity.CONFIRMED
    )
    blame = BlameReport(
        generated_at="x", report_night=night, entries=entries,
    )
    return report, blame


def _rendered(verdicts, scores, *, night="2026-07-05"):
    """One really rendered comment for these verdicts — the whole select and
    build path, so the publisher is exercised against the body and digest the
    renderer actually produces rather than against a stand-in."""
    report, blame = _night(verdicts, scores, night=night)
    policy = CommentPolicy.from_config({"repos": {"sim": ["key4hep/k4geo"]}}, "sim")
    return build_comments(
        select(report, blame, policy), dashboard_url=_DASH,
        min_score=policy.min_score,
    )[0]


def test_an_evidence_rows_onset_moving_updates_the_standing_comment():
    # The plan's own window marker does not move, so publisher migration cannot
    # force this edit — only the digest can. The Onset cell and the row's
    # `reg_onset=` deep link both change, so a stale body must not stand.
    lead = _verdict(metric="wall_time_s", onset="2026-07-05", pct=0.20)
    scores = {"wall_time_s": 91.0, "mean_time_s": 85.0}

    first = _rendered([lead, _verdict(metric="mean_time_s", onset="2026-07-03",
                                      pct=0.14)], scores)
    posted = _FakeGitHub({7: []})
    assert publish(posted, [first]).created == ["key4hep/k4geo#7"]
    standing = posted.created[0][1]

    second = _rendered([lead, _verdict(metric="mean_time_s", onset="2026-07-04",
                                       pct=0.14)], scores)
    assert first.marker == second.marker            # the same plan window
    assert first.render().facts_digest != second.render().facts_digest

    gh = _FakeGitHub({7: [_mine(42, standing)]})
    result = publish(gh, [second])

    assert result.updated == ["key4hep/k4geo#7"]
    body = gh.updated[0][1]
    assert "reg_onset=2026-07-04" in body
    assert "reg_onset=2026-07-03" not in body

    # And an otherwise identical re-run of the same night writes nothing.
    settled = _FakeGitHub({7: [_mine(42, body)]})
    assert publish(settled, [
        _rendered([lead, _verdict(metric="mean_time_s", onset="2026-07-04",
                                  pct=0.14)], scores),
    ]).unchanged == ["key4hep/k4geo#7"]
    assert not settled.updated


def test_a_render_version_bump_repairs_a_standing_comment_exactly_once(monkeypatch):
    # A comment posted by the previous renderer, on facts that have not moved
    # since: the bump is the only thing that can bring it into the new form,
    # and it must do so once, not on every later night.
    rows = [_verdict(metric="wall_time_s", onset="2026-07-05", pct=0.20)]
    scores = {"wall_time_s": 91.0}
    with monkeypatch.context() as patch:
        patch.setattr(digest_mod, "_RENDER_VERSION", digest_mod._RENDER_VERSION - 1)
        old = _rendered(rows, scores).render()
    current = _rendered(rows, scores)
    assert old.facts_digest != current.render().facts_digest

    gh = _FakeGitHub({7: [_mine(42, old.body)]})
    result = publish(gh, [current])
    assert result.updated == ["key4hep/k4geo#7"]
    repaired = gh.updated[0][1]

    settled = _FakeGitHub({7: [_mine(42, repaired)]})
    again = publish(settled, [_rendered(rows, scores, night="2026-07-06")])
    assert again.unchanged == ["key4hep/k4geo#7"]
    assert not settled.updated


def _retained_rows_of(body: str) -> list[dict]:
    """The snapshots a rendered body carries in its hidden retained marker."""
    line = next(
        line for line in body.splitlines()
        if line.startswith("<!-- k4bench-blame-retained:v2 ")
    )
    encoded = line.removeprefix("<!-- k4bench-blame-retained:v2 ").removesuffix(" -->")
    payload = json.loads(
        urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    )
    return payload["rows"]


def test_a_row_that_stops_being_confirmed_is_retained_through_the_upsert():
    # The whole point, across a real write: the strongest row drops to WATCH and
    # the comment keeps showing it, at the evidence last published for it, from
    # the state marker the previous body carried.
    strong = _verdict(metric="mean_time_s", onset="2026-07-03", pct=0.367)
    weak = _verdict(metric="wall_time_s", onset="2026-07-05", pct=0.12)
    scores = {"mean_time_s": 88.0, "wall_time_s": 82.0}

    first_run = _FakeGitHub({7: []})
    assert publish(first_run, [_rendered([strong, weak], scores)]).created
    standing = first_run.created[0][1]

    watching = dataclasses.replace(strong, severity=Severity.WATCH)
    gh = _FakeGitHub({7: [_mine(42, standing)]})
    result = publish(gh, [_rendered([watching, weak], scores, night="2026-07-06")])

    assert result.updated == ["key4hep/k4geo#7"]
    body = gh.updated[0][1]
    row = next(line for line in body.splitlines() if "mean_time_s" in line
               and line.startswith("| ["))
    assert "+36.7%" in row and "88%" in row
    # Its own window, not the comment's: the row entered on 2026-07-01 →
    # 2026-07-03 while the comment now spans through 2026-07-05.
    assert "`2026-07-01` → `2026-07-03`" in row
    assert body.count("<!-- k4bench-blame-retained:v2 ") == 1
    assert len(body.encode()) < 65_536


def test_a_converging_lineage_hands_its_retained_rows_to_the_survivor():
    # Two comparable comments converge; only the survivor is rewritten, so no
    # exact marker is ever duplicated, and it carries both lineages' history.
    strong = _verdict(metric="mean_time_s", onset="2026-07-03", pct=0.367)
    weak = _verdict(metric="wall_time_s", onset="2026-07-05", pct=0.12)
    scores = {"mean_time_s": 88.0, "wall_time_s": 82.0}

    seeded = _FakeGitHub({7: []})
    assert publish(seeded, [_rendered([strong], {"mean_time_s": 88.0})]).created
    older = seeded.created[0][1]

    watching = dataclasses.replace(strong, severity=Severity.WATCH)
    current = _rendered([watching, weak], scores, night="2026-07-06")
    unrelated = marker_for("2026-07-01", "2026-07-04")
    gh = _FakeGitHub({
        7: [
            _mine(41, older, updated_at="2026-07-05T00:00:00Z"),
            _mine(42, f"{unrelated}\nan emptier lineage",
                  updated_at="2026-07-06T00:00:00Z"),
        ],
    })

    result = publish(gh, [current])

    assert result.updated == ["key4hep/k4geo#7"]
    assert len(gh.updated) == 1                      # the others stand untouched
    body = gh.updated[0][1]
    assert "+36.7%" in body and "88%" in body
    assert "`2026-07-01` → `2026-07-03`" in body


def test_a_standing_comment_is_left_alone_though_its_retained_state_is_redated():
    # The retained snapshots record the night they were last published, so the
    # state marker's bytes move every night even when nothing else does. The
    # digest is what decides, and it does not hash that heartbeat — otherwise a
    # standing regression would re-notify everyone watching the PR nightly.
    rows = [
        _verdict(metric="wall_time_s", onset="2026-07-05", pct=0.20),
        _verdict(metric="mean_time_s", onset="2026-07-05", pct=0.14),
    ]
    scores = {"wall_time_s": 91.0, "mean_time_s": 85.0}

    first_run = _FakeGitHub({7: []})
    assert publish(first_run, [_rendered(rows, scores, night="2026-07-05")]).created
    standing = first_run.created[0][1]

    tonight = _rendered(rows, scores, night="2026-07-06")
    gh = _FakeGitHub({7: [_mine(42, standing)]})
    result = publish(gh, [tonight])

    assert result.unchanged == ["key4hep/k4geo#7"]
    assert not gh.updated and not gh.created


def test_a_retained_rows_date_is_the_night_it_was_last_published():
    # The consequence of the test above, and why the snapshot field is called
    # "last reported" rather than "last confirmed": a night that reconfirms on
    # unchanged evidence writes nothing, so its snapshot never reaches the
    # comment. The date a retained row carries is therefore the last
    # *published* one. It is hidden state now rather than a column, but it
    # still decides which snapshot survives when lineages converge
    # (:func:`k4bench.blame.comment.state._merged_retained`), so it has to be right.
    # Hashing the report night to keep it current would re-notify everyone
    # watching the pull request every night, which is the worse trade.
    wall = _verdict(metric="wall_time_s", onset="2026-07-05", pct=0.20)
    mean = _verdict(metric="mean_time_s", onset="2026-07-05", pct=0.14)
    scores = {"wall_time_s": 91.0, "mean_time_s": 85.0}

    first = _FakeGitHub({7: []})
    assert publish(first, [_rendered([wall, mean], scores, night="2026-07-05")]).created
    standing = first.created[0][1]

    # 2026-07-06 reconfirms both on identical evidence and writes nothing.
    quiet = _FakeGitHub({7: [_mine(42, standing)]})
    assert publish(
        quiet, [_rendered([wall, mean], scores, night="2026-07-06")]
    ).unchanged
    assert not quiet.updated

    # 2026-07-07 drops mean_time_s to WATCH and moves the other row, so this
    # version is material and the retained snapshot renders.
    watching = dataclasses.replace(mean, severity=Severity.WATCH)
    moved = dataclasses.replace(wall, pct_change=0.31)
    gh = _FakeGitHub({7: [_mine(42, standing)]})

    assert publish(
        gh, [_rendered([moved, watching], scores, night="2026-07-07")]
    ).updated
    body = gh.updated[0][1]
    snapshot = next(
        row for row in _retained_rows_of(body) if row["metric"] == "mean_time_s"
    )

    assert snapshot["last_reported"] == "2026-07-05"  # last *published*
    assert snapshot["last_reported"] != "2026-07-06"  # not last confirmed


# ── Superseded claims: a step moved before the window it was claimed in ──────

_PR = ("key4hep/k4geo", 7)
_ROW = ("ALLEGRO_o1_v03", _PLAT, "single_e-_10GeV", "baseline", "wall_time_s", "")
_WINDOW = ("2026-07-01", "2026-07-04")


def _posted() -> str:
    """The comment on #7 attributing ``wall_time_s`` at 91% in the window
    2026-07-01 → 2026-07-04."""
    row = _verdict(metric="wall_time_s", onset="2026-07-04", pct=0.2)
    return _rendered([row], {"wall_time_s": 91.0}).render().body


def _moved(onset="2026-06-30", candidates=frozenset({("aidasoft/dd4hep", 1715)})):
    """Tonight places ``wall_time_s``'s step at *onset*, found among *candidates*."""
    return {_ROW: Placement(onset=onset, candidates=candidates)}


def _withdraw(body, tonight, *, suite="sim"):
    return superseded_body(
        body, pr=_PR, suite=suite, tonight=tonight, min_score=80,
        report_night="2026-07-06",
    )


def test_a_claim_is_superseded_only_by_an_earlier_onset_and_a_search_without_the_pr():
    complete = frozenset({("aidasoft/dd4hep", 1715)})
    assert moved_before(Placement("2026-07-01", complete), _WINDOW, _PR)  # at the base
    assert moved_before(Placement("2026-06-30", frozenset()), _WINDOW, _PR)
    # Inside the window: the claim stands. After it: a new step, not a move.
    assert not moved_before(Placement("2026-07-02", complete), _WINDOW, _PR)
    assert not moved_before(Placement("2026-07-05", complete), _WINDOW, _PR)
    # Incomplete discovery says nothing; listing the PR keeps it a candidate.
    assert not moved_before(Placement("2026-06-30", None), _WINDOW, _PR)
    assert not moved_before(
        Placement("2026-06-30", frozenset({("key4hep/k4geo", 7)})), _WINDOW, _PR,
    )
    # An open window has no base to be before; an unplaced onset, no date.
    assert not moved_before(Placement("2026-06-30", complete), (None, "2026-07-04"), _PR)
    assert not moved_before(Placement(None, complete), _WINDOW, _PR)
    assert not moved_before(None, _WINDOW, _PR)


def test_a_superseded_body_withdraws_the_claim_and_keeps_the_record():
    body = _posted()
    new = _withdraw(body, _moved())

    assert new.splitlines()[0] == body.splitlines()[0]
    assert "> **Withdrawn on 2026-07-06.** 1 regression this comment attributed " \
           "to this PR is now placed at or before release `2026-07-01`" in new
    assert "The rest of this comment is kept as it was posted, including its " \
           "score in the table." in new
    assert "> - `wall_time_s` on ALLEGRO_o1_v03 · e⁻ gun · 10 GeV · `baseline` · AlmaLinux 9 · GCC 14.2.0 (optimized) " \
           "— withdrawn 2026-07-06" in new
    assert new.index("> [!NOTE]") < new.index("### ")
    # The hidden state no longer carries the score, so no later version can
    # resurface it; the posted text stays as the record it is.
    assert state_mod._decoded_cumulative(new)[_ROW].likelihood is None
    assert all(
        row.state == "not_candidate" and row.likelihood is None
        for row in state_mod._decoded_retained(new)
    )
    assert state_mod._decoded_withdrawn(new) == {_ROW: "2026-07-06"}
    assert "91%" in new
    assert facts_digest_of(new) == facts_digest_of(body)
    # The same condition edits once.
    assert _withdraw(new, _moved()) is None


def test_a_reviewer_score_is_withdrawn_whatever_the_sidecar_said():
    # What the comment published is what is withdrawn: here a reviewer's 85
    # over a first-pass score the sidecar may have put anywhere.
    body = _posted()
    entries = state_mod._decoded_cumulative(body)
    entries[_ROW] = entries[_ROW]._replace(likelihood=85.0, source="reviewer")
    reviewed = "\n".join(
        state_mod._cumulative_marker(entries)
        if line.startswith(state_mod._CUMULATIVE_PREFIX) else line
        for line in body.splitlines()
    )
    new = _withdraw(reviewed, _moved())
    assert state_mod._decoded_cumulative(new)[_ROW].likelihood is None


def test_withdrawals_on_different_nights_add_up_in_one_note():
    rows = [
        _verdict(metric="wall_time_s", onset="2026-07-04", pct=0.2),
        _verdict(metric="mean_time_s", onset="2026-07-04", pct=0.2),
    ]
    body = _rendered(rows, {"wall_time_s": 91.0, "mean_time_s": 91.0}).render().body
    mean = (*_ROW[:4], "mean_time_s", "")
    elsewhere = frozenset({("aidasoft/dd4hep", 1715)})

    night_two = _withdraw(body, _moved())
    # Only the moved row is named, so a reader can tell which of the table's
    # scores no longer stands.
    assert "> - `wall_time_s` on ALLEGRO_o1_v03" in night_two
    assert "`mean_time_s` on" not in night_two

    both_moved = {**_moved(), mean: Placement("2026-06-30", elsewhere)}
    night_three = superseded_body(
        night_two, pr=_PR, suite="sim", tonight=both_moved, min_score=80,
        report_night="2026-07-07",
    )

    assert state_mod._decoded_withdrawn(night_three) == {
        _ROW: "2026-07-06", mean: "2026-07-07",
    }
    assert "> **Withdrawn between 2026-07-06 and 2026-07-07.** 2 regressions " \
           "this comment attributed to this PR are now placed" in night_three
    listed = [line for line in night_three.splitlines() if line.startswith("> - ")]
    assert listed == [
        "> - `wall_time_s` on ALLEGRO_o1_v03 · e⁻ gun · 10 GeV · `baseline` · AlmaLinux 9 · GCC 14.2.0 (optimized) — withdrawn 2026-07-06",
        "> - `mean_time_s` on ALLEGRO_o1_v03 · e⁻ gun · 10 GeV · `baseline` · AlmaLinux 9 · GCC 14.2.0 (optimized) — withdrawn 2026-07-07",
    ]
    assert night_three.count("> **Withdrawn") == 1
    assert night_three.count("> [!NOTE]") == night_two.count("> [!NOTE]")
    assert superseded_body(
        night_three, pr=_PR, suite="sim", tonight=both_moved, min_score=80,
        report_night="2026-07-08",
    ) is None


def test_a_claim_is_judged_at_the_threshold_it_was_published_under():
    # Posted at 91% under the 80% threshold the body records. Raising the
    # policy to 95% must not turn that published claim into a non-claim.
    body = _posted()
    assert state_mod._published_threshold(body) == 80
    new = superseded_body(
        body, pr=_PR, suite="sim", tonight=_moved(), min_score=95,
        report_night="2026-07-06",
    )
    assert new is not None
    assert state_mod._decoded_withdrawn(new) == {_ROW: "2026-07-06"}


def test_a_withdrawal_names_the_platform_even_when_only_one_is_withdrawn():
    # The same metric can stand on another platform in the same comment; the
    # note has to say which one no longer does.
    identity = (*_ROW[:1], "x86_64-el9-gcc16-opt", *_ROW[2:])
    block = withdrawal_block({identity: "2026-07-06"}, _WINDOW)
    assert "> - `wall_time_s` on ALLEGRO_o1_v03 · e⁻ gun · 10 GeV · `baseline` · " \
           "EL 9 · GCC 16 (optimized) — withdrawn 2026-07-06" in block


def test_the_threshold_marker_is_lossless():
    assert state_mod._published_threshold(state_mod._threshold_marker(72.25)) == 72.25
    assert state_mod._published_threshold(state_mod._threshold_marker(70)) == 70


def test_a_body_without_the_marker_states_its_threshold_in_its_text():
    # Comments posted before the marker existed — some under the 80% the
    # policy used until 2026-07-29 — name their threshold in the association
    # summary's header, which is read before tonight's policy is assumed.
    body = _posted()
    legacy = "\n".join(
        line for line in body.splitlines()
        if not line.startswith(state_mod._THRESHOLD_PREFIX)
    )
    assert "| Attribution ≥ 80% |" in legacy
    assert state_mod._published_threshold(legacy) == 80
    assert superseded_body(
        legacy, pr=_PR, suite="sim", tonight=_moved(), min_score=95,
        report_night="2026-07-06",
    ) is not None
    # The caption of the attributed-rows table says it too.
    caption_only = "\n".join(
        line for line in legacy.splitlines() if "| Attribution ≥" not in line
    )
    assert state_mod._published_threshold(caption_only) == 80
    # Stating none, the body is judged at tonight's threshold.
    silent = "\n".join(
        line for line in caption_only.splitlines()
        if "attributed to this PR at" not in line
    )
    assert state_mod._published_threshold(silent) is None
    assert superseded_body(
        silent, pr=_PR, suite="sim", tonight=_moved(), min_score=95,
        report_night="2026-07-06",
    ) is None


def test_a_long_withdrawal_list_names_ten_and_counts_the_rest():
    identities = {
        ("D", _PLAT, "s", f"no_{index:02d}", "m", ""): "2026-07-06" for index in range(13)
    }
    block = withdrawal_block(identities, _WINDOW)
    listed = [line for line in block if line.startswith("> - ")]
    assert len(listed) == 11 and listed[-1] == "> - …and 3 more"


def _supersede(gh, tonight, *, night="2026-07-06", targets=None, max_edits=10):
    return supersede(
        gh, targets or [_PR], suite="sim", tonight=tonight, min_score=80,
        report_night=night, max_edits=max_edits,
    )


def test_a_body_whose_claims_still_stand_is_left_alone():
    body = _posted()
    assert _withdraw(body, _moved(onset="2026-07-03")) is None      # inside
    assert _withdraw(body, _moved(onset="2026-07-08")) is None      # a later step
    assert _withdraw(body, _moved(candidates=None)) is None         # no conclusion
    assert _withdraw(body, _moved(candidates=frozenset({("key4hep/k4geo", 7)}))) is None
    assert _withdraw(body, {}) is None                              # resolved
    assert _withdraw(body, _moved(), suite="reco") is None          # another suite's


def test_supersede_edits_only_the_bots_own_comment_and_only_once():
    body = _posted()
    quoted = IssueComment(1, body, author="someone-else")
    gh = _FakeGitHub({7: [quoted, _mine(2, body)]})
    result = _supersede(gh, _moved())
    assert result.superseded == ["key4hep/k4geo#7"]
    assert [comment_id for comment_id, _ in gh.updated] == [2]

    settled = _FakeGitHub({7: [_mine(2, gh.updated[0][1])]})
    again = _supersede(settled, _moved(), night="2026-07-07")
    assert not settled.updated and not again.superseded and not again.failed


def test_more_withdrawals_than_the_cap_write_none():
    body = _posted()
    gh = _FakeGitHub({7: [_mine(2, body)], 8: [_mine(3, body.replace("#7", "#8"))]})
    targets = [("key4hep/k4geo", 7), ("key4hep/k4geo", 8)]
    tonight = _moved()
    result = supersede(
        gh, targets, suite="sim", tonight=tonight, min_score=80,
        report_night="2026-07-06", max_edits=1,
    )
    assert not gh.updated and not result.superseded
    assert result.failed


def test_a_failed_withdrawal_is_made_on_a_later_night():
    body = _posted()
    failing = _FakeGitHub({7: [_mine(2, body)]}, write_fails=True)
    assert _supersede(failing, _moved()).failed == ["key4hep/k4geo#7"]
    # Nothing about the claim changed, so the next night finds it again.
    retry = _FakeGitHub({7: [_mine(2, body)]})
    assert _supersede(retry, _moved(), night="2026-07-07").superseded == ["key4hep/k4geo#7"]
    assert state_mod._decoded_withdrawn(retry.updated[0][1]) == {_ROW: "2026-07-07"}


def test_supersede_fails_closed_without_a_login_and_a_dry_run_reads_nothing():
    gh = _FakeGitHub({7: [_mine(2, _posted())]}, login=None)
    result = _supersede(gh, _moved())
    assert result.failed == ["key4hep/k4geo#7"] and not gh.reads and not gh.updated

    dry = _FakeGitHub({7: [_mine(2, _posted())]})
    planned = supersede(
        dry, [_PR], suite="sim", tonight=_moved(), min_score=80,
        report_night="2026-07-06", max_edits=10, dry_run=True,
    )
    assert planned.planned == ["key4hep/k4geo#7"]
    assert not dry.reads and not dry.logins and not dry.updated


def test_the_threads_to_check_come_from_recent_attributions_whatever_their_score():
    policy = CommentPolicy.from_config({"repos": {"sim": ["key4hep/k4geo"]}}, "sim")
    before_move = _night(
        [_verdict(metric="wall_time_s", onset="2026-07-04", pct=0.2)],
        {"wall_time_s": 91.0},
    )[1]
    assert supersede_targets([before_move], _moved(), policy.targets) == [_PR]
    assert supersede_targets([before_move], _moved(onset="2026-07-03"), policy.targets) == []
    # A sidecar that scored the PR below the threshold still names its thread:
    # the comment may stand on a score published on an earlier night.
    weak = _night(
        [_verdict(metric="wall_time_s", onset="2026-07-04", pct=0.2)],
        {"wall_time_s": 40.0},
    )[1]
    assert supersede_targets([weak], _moved(), policy.targets) == [_PR]
    # A newer sidecar that already shows the move does not hide the older one,
    # which is what lets a failed night be caught up on the next.
    moved_already = _night(
        [_verdict(metric="wall_time_s", onset="2026-06-30", pct=0.2, base="2026-06-29")],
        {"wall_time_s": 91.0}, number=8,
    )[1]
    assert supersede_targets(
        [moved_already, before_move], _moved(), policy.targets,
    ) == [_PR]
    # Only repositories the bot may write to are read at all.
    closed = CommentPolicy.from_config({"repos": {"sim": ["aidasoft/dd4hep"]}}, "sim")
    assert supersede_targets([before_move], _moved(), closed.targets) == []


def test_tonights_placements_carry_the_candidate_search():
    report, blame = _night(
        [_verdict(metric="wall_time_s", onset="2026-06-30", pct=0.2, base="2026-06-29")],
        {"wall_time_s": 91.0}, number=8,
    )
    placed = placements(report, blame)
    assert placed[_ROW] == Placement("2026-06-30", frozenset({("key4hep/k4geo", 8)}))
    assert moved_before(placed[_ROW], _WINDOW, _PR)


def _load_comment_cli():
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[2] / ".github" / "scripts"
    spec = importlib.util.spec_from_file_location(
        "blame_comment_cli", scripts / "blame_comment.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_recipe_appears_only_once_complete(monkeypatch):
    from types import SimpleNamespace

    import k4bench.blame.reproduce as reproduce

    cli = _load_comment_cli()
    monkeypatch.setattr(reproduce, "render_text", lambda facts: "recipe")
    monkeypatch.setattr(reproduce, "artifact_name", lambda facts: "recipe.txt")
    commands = []
    monkeypatch.setattr(cli, "_run", lambda command: commands.append(command) or True)
    publish = cli.reproducer_publisher(
        eos_dir="root://eos.example//eos/reproducers/sim", data_url="https://data.example",
        suite="sim", dry_run=False,
    )
    assert publish(SimpleNamespace(label="row")).endswith("/reproducers/sim/recipe.txt")
    assert commands[-1][0] == "xrdcp"
    assert commands[-1][-1] == "root://eos.example//eos/reproducers/sim/recipe.txt?eos.atomic=1"


def test_the_cli_checks_the_threads_the_previous_report_attributed(monkeypatch, capsys):
    import argparse

    import k4bench.remote as remote

    cli = _load_comment_cli()
    before_move = _night(
        [_verdict(metric="wall_time_s", onset="2026-07-04", pct=0.2)],
        {"wall_time_s": 91.0}, night="2026-07-05",
    )[1]
    tonight = _night(
        [_verdict(metric="wall_time_s", onset="2026-06-30", pct=0.2, base="2026-06-29")],
        {"wall_time_s": 91.0}, night="2026-07-06", number=8,
    )
    fetched = []
    earlier = [f"2026-06-{day:02d}" for day in range(30, 20, -1)]
    monkeypatch.setattr(
        remote, "list_report_dates",
        lambda url, suite: ["2026-07-06", "2026-07-05", *earlier],
    )

    def blame_for(url, suite, date):
        fetched.append(date)
        return before_move.to_json() if date == "2026-07-05" else None

    monkeypatch.setattr(remote, "fetch_blame", blame_for)
    policy = CommentPolicy.from_config({"repos": {"sim": ["key4hep/k4geo"]}}, "sim")
    args = argparse.Namespace(data_url="https://data.example", token=None)

    status = cli.supersede_moved_claims(args, *tonight, policy, dry_run=True)

    assert status == 0
    # The sidecars of the nights before tonight's, never tonight's own, bounded.
    assert fetched == ["2026-07-05", *earlier[:6]]
    assert "superseded claims for 2026-07-06: 1 comment(s) planned" in capsys.readouterr().out


def test_an_unreadable_sidecar_costs_only_its_own_night(monkeypatch, capsys):
    import argparse

    import k4bench.remote as remote

    cli = _load_comment_cli()
    before_move = _night(
        [_verdict(metric="wall_time_s", onset="2026-07-04", pct=0.2)],
        {"wall_time_s": 91.0}, night="2026-07-05",
    )[1]
    tonight = _night(
        [_verdict(metric="wall_time_s", onset="2026-06-30", pct=0.2, base="2026-06-29")],
        {"wall_time_s": 91.0}, night="2026-07-07", number=8,
    )
    sidecars = {"2026-07-06": {"entries": [{}]}, "2026-07-05": before_move.to_json()}
    monkeypatch.setattr(remote, "list_report_dates", lambda url, suite: list(sidecars))
    monkeypatch.setattr(remote, "fetch_blame", lambda url, suite, date: sidecars[date])
    policy = CommentPolicy.from_config({"repos": {"sim": ["key4hep/k4geo"]}}, "sim")
    args = argparse.Namespace(data_url="https://data.example", token=None)

    assert cli.supersede_moved_claims(args, *tonight, policy, dry_run=True) == 0
    assert "superseded claims for 2026-07-07: 1 comment(s) planned" in capsys.readouterr().out
