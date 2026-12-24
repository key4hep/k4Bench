"""Unit tests for :mod:`k4bench.blame.rank` — the LLM candidate ranker.

Every test mocks the HTTP layer: no live model call is ever made. The contract
under test is the one the builder and the UI depend on — score each PR
independently, never surface a PR the request didn't contain, and turn *any*
failure (bad JSON, HTTP error, timeout) into ``{}`` so candidates stay unranked
rather than the pipeline breaking.

What this ranker asks and how it reads the answer is here; the HTTP transport
underneath it belongs to :mod:`k4bench.blame.llm` and is tested in
``test_blame_llm.py``, once for both model stages.
"""

from __future__ import annotations

import dataclasses
import random

from types import SimpleNamespace

import pytest
import requests

from k4bench.blame import prompt as prompt_mod
from k4bench.blame import rank as rank_mod
from k4bench.blame.llm import ChatClient
from k4bench.labels import pretty_sample
from k4bench.blame.evidence import HistoryPoint, MetricHistory, ScopeOutcome
from k4bench.layout import RECO, SIM
from k4bench.regression.models import ComponentDelta, RegionDelta
from k4bench.blame.prompt import (
    ASSESSMENT_RULE,
    NOISE_RULE,
    SCORE_BAND_RULE,
    UNTRUSTED_EVIDENCE_RULE,
)
from k4bench.blame.rank import (
    MetricStep,
    OpenAICompatRanker,
    RankCandidate,
    RankRequest,
    Ranking,
    StepAssessment,
    _build_user_prompt,
    ranker_from_env,
)


# ── Fakes ─────────────────────────────────────────────────────────────────────

class _FakeResp:
    def __init__(self, body, status=200, headers=None):
        self._body = body
        self.status_code = status
        self.headers = headers or {}

    def __bool__(self):
        return self.status_code < 400  # mirror requests.Response truthiness

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._body


class _FakeSession:
    """Serves one queued action per ``post`` — a :class:`_FakeResp` to return or
    an ``Exception`` to raise — so a test can script a retry."""

    def __init__(self, actions):
        self._actions = list(actions)
        self.calls: list[SimpleNamespace] = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append(SimpleNamespace(url=url, json=json, headers=headers))
        action = self._actions.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


def _completion(content: str, *, finish_reason: str = "stop") -> _FakeResp:
    """A chat-completions response whose assistant message is *content*."""
    return _FakeResp({
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}]
    })


def _ranker(actions, **kwargs) -> OpenAICompatRanker:
    """A ranker over a scripted transport — the seam every test drives it through."""
    kwargs.setdefault("sleep_fn", lambda _seconds: None)
    return OpenAICompatRanker(client=ChatClient(
        url="https://llm.example/api/v1", model="some/model",
        api_key="secret", session=_FakeSession(actions), **kwargs,
    ))


def _calls(ranker: OpenAICompatRanker) -> list:
    return ranker.client.session.calls


def _request(candidates=None, metrics=None, detector="IDEA_o1_v03",
             sample="single_mu-", suite=SIM) -> RankRequest:
    if candidates is None:
        candidates = (
            RankCandidate(repo="key4hep/k4geo", number=10, title="Lower the step limit",
                          files=("FCCee/ALLEGRO/a.xml",), patch="@@\n+ more steps here"),
            RankCandidate(repo="AIDASoft/DD4hep", number=20, title="Refactor the field",
                          files=("core/field.cpp",), patch="@@\n- old code"),
        )
    if metrics is None:
        metrics = (
            MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                       pct_change=0.2, label="baseline"),
        )
    return RankRequest(
        metrics=metrics,
        detector=detector, platform="x86_64-almalinux9-gcc14.2.0-opt",
        sample=sample,
        base_release="2026-07-03", onset_release="2026-07-04",
        candidates=candidates,
        suite=suite,
    )


def _rankings_json(*rows: dict) -> str:
    import json
    return json.dumps({"rankings": list(rows)})


# ── Prompt assembly ───────────────────────────────────────────────────────────

def test_prompt_carries_the_regression_and_every_candidate():
    prompt = _build_user_prompt(_request())
    # What moved, which way, and the window.
    assert "wall_time_s" in prompt
    assert "up +20.0%" in prompt
    assert "IDEA_o1_v03" in prompt
    assert "2026-07-03 → 2026-07-04" in prompt
    # Each package heading, each PR, and its actual diff — not just paths.
    assert "## key4hep/k4geo" in prompt and "## AIDASoft/DD4hep" in prompt
    assert "#10 — Lower the step limit" in prompt
    assert "FCCee/ALLEGRO/a.xml" in prompt
    assert "+ more steps here" in prompt
    # The response shape it must answer in.
    assert '"rankings"' in prompt


def test_prompt_states_the_full_run_context():
    # One shared library can regress several detectors in the same window, each
    # ranked in its own call: the run the reason must be about — detector,
    # sample and the decomposed build platform — is spelled out, not left to a
    # raw slug the model can under-weight against a large diff.
    prompt = _build_user_prompt(_request(sample="p8_ee_Zbb_ecm91"))
    assert "- Detector: IDEA_o1_v03" in prompt
    assert "p8_ee_Zbb_ecm91" in prompt                     # raw identity
    assert "Pythia8: e⁺e⁻ → Z → bb (91 GeV)" in prompt     # what is simulated
    assert "x86_64-almalinux9-gcc14.2.0-opt" in prompt     # raw slug
    for part in ("x86_64", "AlmaLinux 9", "GCC 14.2.0", "optimized"):
        assert part in prompt                              # decomposed build
    assert "- Release window: 2026-07-03 → 2026-07-04" in prompt


def test_prompt_asks_the_plausibility_question_about_this_run():
    # The instruction is a question about *this* run, not a list of
    # prohibitions: the context is what steers the answer. It is asked again
    # after the candidates, naming this run's identifiers, so it is the last
    # thing read before the model answers.
    prompt = _build_user_prompt(_request(sample="p8_ee_Zbb_ecm91"))
    question = prompt.rsplit("\n\n", 1)[-1]
    assert "what its diff changes that the IDEA_o1_v03 run" in question
    assert "p8_ee_Zbb_ecm91" in question
    # The movement is judged first, then each candidate's mechanism against it.
    assert question.index("step_assessment") < question.index("for each pull")


def test_prompt_allows_a_shared_infrastructure_answer():
    # Not every regression has a detector- or sample-specific mechanism: a
    # framework, allocation or build-flag change moves the metrics without one.
    # Demanding a context-specific story would make the model invent it.
    prompt = _build_user_prompt(_request())
    assert "shared infrastructure" in rank_mod._SYSTEM_PROMPTS[SIM]
    assert "shared code the run goes through" in prompt


def test_prompt_carries_no_context_from_another_detectors_request():
    # Two windows differing only in detector: neither prompt may carry any
    # identifier derived from the other request.
    idea = _request(detector="IDEA_o2_v01", sample="p8_ee_Zbb_ecm91")
    allegro = _request(detector="ALLEGRO_o1_v03", sample="single_mu-")
    idea_prompt = _build_user_prompt(idea)
    allegro_prompt = _build_user_prompt(allegro)
    for prompt, mine, theirs in (
        (idea_prompt, idea, allegro), (allegro_prompt, allegro, idea),
    ):
        # Every identifier of this run is present…
        assert mine.detector in prompt and mine.sample in prompt
        # …and every identifier unique to the other run is absent, including
        # the readable sample label derived from it.
        assert theirs.detector not in prompt
        assert theirs.sample not in prompt
        assert pretty_sample(theirs.sample) not in prompt


def test_prompt_preserves_every_metric_and_candidate_exactly_once():
    # The context block is assembled, not filtered: nothing may be dropped,
    # duplicated or reordered on the way into the prompt.
    metrics = (
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.2, label="baseline"),
        MetricStep(metric="peak_rss_mb", metric_family="memory", direction="UP",
                   pct_change=0.15, label="baseline"),
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.35, label="no_HCAL"),
    )
    request = _request(metrics=metrics)
    prompt = _build_user_prompt(request)
    bullets = [ln for ln in prompt.splitlines() if ln.startswith("  - ")]
    assert bullets == [
        "  - wall_time_s (baseline) up +20.0%",
        "  - peak_rss_mb (baseline) up +15.0%",
        "  - wall_time_s (no_HCAL) up +35.0%",
    ]
    numbers = [int(ln.split("#")[1].split(" ")[0])
               for ln in prompt.splitlines() if ln.startswith("- #")]
    assert numbers == [c.number for c in request.candidates]


def test_unrecognized_sample_and_platform_degrade_to_the_raw_names():
    request = RankRequest(
        metrics=(MetricStep(metric="wall_time_s", metric_family="time",
                            direction="UP", pct_change=0.2, label="baseline"),),
        detector="IDEA_o1_v03", platform="some-future-triplet",
        sample="whatever_v2", base_release=None, onset_release="2026-07-04",
        candidates=(RankCandidate(repo="key4hep/k4geo", number=1, title="t"),),
    )
    prompt = _build_user_prompt(request)
    assert "- Sample: whatever_v2\n" in prompt
    assert "- Platform: some-future-triplet\n" in prompt
    assert "- Release window: 2026-07-04" in prompt


def test_system_message_travels_with_every_call():
    ranker = _ranker([_completion(_rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 1, "reason": "x"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 1, "reason": "y"},
    ))])
    ranker.rank(_request())
    messages = _calls(ranker)[0].json["messages"]
    assert messages[0] == {"role": "system", "content": rank_mod._SYSTEM_PROMPTS[SIM]}
    assert "- Detector: IDEA_o1_v03" in messages[1]["content"]


def test_prompt_direction_and_subdetector_render():
    down = _build_user_prompt(_request(
        candidates=(RankCandidate(repo="key4hep/k4geo", number=1, title="t"),),
        metrics=(MetricStep(metric="wall_time_s", metric_family="time",
                             direction="DOWN", pct_change=-0.05, label="baseline",
                             sub_detector="VertexBarrel"),),
    ))
    assert "down -5.0%" in down
    assert "wall_time_s (baseline) [VertexBarrel]" in down


def test_prompt_carries_every_metric_sharing_the_window():
    # Two metrics stepped across the same release boundary — the model must see
    # both, not just one arbitrary metric standing in for the window.
    prompt = _build_user_prompt(_request(metrics=(
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.2, label="baseline"),
        MetricStep(metric="peak_rss_mb", metric_family="memory", direction="UP",
                   pct_change=0.15, label="baseline"),
    )))
    assert "wall_time_s" in prompt and "up +20.0%" in prompt
    assert "peak_rss_mb" in prompt and "up +15.0%" in prompt


def test_prompt_carries_every_labels_metrics_in_one_shared_block():
    # A detector-removal sweep's baseline and no_<detector> runs are
    # different benchmark configs sharing one run group and window — both
    # must reach the model, each tagged with its own label, in the *same*
    # prompt (not a separate call per label).
    prompt = _build_user_prompt(_request(metrics=(
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.2, label="baseline"),
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.35, label="no_HCAL_Barrel"),
    )))
    assert "wall_time_s (baseline) up +20.0%" in prompt
    assert "wall_time_s (no_HCAL_Barrel) up +35.0%" in prompt


def test_diff_budget_is_shared_fairly_not_first_come_first_served(monkeypatch):
    # Under budget pressure a candidate's position must not decide whether its
    # diff survives: the small diff stays whole, the two large ones shrink
    # evenly — including the *first* one, which a sequential budget would have
    # let swallow everything.
    monkeypatch.setattr(rank_mod, "_MAX_PROMPT_CHARS", 100)
    candidates = (
        RankCandidate(repo="key4hep/k4geo", number=1, title="big1", patch="~" * 300),
        RankCandidate(repo="key4hep/k4geo", number=2, title="small", patch="=" * 30),
        RankCandidate(repo="key4hep/k4geo", number=3, title="big2", patch="^" * 300),
    )
    prompt = _build_user_prompt(_request(candidates=candidates))
    assert "=" * 30 in prompt                    # the small diff is whole
    assert prompt.count("~") == prompt.count("^")  # the big ones shrink evenly
    assert 0 < prompt.count("~") < 300


def test_allocate_diff_budget_waterfills():
    assert prompt_mod.allocate_diff_budget([30, 300, 300], 100) == [30, 35, 35]
    assert prompt_mod.allocate_diff_budget([10, 20], 100) == [10, 20]  # all fits
    assert prompt_mod.allocate_diff_budget([], 100) == []
    assert prompt_mod.allocate_diff_budget([50, 50], 0) == [0, 0]


def test_the_favoured_budget_keeps_the_waterfills_guarantees():
    rng = random.Random(20260925)
    sizes = [0, 1, 50, 2000, 7999, 8000, 8001, 12014, 30000]
    for _ in range(5000):
        count = rng.randint(0, 25)
        needs = [rng.choice(sizes) for _ in range(count)]
        favoured = [rng.random() < 0.25 for _ in range(count)]
        total = rng.choice([0, 7, 1000, 20000, 45000])
        got = prompt_mod.allocate_favoured_diff_budget(needs, favoured, total)
        even = prompt_mod.allocate_diff_budget(needs, total)
        assert sum(got) <= total
        assert all(0 <= share <= need for share, need in zip(got, needs))
        # Favouring only ever costs the others: their clip stays a prefix of
        # the one they would have had.
        assert all(g <= e for g, e, f in zip(got, even, favoured) if not f)
        if not any(favoured):
            assert got == even
        if sum(needs) <= total:
            assert got == needs


def test_many_favoured_candidates_share_half_the_budget_first():
    # Four favoured asking 8000 each split the 22500 pool (5625 each), and then
    # share the other half evenly with seventeen others (1071 each).
    needs = [12014] * 4 + [12000] * 17
    got = prompt_mod.allocate_favoured_diff_budget(needs, [True] * 4 + [False] * 17, 45000)
    assert got == [5625 + 1071] * 4 + [1071] * 17


def test_one_favoured_candidate_gets_its_request_before_the_even_share():
    needs = [12014] + [12000] * 20
    got = prompt_mod.allocate_favoured_diff_budget(needs, [True] + [False] * 20, 45000)
    assert got[0] == prompt_mod.FAVOURED_DIFF_REQUEST + got[1]
    assert set(got[1:]) == {(45000 - prompt_mod.FAVOURED_DIFF_REQUEST) // 21}


def test_a_candidate_in_the_runs_own_compact_directory_is_served_first(monkeypatch):
    monkeypatch.setattr(rank_mod, "_MAX_PROMPT_CHARS", 2000)
    monkeypatch.setattr(prompt_mod, "FAVOURED_DIFF_REQUEST", 800)
    own = "FCCee/ALLEGRO/compact/ALLEGRO_o2_v01/"
    request = dataclasses.replace(
        _request(candidates=(
            RankCandidate(repo="key4hep/k4geo", number=1, title="other",
                          files=("src/a.cpp",), patch="~" * 3000),
            RankCandidate(repo="key4hep/k4geo", number=2, title="own",
                          files=(own + "DectDimensions.xml",), patch="^" * 3000),
            RankCandidate(repo="key4hep/k4geo", number=3, title="sibling",
                          files=("FCCee/IDEA/compact/IDEA_o2_v01_CI/x.xml",),
                          patch="=" * 3000),
        )),
        geometry_tree=own + "ALLEGRO_o2_v01.xml",
    )
    prompt = _build_user_prompt(request)
    # 800 first, then a third of the remaining 1200 each.
    assert prompt.count("^") == 800 + 400
    assert prompt.count("~") == prompt.count("=") == 400


# ── Parsing a good response ───────────────────────────────────────────────────

def test_parses_a_good_response_scoring_each_pr_independently():
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 80, "reason": "raises step count"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 15, "reason": "unrelated cleanup"},
    )
    result = _ranker([_completion(body)]).rank(_request()).rankings
    assert result[("key4hep/k4geo", 10)] == Ranking(80.0, "raises step count")
    assert result[("AIDASoft/DD4hep", 20)] == Ranking(15.0, "unrelated cleanup")


def test_output_budget_scales_for_wide_candidate_windows():
    candidates = tuple(
        RankCandidate(repo="key4hep/k4geo", number=n, title=f"PR {n}")
        for n in range(1, 6)
    )
    ranker = _ranker([_completion(_rankings_json(*(
        {"repo": c.repo, "pr": c.number, "likelihood": 1, "reason": "x"}
        for c in candidates
    )))])
    ranker.rank(_request(candidates=candidates))
    assert _calls(ranker)[0].json["max_tokens"] == 4096


def test_parses_json_wrapped_in_code_fences():
    body = "```json\n" + _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 50, "reason": "maybe"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"},
    ) + "\n```"
    result = _ranker([_completion(body)]).rank(_request()).rankings
    assert result[("key4hep/k4geo", 10)].score == 50.0


def test_parses_json_embedded_in_prose():
    body = "Sure! Here is my assessment: " + _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 42, "reason": "plausible"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"},
    ) + " Hope this helps."
    result = _ranker([_completion(body)]).rank(_request()).rankings
    assert result[("key4hep/k4geo", 10)].score == 42.0


# ── Guardrails ────────────────────────────────────────────────────────────────

def test_invented_pr_is_dropped():
    # The model returns a PR that was never in the request → it must not appear.
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 70, "reason": "real"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"},
        {"repo": "key4hep/ghost", "pr": 999, "likelihood": 99, "reason": "hallucinated"},
    )
    result = _ranker([_completion(body)]).rank(_request()).rankings
    assert set(result) == {("key4hep/k4geo", 10), ("AIDASoft/DD4hep", 20)}
    assert ("key4hep/ghost", 999) not in result


def test_scores_are_clamped_to_0_100():
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 150, "reason": "over"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": -5, "reason": "under"},
    )
    result = _ranker([_completion(body)]).rank(_request()).rankings
    assert result[("key4hep/k4geo", 10)].score == 100.0
    assert result[("AIDASoft/DD4hep", 20)].score == 0.0


def test_description_is_collapsed_to_one_line():
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 60,
         "reason": "line one\nline two\t  with   spaces"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"},
    )
    result = _ranker([_completion(body)]).rank(_request()).rankings
    assert result[("key4hep/k4geo", 10)].description == "line one line two with spaces"


def test_non_numeric_likelihood_rejects_the_row():
    # "very high" must not be published as 0% — that would invert the model's
    # meaning. The row is rejected; the candidate stays unranked (and coverage
    # then blocks publication rather than shipping a made-up zero).
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": "very high", "reason": "x"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"},
    )
    result = _ranker([
        _completion(body) for _ in range(rank_mod._MAX_RESPONSE_ATTEMPTS)
    ]).rank(_request()).rankings
    assert ("key4hep/k4geo", 10) not in result
    assert result[("AIDASoft/DD4hep", 20)].score == 5.0


def test_empty_reason_rejects_the_row_and_is_recovered_by_the_retry():
    # A bare score without a reason violates the contract and would die at the
    # coverage gate anyway — rejecting it here makes the candidate "missing",
    # so the follow-up attempt can recover the sidecar instead of losing it.
    first = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 70, "reason": ""},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"},
    )
    second = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 70, "reason": "explains it"},
    )
    ranker = _ranker([_completion(first), _completion(second)])
    result = ranker.rank(_request()).rankings
    assert result[("key4hep/k4geo", 10)] == Ranking(70.0, "explains it")
    assert result[("AIDASoft/DD4hep", 20)].score == 5.0
    assert len(_calls(ranker)) == 2


def test_missing_and_non_finite_likelihoods_reject_the_row():
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "reason": "no likelihood at all"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": float("nan"), "reason": "nan"},
    )
    result = _ranker([
        _completion(body) for _ in range(rank_mod._MAX_RESPONSE_ATTEMPTS)
    ]).rank(_request()).rankings
    assert result == {}


# ── Failure modes all collapse to {} ─────────────────────────────────────────

def test_malformed_json_yields_empty_and_warns(caplog):
    result = _ranker([
        _completion("I cannot help with that.")
        for _ in range(rank_mod._MAX_RESPONSE_ATTEMPTS)
    ]).rank(_request()).rankings
    assert result == {}
    assert "no usable ranking (0/2 candidates" in caplog.text
    assert "response prefix='I cannot help with that.'" in caplog.text


def test_missing_rankings_key_yields_empty():
    result = _ranker([
        _completion('{"something_else": 1}')
        for _ in range(rank_mod._MAX_RESPONSE_ATTEMPTS)
    ]).rank(_request()).rankings
    assert result == {}


def test_partial_response_is_completed_by_one_followup_call():
    first = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 70, "reason": "high"}
    )
    second = _rankings_json(
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"}
    )
    ranker = _ranker([_completion(first), _completion(second)])
    result = ranker.rank(_request()).rankings
    assert set(result) == {("key4hep/k4geo", 10), ("AIDASoft/DD4hep", 20)}
    assert len(_calls(ranker)) == 2


def test_partial_response_gets_the_full_context_retry_budget():
    first = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 70, "reason": "high"}
    )
    final = _rankings_json(
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "low"}
    )
    ranker = _ranker([
        *[
            _completion(first)
            for _ in range(rank_mod._MAX_RESPONSE_ATTEMPTS - 1)
        ],
        _completion(final),
    ])
    result = ranker.rank(_request()).rankings

    assert set(result) == {("key4hep/k4geo", 10), ("AIDASoft/DD4hep", 20)}
    assert len(_calls(ranker)) == rank_mod._MAX_RESPONSE_ATTEMPTS
    prompts = [call.json["messages"][1]["content"] for call in _calls(ranker)]
    assert len(set(prompts)) == 1


def test_http_error_yields_empty_after_retry():
    ranker = _ranker([_FakeResp({}, status=500) for _ in range(4)])
    assert ranker.rank(_request()).rankings == {}
    assert len(_calls(ranker)) == 4


def test_timeout_yields_empty():
    ranker = _ranker([requests.Timeout("slow") for _ in range(4)])
    assert ranker.rank(_request()).rankings == {}


def test_no_candidates_short_circuits_without_calling_the_model():
    ranker = _ranker([])  # no queued action; a post() would IndexError
    assert ranker.rank(_request(candidates=())).rankings == {}
    assert _calls(ranker) == []


# ── ranker_from_env ───────────────────────────────────────────────────────────
# How ``K4BENCH_LLM_*`` is *read* belongs to the shared client and is covered in
# ``test_blame_llm.py``; what matters here is only that ranking stays off until
# an endpoint and a model are both configured.

def test_ranker_from_env_none_when_unset(monkeypatch):
    for var in ("K4BENCH_LLM_URL", "K4BENCH_LLM_MODEL", "K4BENCH_LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert ranker_from_env() is None


def test_ranker_from_env_none_when_only_url_set(monkeypatch):
    monkeypatch.setenv("K4BENCH_LLM_URL", "https://llm.example/api/v1")
    monkeypatch.delenv("K4BENCH_LLM_MODEL", raising=False)
    assert ranker_from_env() is None


def test_ranker_from_env_builds_ranker_when_configured(monkeypatch):
    monkeypatch.setenv("K4BENCH_LLM_URL", "https://llm.example/api/v1")
    monkeypatch.setenv("K4BENCH_LLM_MODEL", "some/model")
    monkeypatch.setenv("K4BENCH_LLM_API_KEY", "k")
    ranker = ranker_from_env()
    assert isinstance(ranker, OpenAICompatRanker)
    assert ranker.client.url == "https://llm.example/api/v1"
    assert ranker.client.model == "some/model"
    assert ranker.client.api_key == "k"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# ── The step assessment ───────────────────────────────────────────────────────
#
# The field exists so a model handed one number and a list of pull requests can
# say "nothing here caused this" instead of only being able to express it by
# scoring everybody low — which reads downstream exactly like "I looked and
# found nothing", and loses the conclusion a human most needs.

def _assessed_json(verdict, *, reason="the series does this on its own", rows=None):
    import json
    rows = rows or [
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 5, "reason": "unrelated"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "unrelated"},
    ]
    return json.dumps({
        "step_assessment": {"verdict": verdict, "reason": reason},
        "rankings": rows,
    })


def test_a_noise_verdict_is_carried_back_with_its_reason():
    result = _ranker([_completion(_assessed_json("likely_noise"))]).rank(_request())
    assert result.assessment.verdict == "likely_noise"
    assert result.assessment.likely_noise is True
    assert result.assessment.reason == "the series does this on its own"
    # The candidates are still scored: the assessment qualifies the ranking, it
    # does not replace it.
    assert len(result.rankings) == 2


def test_a_reply_with_no_assessment_is_unassessed_never_a_real_change():
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 80, "reason": "x"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "y"},
    )
    assert _ranker([_completion(body)]).rank(_request()).assessment is None


def test_a_verdict_nobody_defined_is_dropped_rather_than_surfaced():
    result = _ranker([
        _completion(_assessed_json("probably_fine")),
    ]).rank(_request())
    assert result.assessment is None
    assert len(result.rankings) == 2  # the rankings themselves still stand


def test_a_bare_verdict_string_is_accepted():
    import json
    body = json.dumps({
        "step_assessment": "likely_noise",
        "rankings": [
            {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 5, "reason": "a"},
            {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "b"},
        ],
    })
    result = _ranker([_completion(body)]).rank(_request())
    assert result.assessment == StepAssessment("likely_noise", "")


def test_the_first_reading_of_the_step_survives_a_completing_retry():
    # The retry exists to fill in rows the reply ran out of room for. The
    # assessment judges the window, so re-reading it from a prompt asking for
    # something else would overwrite a considered answer with an incidental one.
    first = _assessed_json("likely_noise", rows=[
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 5, "reason": "a"},
    ])
    second = _assessed_json("real_change", rows=[
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "b"},
    ])
    result = _ranker([_completion(first), _completion(second)]).rank(_request())
    assert result.assessment.verdict == "likely_noise"
    assert len(result.rankings) == 2


def test_counter_evidence_is_kept_when_given_and_optional_when_not():
    body = _rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 60, "reason": "touches HCAL",
         "against": "no_HCAL moved too"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 5, "reason": "unrelated"},
    )
    result = _ranker([_completion(body)]).rank(_request()).rankings
    assert result[("key4hep/k4geo", 10)].against == "no_HCAL moved too"
    # A judgement is never rejected for lacking it: that would trade a real
    # ranking for a stylistic one and leave the candidate reading as unjudged.
    assert result[("AIDASoft/DD4hep", 20)].against == ""


# ── History and controls in the prompt ────────────────────────────────────────

def _history() -> MetricHistory:
    return MetricHistory(
        points=(
            HistoryPoint("2026-07-01", 12.0, 1, 1, "OK", "NONE", (), 2),
            HistoryPoint("2026-07-03", 12.1, 1, 1, "OK", "NONE", (), 0),
            HistoryPoint("2026-07-04", 14.5, 1, 1, "CONFIRMED", "UP", (), 3),
        ),
        baseline_median=12.0, baseline_mad=0.06,
        base_release="2026-07-03", onset_release="2026-07-04",
    )


def test_the_prompt_shows_the_measurement_not_only_the_percentage():
    prompt = rank_mod._build_user_prompt(_request(metrics=(
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.2, label="baseline",
                   value=14.5, baseline_median=12.0, z_score=41.6),
    )))
    assert "14.5 vs 12 baseline, z=41.6" in prompt


def test_the_prompt_carries_the_metrics_history():
    prompt = rank_mod._build_user_prompt(_request(metrics=(
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.2, label="baseline", history=_history()),
    )))
    assert "Recent history of this metric" in prompt
    assert "stack unchanged" in prompt
    assert "normal spread is ±0.5%" in prompt


def test_history_blocks_are_capped_and_the_remainder_is_counted():
    metrics = tuple(
        MetricStep(metric=f"metric_{i}", metric_family="time", direction="UP",
                   pct_change=0.2 - i / 1000, label="baseline", history=_history())
        for i in range(rank_mod._MAX_HISTORY_BLOCKS + 3)
    )
    prompt = rank_mod._build_user_prompt(_request(metrics=metrics))
    assert prompt.count("Recent history of this metric") == rank_mod._MAX_HISTORY_BLOCKS
    assert "3 further metric(s) stepped in this window" in prompt


def test_the_prompt_carries_the_configurations_that_stayed_flat():
    request = dataclasses.replace(_request(), outcomes=(
        ScopeOutcome(detector="ALLEGRO_o1_v03",
                     platform="x86_64-almalinux9-gcc14.2.0-opt",
                     sample="single_mu-", label="no_HCAL", status="clean"),
    ))
    prompt = rank_mod._build_user_prompt(request)
    assert "did NOT confirm a step" in prompt
    assert "no_HCAL" in prompt


def test_the_rules_the_second_pass_is_judged_under_are_the_same_ones():
    # Both passes score 0-100 and the second revises the first. Two wordings of
    # what 70 means would make that revision meaningless.
    from k4bench.blame import attribute as attribute_mod
    for rule in (SCORE_BAND_RULE, NOISE_RULE, ASSESSMENT_RULE, UNTRUSTED_EVIDENCE_RULE):
        assert rule in rank_mod._SYSTEM_PROMPTS[SIM]
        assert rule in attribute_mod._SYSTEM_PROMPTS[SIM]


# ── Every metric carries its evidence, not just the ones with a table ─────────

def test_every_metric_gets_a_history_clause_even_past_the_table_cap():
    # One assessment is given for the whole group, so a metric whose series
    # wobbles weekly must not be invisible behind the ones that got tables.
    metrics = tuple(
        MetricStep(metric=f"metric_{i}", metric_family="time", direction="UP",
                   pct_change=0.2 - i / 1000, label="baseline", history=_history())
        for i in range(rank_mod._MAX_HISTORY_BLOCKS + 2)
    )
    prompt = rank_mod._build_user_prompt(_request(metrics=metrics))
    assert prompt.count("      history: series ±0.5%") == len(metrics)
    assert prompt.count("Recent history of this metric") == rank_mod._MAX_HISTORY_BLOCKS


def test_the_cap_never_claims_the_omitted_histories_are_similar():
    # Nothing checks that they are, and a model would be entitled to read such a
    # claim as a statement that they agree.
    metrics = tuple(
        MetricStep(metric=f"metric_{i}", metric_family="time", direction="UP",
                   pct_change=0.2 - i / 1000, label="baseline", history=_history())
        for i in range(rank_mod._MAX_HISTORY_BLOCKS + 2)
    )
    prompt = rank_mod._build_user_prompt(_request(metrics=metrics))
    assert "similar history" not in prompt
    assert "2 further metric(s) stepped in this window" in prompt
    assert "summarised on its own line above" in prompt


# ── The rest of the evidence a candidate is judged with ───────────────────────

def test_the_prompt_states_how_much_of_the_stack_stood_still():
    prompt = rank_mod._build_user_prompt(
        dataclasses.replace(
            _request(), n_moved=3, moved_without_pr=("k4Reco",), n_unchanged=19,
        )
    )
    assert "3 of 22 tracked package(s) moved across this window" in prompt
    assert "A moved package these runs did not load is not counted" in prompt
    # The one without a candidate is named, or nothing would say it moved.
    assert "Moved with no pull request to judge" in prompt
    assert "not on GitHub): k4Reco." in prompt


def test_a_window_whose_every_package_has_a_candidate_names_none_without():
    prompt = rank_mod._build_user_prompt(dataclasses.replace(_request(), n_moved=2))
    assert "no pull request to judge" not in prompt


def test_a_candidate_carries_its_size_and_its_own_description():
    candidates = (
        RankCandidate(repo="key4hep/k4geo", number=10, title="Lower the step limit",
                      files=("FCCee/ALLEGRO/a.xml",), patch="@@\n+x",
                      body="Raises the step limit for accuracy; expect ~15% slower.",
                      additions=42, deletions=7),
    )
    prompt = rank_mod._build_user_prompt(_request(candidates=candidates))
    assert "#10 — Lower the step limit (+42/-7)" in prompt
    assert "expect ~15% slower" in prompt
    assert "BEGIN PR DESCRIPTION" in prompt


def test_a_candidate_touching_the_run_s_geometry_says_so():
    request = dataclasses.replace(
        _request(candidates=(
            RankCandidate(repo="key4hep/k4geo", number=10, title="Fix HCAL cells",
                          files=("FCCee/ALLEGRO/compact/HCal.xml", "README.md")),
        )),
        geometry_tree="FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml",
    )
    prompt = rank_mod._build_user_prompt(request)
    assert "reaches this run's geometry: 1 of 2 changed file(s)" in prompt
    assert "own compact directory" not in prompt


def test_the_reach_line_names_the_files_in_the_runs_own_compact_directory():
    own = "FCCee/ALLEGRO/compact/ALLEGRO_o2_v01/"
    request = dataclasses.replace(
        _request(candidates=(
            RankCandidate(repo="key4hep/k4geo", number=612, title="Silicon wrapper",
                          files=(own + "DectDimensions.xml", own + "display.xml",
                                 "FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/x.xml",
                                 "CMakeLists.txt")),
        )),
        geometry_tree=own + "ALLEGRO_o2_v01.xml",
    )
    prompt = rank_mod._build_user_prompt(request)
    assert (
        "reaches this run's geometry: 3 of 4 changed file(s) are under "
        "FCCee/ALLEGRO/, which this detector loads; 2 of them are in this run's "
        f"own compact directory {own} (DectDimensions.xml, display.xml)"
    ) in prompt


def test_a_run_with_no_recorded_geometry_says_nothing_about_reach():
    prompt = rank_mod._build_user_prompt(_request())
    assert "reaches this run's geometry" not in prompt


def test_the_prompt_carries_the_region_breakdown_of_the_largest_movers():
    prompt = rank_mod._build_user_prompt(_request(metrics=(
        MetricStep(metric="wall_time_s", metric_family="time", direction="UP",
                   pct_change=0.2, label="baseline", history=_history(),
                   regions=(RegionDelta("HCAL_barrel", 0.31, 4.52, 4.21),)),
    )))
    assert "How the typical event's time moved per detector region" in prompt
    assert "HCAL_barrel: 0.31 -> 4.52 s/event (+4.21)" in prompt


def test_the_prompt_carries_which_components_of_a_reco_job_moved():
    prompt = rank_mod._build_user_prompt(_request(suite=RECO, metrics=(
        MetricStep(metric="mean_time_s", metric_family="time", direction="DOWN",
                   pct_change=-0.15, label="baseline", history=_history(),
                   components=(
                       ComponentDelta("SimulateSiPMwithEdep", 3.885, 1.526, -2.359,
                                      package="k4reccalorimeter", instructions_change=-0.659),
                       ComponentDelta("GGTFTrackFinder", 14.01, 14.11, 0.1),
                   )),
    )))
    assert "Which of the job's components moved (each one's own time per event" in prompt
    assert (
        "SimulateSiPMwithEdep [k4reccalorimeter]: 3.885 -> 1.526 s/event (-2.359), "
        "instructions -65.9%"
    ) in prompt
    assert "GGTFTrackFinder: 14.01 -> 14.11 s/event (+0.1)\n" in prompt


def test_a_reco_job_is_judged_in_the_words_of_a_reconstruction():
    from k4bench.blame.prompt import (
        RECO_NOISE_RULE,
        RECO_RANKER_EVIDENCE,
        RECO_WEIGHING_RULE,
    )
    reco, sim = rank_mod._SYSTEM_PROMPTS[RECO], rank_mod._SYSTEM_PROMPTS[SIM]
    for rule in (RECO_RANKER_EVIDENCE, RECO_NOISE_RULE, RECO_WEIGHING_RULE):
        assert rule in reco and rule not in sim
    # The rules every suite is scored under are the same words.
    for rule in (SCORE_BAND_RULE, ASSESSMENT_RULE, UNTRUSTED_EVIDENCE_RULE):
        assert rule in reco
    # A frozen input never re-rolls, and a reco job has no removal sweep.
    assert "fixed random seed" not in reco and "detector-removal sweep" not in reco
    assert "frozen simulated input" in reco
    # Held instructions do not rule out work handed to a library's own threads.
    assert "calling thread only" in RECO_NOISE_RULE


def test_a_reco_request_is_sent_with_the_reco_system_prompt():
    ranker = _ranker([_completion(_rankings_json(
        {"repo": "key4hep/k4geo", "pr": 10, "likelihood": 1, "reason": "x"},
        {"repo": "AIDASoft/DD4hep", "pr": 20, "likelihood": 1, "reason": "y"},
    ))])
    ranker.rank(_request(suite=RECO))
    assert _calls(ranker)[0].json["messages"][0] == {
        "role": "system", "content": rank_mod._SYSTEM_PROMPTS[RECO],
    }


# ── The harness in the prompt ─────────────────────────────────────────────────

def test_the_system_prompt_names_the_harness_alternative():
    from k4bench.blame.rank import _SYSTEM_PROMPTS
    for prompt in _SYSTEM_PROMPTS.values():
        assert "benchmark harness itself changed" in prompt


def test_the_harness_group_is_explained_and_kept_out_of_the_stack_count():
    import dataclasses

    candidates = (
        RankCandidate(repo="key4hep/k4geo", number=10, title="Lower the step limit"),
        RankCandidate(repo="key4hep/k4Bench", number=134, title="fix the patcher"),
    )
    request = dataclasses.replace(
        _request(candidates=candidates), harness_repo="key4hep/k4Bench", n_moved=1,
    )
    prompt = _build_user_prompt(request)
    # The harness's candidate group carries the note that it is not simulation
    # code, and its movement is stated in prose.
    assert "## key4hep/k4Bench" in prompt
    assert "benchmark harness itself" in prompt
    assert "does not run inside the simulation" in prompt
    assert "its pull requests are listed below" in prompt
    # The moved/stood-still count stays a statement about the simulation stack:
    # one stack repo moved, and the harness is not folded into it.
    assert "1 of 1 tracked package(s) moved" in prompt


def test_a_harness_move_with_no_surviving_candidate_is_still_stated():
    import dataclasses

    request = dataclasses.replace(_request(), harness_repo="key4hep/k4Bench")
    prompt = _build_user_prompt(request)
    assert "none of its pull requests are listed as candidates" in prompt


def test_no_harness_movement_leaves_the_prompt_silent_about_it():
    assert "benchmark harness" not in _build_user_prompt(_request())


def test_the_ranker_is_told_when_the_window_spans_a_platform_switch():
    old, new = "x86_64-almalinux9-gcc14.2.0-opt", "x86_64-el9-gcc16-opt"
    request = dataclasses.replace(
        _request(), platform=new, base_platform=old, onset_platform=None,
    )
    prompt = _build_user_prompt(request)
    assert f"Window base measured on: {old}" in prompt
    assert f"Window onset measured on: {new}" in prompt
    assert "This window spans a platform switch" in prompt
    assert "platform switch" not in _build_user_prompt(_request())


def test_the_ranker_is_told_when_the_window_spans_a_detector_version_switch():
    request = dataclasses.replace(
        _request(), detector="ALLEGRO_o1_v04", base_detector="ALLEGRO_o1_v03",
    )
    prompt = _build_user_prompt(request)
    assert "Window base measured on detector config: ALLEGRO_o1_v03" in prompt
    assert "Window onset measured on detector config: ALLEGRO_o1_v04" in prompt
    assert "This window spans a detector version switch" in prompt
    assert "detector version switch" not in _build_user_prompt(_request())


# ── The evidence summary ──────────────────────────────────────────────────────

def _sweep_fixture():
    """ILD_FCCee_v02 and ILD_FCCee_v01 on 09-25, reduced: v02's baseline stepped
    through a few long events, v01 received the same change and did not step."""
    from k4bench.blame.sweep import scope_sweep
    from k4bench.regression.models import (
        Direction, MetricVerdict, RunGroupReport, Severity,
    )

    def v(detector, label, metric, pct, stepped=False):
        s = Severity.CONFIRMED if stepped else Severity.OK
        return MetricVerdict(
            detector=detector, platform="x86_64-el9-gcc16-opt",
            sample="single_e-_10GeV", label=label, metric_family="time",
            metric=metric, sub_detector=None, run_id="2026-09-25",
            run_date="2026-09-24", value=1 + pct, baseline_median=1.0,
            baseline_mad=0.01, pct_change=pct, z_score=5.0, severity=s,
            direction=Direction.DOWN if stepped else Direction.NONE, reason="",
            onset_run_id="2026-09-24" if stepped else None,
            onset_run_date="2026-09-24" if stepped else None,
            last_accepted_run_id="2026-09-23" if stepped else None,
            last_accepted_run_date="2026-09-23" if stepped else None,
        )

    def group(detector, verdicts):
        return scope_sweep(RunGroupReport(
            detector=detector, platform="x86_64-el9-gcc16-opt",
            sample="single_e-_10GeV", k4h_release="key4hep-2026-09-24",
            run_date="2026-09-25", run_id="2026-09-25", verdicts=verdicts,
            reliable=True,
            geometry_path=f"FCCee/ILD_FCCee/compact/{detector}/{detector}.xml",
        ), base_release="2026-09-23", onset_release="2026-09-24")

    v02 = group("ILD_FCCee_v02", [
        v("ILD_FCCee_v02", "baseline", "mean_time_s", -0.072, stepped=True),
        v("ILD_FCCee_v02", "baseline", "median_time_s", -0.012),
        v("ILD_FCCee_v02", "baseline", "trimmed_mean_time_s", -0.013),
        v("ILD_FCCee_v02", "no_Vertex", "mean_time_s", -0.010),
    ])
    v01 = group("ILD_FCCee_v01", [
        v("ILD_FCCee_v01", "baseline", "mean_time_s", 0.016),
        v("ILD_FCCee_v01", "baseline", "median_time_s", -0.008),
    ])
    return v02, v01


def _summarised_request():
    from k4bench.blame.geometry import DetectorTouch, FileChange
    v02, v01 = _sweep_fixture()
    change = FileChange(
        path="ILD_FCCee_v02.xml",
        includes_added=("../../../CLD/compact/CLD_o2_v09/Vertex_o4_v08_smallBP.xml",),
        includes_removed=("../../../CLD/compact/CLD_o2_v07/Vertex_o4_v07_smallBP.xml",),
    )
    touches = tuple(
        DetectorTouch(
            detector=d, geometry_path=f"FCCee/ILD_FCCee/compact/{d}/{d}.xml",
            own_dir=f"FCCee/ILD_FCCee/compact/{d}/",
            own_files=(f"FCCee/ILD_FCCee/compact/{d}/{d}.xml",),
            changes=(dataclasses.replace(change, path=f"{d}.xml"),),
            same_as=(other,),
        )
        for d, other in (("ILD_FCCee_v01", "ILD_FCCee_v02"), ("ILD_FCCee_v02", "ILD_FCCee_v01"))
    )
    request = _request(detector="ILD_FCCee_v02", sample="single_e-_10GeV", candidates=(
        RankCandidate(repo="key4hep/k4geo", number=612, title="Refactor the vertex",
                      files=tuple(t.own_files[0] for t in touches),
                      patch="@@\n+ include", touches=touches),
        RankCandidate(repo="AIDASoft/DD4hep", number=20, title="Refactor the field",
                      files=("core/field.cpp",), patch="@@\n- old code"),
    ), metrics=(
        MetricStep(metric="mean_time_s", metric_family="time", direction="DOWN",
                   pct_change=-0.072, label="baseline"),
    ))
    return dataclasses.replace(request, sweep=v02, window_sweeps=(v01, v02))


def test_the_evidence_summary_comes_first_and_the_diffs_last():
    prompt = _build_user_prompt(_summarised_request())
    summary = prompt.index("EVIDENCE SUMMARY")
    table = prompt.index("All 2 configurations of ILD_FCCee_v02")
    candidates = prompt.index("Candidate pull requests")
    diff = prompt.index("----- BEGIN DIFF -----")
    assert summary < table < candidates < diff
    # The sweep replaces the bullets and the non-confirming list.
    assert "Metrics that stepped across the window" not in prompt
    assert "did NOT confirm a step" not in prompt


def test_the_summary_says_the_typical_event_did_not_follow():
    prompt = _build_user_prompt(_summarised_request())
    head = prompt[:prompt.index("Details:")]
    assert "carried by a few long events" in head
    assert "median -1.2%, trimmed mean -1.3%" in head


def test_a_candidate_making_the_same_change_elsewhere_names_that_detector_s_outcome():
    prompt = _build_user_prompt(_summarised_request())
    head = prompt[:prompt.index("Details:")]
    assert (
        "- Candidates whose changed files are in this detector's geometry: "
        "key4hep/k4geo#612 (in its compact directory; the same change to "
        "ILD_FCCee_v01). Each one's entry below says what it changes and what "
        "every detector it reaches measured."
    ) in head
    # The candidate's entry carries what it changes and what ILD_FCCee_v01 measured.
    block = prompt[prompt.index("- #612 — "):prompt.index("## AIDASoft/DD4hep")]
    assert "include switched ../../../CLD/compact/CLD_o2_v07/Vertex_o4_v07_smallBP.xml" in block
    assert (
        "single_e-_10GeV (Single e⁻ · 10 GeV): no time step (mean event time +1.6% "
        "to +1.6% on 1 configurations, baseline +1.6%)"
    ) in block
    # Only candidates that reach this geometry are named; DD4hep#20 is not.
    assert "DD4hep#20" not in head
    # The other scope that measured the window is listed as its own line.
    assert "- ILD_FCCee_v01 · single_e-_10GeV (Single e⁻ · 10 GeV)" in head


def test_the_candidate_block_carries_its_geometry_map():
    prompt = _build_user_prompt(_summarised_request())
    block = prompt[prompt.index("- #612 — "):prompt.index("## AIDASoft/DD4hep")]
    assert "benchmarked geometry it reaches" in block
    assert block.index("- ILD_FCCee_v02 — this run") < block.index("- ILD_FCCee_v01:")
    # This run's own scope is read in the evidence summary, not again here.
    assert "single_e-_10GeV (Single e⁻ · 10 GeV): this run — read in the evidence summary." in block


def test_the_evidence_reading_is_logged_and_never_stored(caplog):
    reply = (
        '{"evidence_reading": "One 35-second event carries the mean.", '
        '"step_assessment": {"verdict": "likely_noise", "reason": "tail"}, '
        '"rankings": [{"repo": "key4hep/k4geo", "pr": 10, "likelihood": 20, '
        '"reason": "vertex include"}, {"repo": "AIDASoft/DD4hep", "pr": 20, '
        '"likelihood": 5, "reason": "field code"}]}'
    )
    ranker = _ranker([_completion(reply)])
    with caplog.at_level("INFO"):
        result = ranker.rank(_request())
    assert "evidence reading: One 35-second event carries the mean." in caplog.text
    assert result.assessment.verdict == "likely_noise"
    assert not hasattr(result, "reading")


def test_the_system_prompt_carries_the_weighing_rules():
    from k4bench.blame.prompt import WEIGHING_RULE
    assert WEIGHING_RULE in rank_mod._SYSTEM_PROMPTS[SIM]
    assert "Same change, different outcome" in WEIGHING_RULE
    assert "only for a step in the typical event or in memory" in WEIGHING_RULE


def test_external_facts_and_rule_are_conditional_and_need_no_pr_candidates():
    from tests.unit.test_stack_capture import snapshots
    from k4bench.blame.evidence import external_changes
    base, head = snapshots()
    facts = external_changes(base, head, scope="ILD · Zbb")
    request = dataclasses.replace(_request(candidates=()), external_changes=facts)
    ranker = _ranker([_completion('{"rankings": [], "step_assessment": {"verdict": "real_change", "reason": "Geant4 11.4.2 → 11.4.3 re-rolled long events"}}')])
    result = ranker.rank(request)
    assert result.assessment.verdict == "real_change"
    messages = _calls(ranker)[0].json["messages"]
    assert "re-roll" in messages[0]["content"]
    assert "Geant4 11.4.2 → 11.4.3" in messages[1]["content"]
    unchanged = external_changes(base, base, scope="ILD · Zbb")
    assert unchanged == ()
    assert _build_user_prompt(_request()) == _build_user_prompt(dataclasses.replace(_request(), external_changes=unchanged))
