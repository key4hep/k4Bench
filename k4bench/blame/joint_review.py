"""Review every pull request selected in one change window together.

:mod:`k4bench.blame.attribute` reviews one pull request against its window, and
the comment builder used to run it once per selected pull request. Those
reviews are independent model calls over the same evidence, and they can
disagree with each other: on 2026-11-21 the review of ``k4geo#683`` explained
the ILD slowdowns with ``DD4hep#1715``, while the review of ``DD4hep#1715`` —
the same night, the same rows — scored it at 4-6% on a misreading of its diff
and withdrew its comment. One reading of a window cannot both blame and clear
the same change.

So when several pull requests are selected in one window, they are reviewed in
**one** call: the window's evidence once, each pull request under review with
its own first-pass prior, geometry reach, description and diff, and the rest of
the field as competitors. The model scores every scope for every pull request
under review and names, per scope, the groups of them that are **competing**
explanations of the same movement (only one of a group can be its cause); a
likely pull request in no group is an **independent** contribution. Several
pull requests can cause one regression, so neither answer is assumed; the
likelihoods are not forced to add up.

The joint review is one unit from first call to last. Answers the reply left
out — a row's verdict, a pull request's summary, whether the pull requests
likely for a scope compete — are re-asked **jointly**, with
the window shown again and the reply's earlier answers as context, never through
one pull request's own review: an independent reviewer would know nothing of
the joint reading and could clear what it blamed. The reply is then split back
into one :class:`~k4bench.blame.attribute.Attribution` per pull request, through
the same only-echo parsing the single review uses, and each carries the
competing explanations of its rows
(:attr:`~k4bench.blame.attribute.Attribution.alternatives`), taken from the
*final* likelihoods once every round is in. A joint review that leaves
anything unanswered answers nothing, and the window gets no comment that night
— exactly as a single review that does not answer
(:func:`k4bench.blame.comment.build_comments`).

Which windows are reviewed jointly is deterministic (:func:`joinable`): one
with a single selected pull request, or whose requests do not share their rows
and sweeps, keeps the single review.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence

from k4bench.blame.attribute import (
    EXONERATED_STATES,
    _MAX_COMPLETION_ROUNDS,
    _MAX_DIFF_CHARS,
    _MAX_FILES_LISTED,
    _MAX_SUBJECT_BODY_CHARS,
    _MAX_SUMMARY_CHARS,
    _OUTPUT_TOKENS_BASE,
    _OUTPUT_TOKENS_PER_ROW,
    _SUBJECT_DIFF_FLOOR,
    MAX_COMPETITORS,
    Attribution,
    AttributionRequest,
    CompetingPR,
    ScopeJudgement,
    _attributed_facts,
    _competitor_lines,
    _described,
    _fact_scope,
    _history_lines,
    _id_order,
    _package_lines,
    _parse_assessment,
    _parse_likelihoods,
    _parse_scopes,
    _prior_summary,
    _scope_rows,
    _summarised_facts,
    _sweep_detail_lines,
    _system_prompt,
    _without_row_ids,
    competitor_order,
    scope_ids,
)
from k4bench.blame.evidence import ExternalChange
from k4bench.blame.llm import MAX_OUTPUT_TOKENS, ChatClient, extract_json, one_line
from k4bench.blame.models import PLAUSIBLE_SCORE
from k4bench.blame.prompt import (
    StepAssessment,
    allocate_diff_budget,
    body_block,
    detector_switch_lines,
    diff_block,
    format_files,
    historical_lines,
    log_prompt_size,
    platform_switch_lines,
    window_phrase,
)
from k4bench.blame.summary import (
    EVIDENCE_HEADER,
    external_change_lines,
    other_scope_lines,
    scope_evidence_lines,
    touch_lines,
)

_log = logging.getLogger(__name__)

def _offered_rows(request: AttributionRequest) -> dict[str, tuple]:
    """``row id -> regression identity`` for the rows offered to the model.

    Row ids are positional (``r1``… in identity order), so two requests can
    share an id set while meaning different regressions by it; the joint reply
    is split back per pull request by id, which is only sound when every id
    names the same regression in every request."""
    return {
        f.id: (f.detector, f.platform, f.sample, f.label, f.metric, f.sub_detector or "")
        for f in _attributed_facts(request)
    }


def joinable(requests: Sequence[AttributionRequest]) -> bool:
    """Whether *requests* can be reviewed in one call: two or more, one suite
    and window, the same offered rows under the same ids, and the same sweeps,
    which the joint prompt reads every scope from (without them the rows carry
    one pull request's prior inline, which a joint prompt cannot)."""
    if len(requests) < 2:
        return False
    first = requests[0]
    rows = _offered_rows(first)
    sweeps = [sweep.scope for sweep in first.sweeps]
    return bool(sweeps) and all(
        (r.suite, r.base_release, r.onset_release) ==
        (first.suite, first.base_release, first.onset_release)
        and _offered_rows(r) == rows
        and [sweep.scope for sweep in r.sweeps] == sweeps
        for r in requests
    )


def labels(requests: Sequence[AttributionRequest]) -> dict[str, str]:
    """``slug -> "P1"…`` in the order *requests* are given."""
    return {request.slug: f"P{index}" for index, request in enumerate(requests, start=1)}


# ── Prompt ────────────────────────────────────────────────────────────────────

def _joint_system_prompt(requests: Sequence[AttributionRequest]) -> str:
    """The single review's system prompt, re-aimed at several pull requests:
    the same evidence rules, the same score bands, the same refusal to invent
    rows — and the question asked of each pull request under review."""
    base = _system_prompt(_with_union(requests))
    return (
        base.replace(
            "You review whether one merged pull request caused",
            "You review whether each of several merged pull requests caused",
        )
        + " Several pull requests are under review in this window, and you judge "
        "them together: one reading of the evidence for all of them, so the "
        "same movement is never explained by one pull request in one answer and "
        "cleared for it in another. Score every scope for every pull request "
        "under review, each 0-100 on its own; the scores are not shares and need "
        "not add up, because several changes can each cause part of a "
        "regression. Where more than one is likely for a scope, say whether "
        "they are alternative explanations of the same movement — only one of "
        "them can be its cause — or independent contributions that each caused "
        "part of it."
    )


def _with_union(requests: Sequence[AttributionRequest]) -> AttributionRequest:
    """The first request carrying every request's historical analogues and
    external changes, so the rules about them are included when any has them."""
    first = requests[0]
    historical = {}
    for request in requests:
        for pr in request.historical:
            historical.setdefault((pr.repo.lower(), pr.number, pr.boundary_id), pr)
    external: set[ExternalChange] = set()
    for request in requests:
        external.update(request.external_changes)
    return dataclasses.replace(
        first, historical=tuple(historical.values()),
        external_changes=tuple(sorted(external)),
    )


def _scope_blocks(requests: Sequence[AttributionRequest], names: dict[str, str]) -> list[str]:
    """One block per scope under judgement, with every pull request's prior."""
    first = requests[0]
    facts = _attributed_facts(first)
    ids = scope_ids(facts)
    sweeps = {sweep.scope: sweep for sweep in first.sweeps}
    summarised = _summarised_facts(first)
    lines = [
        "Scopes with confirmed regressions in this window — answer each as a "
        "whole by its id, for every pull request under review:",
    ]
    for scope, sid in ids.items():
        rows = [f for f in facts if _fact_scope(f) == scope]
        row_ids = sorted((f.id for f in rows), key=_id_order)
        lines.append("")
        lines.append(
            f"[{sid}] {scope[0]} · {scope[2]} · {scope[1]} — {len(rows)} "
            f"confirmed regression(s), ids {', '.join(row_ids[:8])}"
            + (f", … (+{len(rows) - 8} more; each is marked in the sweep table below)"
               if len(rows) > 8 else "")
        )
        for request in requests:
            own = [f for f in _attributed_facts(request) if _fact_scope(f) == scope]
            for line in _prior_summary(own):
                lines.append(line.replace("  - prior", f"  - {names[request.slug]} prior", 1))
        sweep = sweeps.get(scope)
        if sweep is None:
            continue
        fact = summarised.get(scope)
        lines += scope_evidence_lines(
            sweep,
            history=fact.history if fact else None,
            history_metric=fact.metric if fact else "",
            history_label=fact.label if fact else "baseline",
        )
    return lines


def _summary_lines(requests: Sequence[AttributionRequest], names: dict[str, str]) -> list[str]:
    first = requests[0]
    by_detector: dict[str, list] = {}
    for sweep in first.sweeps:
        by_detector.setdefault(sweep.detector, []).append(sweep)
    lines = [EVIDENCE_HEADER, ""]
    for request in requests:
        if request.touches:
            lines.append(
                f"What {names[request.slug]} ({request.slug}) changes in the "
                "benchmarked detectors' geometry:"
            )
            lines += touch_lines(request.touches, by_detector, described=_described(first))
            lines.append("")
    lines += _scope_blocks(requests, names)
    other = other_scope_lines(first.sweeps, exclude=set(scope_ids(_attributed_facts(first))))
    if other:
        lines += ["", *other]
    return lines


def _competitors(requests: Sequence[AttributionRequest]) -> list[CompetingPR]:
    """The rest of the field: every request's competitors, minus the pull
    requests under review, each at its strongest sighting."""
    under_review = {(r.repo.lower(), r.number) for r in requests}
    field: dict[tuple[str, int], CompetingPR] = {}
    for request in requests:
        for competitor in request.competitors:
            key = (competitor.repo.lower(), competitor.number)
            if key in under_review:
                continue
            kept = field.get(key)
            if kept is None or competitor_order(competitor) < competitor_order(kept):
                field[key] = competitor
    return sorted(field.values(), key=competitor_order)[:MAX_COMPETITORS]


def _others_ruled_out(requests: Sequence[AttributionRequest]) -> list[str]:
    """The pull requests ruled out for any request, minus those under review."""
    under_review = {r.slug.lower() for r in requests}
    return sorted({
        slug for r in requests for slug in r.others_ruled_out
        if slug.lower() not in under_review
    })


def build_joint_prompt(
    requests: Sequence[AttributionRequest],
    *,
    earlier: _JointReply | None = None,
    missing: _Gaps | None = None,
) -> str:
    """The user message for one joint review of *requests* (see
    :func:`joinable`): the window once, every pull request under review with its
    prior and diff, the rest of the field, and the joint answer format.

    A follow-up round passes the reply so far (*earlier*) and what it left out
    (*missing*): the whole window is shown again, followed by the earlier
    answers as standing context, and only the answer is narrowed — the same
    shape as the single review's completion
    (:meth:`~k4bench.blame.attribute.OpenAICompatAttributor._complete`)."""
    first = requests[0]
    names = labels(requests)
    competitors = _competitors(requests)
    competitor_need = sum(len(c.patch) for c in competitors)
    subject_need = [len(r.patch) for r in requests]
    # Each subject is promised the single review's floor, but never more in
    # total than the whole diff budget: past five large pull requests the
    # floors alone would overrun it, and they then share it evenly instead.
    subjects_total = min(
        sum(subject_need),
        max(
            min(_SUBJECT_DIFF_FLOOR * len(requests), _MAX_DIFF_CHARS),
            _MAX_DIFF_CHARS - competitor_need,
        ),
    )
    subject_budgets = allocate_diff_budget(subject_need, subjects_total)
    competitor_budgets = allocate_diff_budget(
        [len(c.patch) for c in competitors], max(0, _MAX_DIFF_CHARS - subjects_total),
    )
    by_detector: dict[str, list] = {}
    for sweep in first.sweeps:
        by_detector.setdefault(sweep.detector, []).append(sweep)
    union = _with_union(requests)

    subject_lines: list[str] = []
    for request, budget in zip(requests, subject_budgets):
        size = f"+{request.additions}/-{request.deletions}"
        subject_lines += [
            "",
            f"Pull request under review {names[request.slug]} — {request.slug}: "
            f"{request.title} ({size})",
        ]
        if request.files:
            subject_lines.append(f"  files: {format_files(request.files, _MAX_FILES_LISTED)}")
        subject_lines += body_block(request.body, _MAX_SUBJECT_BODY_CHARS)
        subject_lines += diff_block(request.patch, budget)

    listing = "; ".join(
        f"{names[r.slug]} = {r.slug} — {r.title} (+{r.additions}/-{r.deletions})"
        for r in requests
    )
    parts = [
        f"Change window: {window_phrase(first.base_release, first.onset_release)} "
        "(Key4hep release dates).",
        *(line for base, onset in first.platform_switches
          for line in platform_switch_lines(base, onset)),
        *(line for base, onset in first.detector_switches
          for line in detector_switch_lines(base, onset)),
        f"The pull requests under review: {listing}.",
        "",
        *_summary_lines(requests, names),
        *external_change_lines(union.external_changes),
        "",
        "Details:",
        *_sweep_detail_lines(first),
        *_history_lines(first),
        *_package_lines(first),
        *subject_lines,
        *_competitor_lines(
            competitors, competitor_budgets, by_detector, _described(first),
            ruled_out=_others_ruled_out(requests), joint=True,
        ),
        *historical_lines(union.historical),
        "",
        "Work in this order, scope by scope. From the evidence summary: what "
        "moved in this scope and in what shape — in the typical event, in a few "
        "long events, outside the event loop, in memory — and is it noise? Then, "
        "for each pull request under review: what its diff changes that this "
        "scope loads, whether that mechanism predicts what moved and what did "
        "not, here and in the other detectors it reaches, what contradicts it, "
        "and the likelihood that it caused this scope's regressions, with an "
        "override for any row whose evidence differs from its scope's. Last, if "
        "more than one pull request is likely for the scope, which of them are "
        "competing explanations of the same movement and which independent "
        "contributions.",
        *(_earlier_lines(requests, names, earlier, missing) if missing else ()),
        _JOINT_FORMAT.format(ids=", ".join(names.values()))
        + (_JOINT_ONLY if missing else _JOINT_ALL.format(ids=", ".join(names.values()))),
    ]
    return log_prompt_size(
        "attribute (joint)" + (" follow-up" if missing else ""), "\n".join(parts),
        detail=(
            f"{', '.join(r.slug for r in requests)}, {len(first.regressions)} row(s), "
            f"{len(competitors)} competitor(s)"
        ),
    )


def _earlier_lines(
    requests: Sequence[AttributionRequest],
    names: dict[str, str],
    earlier: _JointReply | None,
    missing: _Gaps,
) -> list[str]:
    """The reply so far, as context a follow-up round must stand by, and what
    it is asked to add."""
    lines = ["", "Your earlier reply already answered part of this window, and those answers stand:"]
    rows_of = _scope_rows(requests[0])
    for request in requests:
        label = names[request.slug]
        answer = earlier.answers.get(request.slug) if earlier is not None else None
        parts = [
            f"{j.scope_id} {j.likelihood:.0f}" + _override_note(j, rows_of, answer)
            for j in (answer.scopes if answer else ())
        ] + _loose_rows(rows_of, answer)
        lines.append(
            f"  - {label} ({request.slug}): {', '.join(parts) or 'no scope verdicts yet'}"
        )
        if answer is not None and answer.summary:
            lines.append(f"    summary: {answer.summary}")
    if earlier is not None:
        for sid, groups in sorted(earlier.competing.items(), key=lambda kv: _scope_order(kv[0])):
            named = "; ".join(
                " / ".join(sorted(names[slug] for slug in group)) for group in sorted(groups, key=sorted)
            ) or "none — every likely pull request contributed independently"
            lines.append(f"  - competing in {sid}: {named}")
    wanted = []
    for request in requests:
        gap = missing.subjects.get(request.slug)
        if gap is None:
            continue
        label = names[request.slug]
        if gap.rows:
            ids = scope_ids(_attributed_facts(request))
            scope_of = {f.id: ids[_fact_scope(f)] for f in _attributed_facts(request)}
            scopes = sorted({scope_of[i] for i in gap.rows}, key=_scope_order)
            wanted.append(
                f"{label}'s verdicts in scope(s) {', '.join(scopes)} for row(s) "
                f"{', '.join(sorted(gap.rows, key=_id_order))}"
            )
        if gap.summary:
            wanted.append(f"{label}'s summary")
    if missing.relations:
        wanted.append(
            f'"competing" for scope(s) {", ".join(missing.relations)}, where more '
            "than one pull request is likely"
        )
    lines.append(
        "Re-read all of the above as evidence — the cross-configuration pattern "
        "still decides — and keep to the earlier answers, but answer only what is "
        f"still missing: {'; '.join(wanted)}. For every scope you answer, give "
        '"competing" again in full, with what you now know: it replaces the '
        "earlier groups for that scope."
    )
    return lines


def _scope_order(sid: str) -> tuple:
    digits = sid[1:]
    return (0, int(digits)) if digits.isdigit() else (1, sid)


def _loose_rows(rows_of: dict[str, set[str]], answer: _Answer | None) -> list[str]:
    """``S2 rows (r3 90, r4 85)``: row likelihoods the reply gave without a
    usable verdict for their scope — accepted, and kept by every later round,
    so a follow-up must see them as part of the earlier answer too."""
    if answer is None:
        return []
    judged = {j.scope_id for j in answer.scopes}
    out = []
    for sid in sorted(set(rows_of) - judged, key=_scope_order):
        rows = sorted(
            ((row, answer.likelihoods[row]) for row in rows_of[sid] if row in answer.likelihoods),
            key=lambda item: _id_order(item[0]),
        )
        if rows:
            out.append(
                f"{sid} rows (" + ", ".join(f"{row} {score:.0f}" for row, score in rows) + ")"
            )
    return out


def _override_note(
    judgement: ScopeJudgement, rows_of: dict[str, set[str]], answer: _Answer,
) -> str:
    """`` (r3 40, r7 12)``: the rows of a judged scope whose answer differs from
    the scope's own — the earlier reply's overrides, so a follow-up stands by
    them too."""
    overrides = sorted(
        (
            (row_id, score) for row_id in rows_of.get(judgement.scope_id, ())
            if (score := answer.likelihoods.get(row_id)) is not None
            and score != judgement.likelihood
        ),
        key=lambda item: _id_order(item[0]),
    )
    if not overrides:
        return ""
    return " (" + ", ".join(f"{row_id} {score:.0f}" for row_id, score in overrides) + ")"


_JOINT_FORMAT = (
    'Respond with JSON only, no prose: {{"step_assessment": {{"verdict": '
    '"real_change" | "likely_noise" | "insufficient_evidence", "reason": "<one '
    'sentence citing the evidence>"}}, "scopes": [{{"scope": "<a scope id given '
    'above, e.g. S1>", "reading": "<what moved in this scope and in what shape>", '
    '"verdicts": [{{"pr": "<one of {ids}>", "mechanism": "<what this pull '
    "request's diff changes that this scope loads — or that it changes nothing "
    'it loads>", "supports": "<the evidence for it here>", "contradicts": "<the '
    'evidence against it here, or the empty string>", "likelihood": <0-100>, '
    '"overrides": [{{"id": "<a row id of this scope>", "likelihood": <0-100>}}]}}], '
    '"competing": [["<one of {ids}>", "<another>"]]}}], "summaries": {{"<one of '
    '{ids}>": "<2-4 sentences: which of these regressions that pull request is '
    'responsible for and why, naming the cross-configuration evidence that '
    'decided it>"}}}}. In "competing", list each group of the likely pull '
    "requests that are competing explanations of the same movement in this "
    "scope — only one of a group can be its cause. Name a group only when that "
    "holds for every row of the scope its members are likely for; leave out a "
    "pull request that contributed independently, and give [] when no two are "
    "competing. Give a row an override only where its evidence differs from the "
    "rest of its scope. In the summaries, refer to regressions by their "
    "detector, sample and metric — never by id — and to the other pull requests "
    "by owner/repo#number, never by P-label: they are read by people who never "
    "see these ids. "
)

#: The first round's completeness rule.
_JOINT_ALL = (
    "Give every scope a verdict for every one of {ids}, a summary for every one "
    "of them, and answer every scope listed above and invent none."
)

#: A follow-up round's: only what the earlier reply left out.
_JOINT_ONLY = (
    "Answer only what is listed above as still missing: verdicts only from "
    "those pull requests and in those scopes, summaries only for those whose "
    'summary is missing, and "competing" for every scope you answer — [] when '
    "no two are competing. Invent nothing."
)


# ── Parse ─────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class _Answer:
    """What the reply so far says about one pull request under review."""

    likelihoods: dict[str, float] = dataclasses.field(default_factory=dict)
    summary: str = ""
    scopes: list[ScopeJudgement] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class _JointReply:
    """The joint reply so far, merged across rounds: the shared step
    assessment, each pull request's answer by slug, and per scope id the groups
    of slugs named as competing explanations of one movement — present only for
    scopes the reply assessed, and empty where it judged none competing."""

    assessment: StepAssessment | None
    answers: dict[str, _Answer]
    competing: dict[str, set[frozenset[str]]]


@dataclasses.dataclass(frozen=True)
class _Missing:
    """What one pull request's answer still lacks: offered rows without a
    verdict, and whether its summary is missing."""

    rows: tuple[str, ...]
    summary: bool


@dataclasses.dataclass(frozen=True)
class _Gaps:
    """Everything the reply so far lacks: per pull request (:class:`_Missing`),
    and the scopes whose competing groups were never assessed although more than
    one pull request is likely there (:func:`_unassessed_relations`)."""

    subjects: dict[str, _Missing]
    relations: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.subjects or self.relations)

    def scopes(self, requests: Sequence[AttributionRequest]) -> set[str]:
        """The scope ids a follow-up is asked about: those of the missing rows
        and those whose relation is unassessed."""
        rows_of = _scope_rows(requests[0])
        wanted = {row for gap in self.subjects.values() for row in gap.rows}
        return {sid for sid, rows in rows_of.items() if rows & wanted} | set(self.relations)


#: The lowest likelihood at which a pull request counts as *likely* for a
#: scope when deciding whether its relation to the others must be stated: the
#: score bands' "plausible mechanism" band. A scope where two or more
#: reach it is where "competing" and "independent" are different claims, and a
#: reply that says neither has not answered it.
_RELATION_FLOOR = PLAUSIBLE_SCORE


def _parse_round(
    content: str,
    requests: Sequence[AttributionRequest],
    *,
    wanted: dict[str, set[str]] | None = None,
) -> _JointReply | None:
    """One round's reply, or ``None`` when it is not a JSON object.

    *wanted* restricts each pull request's verdicts to the rows a follow-up
    asked for (``slug -> row ids``); the first round accepts every offered row.
    Only-echo holds per pull request exactly as in the single review.

    A scope's ``competing`` is recorded only when the reply gave one — an
    explicit ``[]`` is a judgement that no two are competing, a missing field
    is no judgement at all, and the two are kept apart."""
    data = extract_json(content)
    if not isinstance(data, dict):
        return None
    names = labels(requests)
    slugs = {label: slug for slug, label in names.items()}
    summaries = data.get("summaries") if isinstance(data.get("summaries"), dict) else {}
    summaries = {label.strip().upper(): text for label, text in summaries.items()}
    raw_scopes = data.get("scopes") if isinstance(data.get("scopes"), list) else []
    scope_rows = _scope_rows(requests[0])

    per_subject: dict[str, list[dict]] = {label: [] for label in slugs}
    competing: dict[str, set[frozenset[str]]] = {}
    for scope in raw_scopes:
        if not isinstance(scope, dict):
            continue
        sid = str(scope.get("scope") or "").strip()
        if sid in scope_rows:
            groups = _competing_groups(scope.get("competing"), slugs)
            if groups is not None:
                competing[sid] = groups
        verdicts = scope.get("verdicts")
        if not isinstance(verdicts, list):
            continue
        for verdict in verdicts:
            if not isinstance(verdict, dict):
                continue
            label = str(verdict.get("pr") or "").strip().upper()
            if label in per_subject:
                per_subject[label].append({
                    "scope": sid, "reading": scope.get("reading"), **verdict,
                })

    answers: dict[str, _Answer] = {}
    for request in requests:
        label = names[request.slug]
        own = {"scopes": per_subject[label]}
        facts = _attributed_facts(request)
        known = {f.id for f in facts}
        if wanted is not None:
            known &= wanted.get(request.slug, set())
        answers[request.slug] = _Answer(
            likelihoods=_parse_likelihoods(
                own, known, slug=request.slug, scope_rows=_scope_rows(request),
            ) if known else {},
            summary=_without_row_ids(
                one_line(summaries.get(label), _MAX_SUMMARY_CHARS), facts,
                slug=request.slug,
            ),
            scopes=list(_parse_scopes(own, request)),
        )
    return _JointReply(
        assessment=_parse_assessment(data, slug="joint"),
        answers=answers, competing=competing,
    )


def _competing_groups(
    raw: object, slugs: dict[str, str],
) -> set[frozenset[str]] | None:
    """A scope's ``competing`` entry as groups of slugs — or ``None`` when it
    is no judgement: absent, not a list, or holding any group that is not a
    list of two or more pull requests under review. Only a well-formed entry
    is read as one, so a garbled group is re-asked rather than taken for the
    judgement that nothing competes, which only an empty list is."""
    if not isinstance(raw, list):
        return None
    groups = set()
    for group in raw:
        if not isinstance(group, list):
            return None
        labels_given = [str(item or "").strip().upper() for item in group]
        members = frozenset(slugs[label] for label in labels_given if label in slugs)
        if len(members) < 2 or len(members) != len(set(labels_given)):
            return None
        groups.add(members)
    return groups


def _merge(
    reply: _JointReply, more: _JointReply, asked: set[str],
    scope_rows: dict[str, set[str]],
) -> int:
    """Fold a follow-up round into *reply*; how many answers it added (rows,
    summaries, and scopes whose relation was assessed for the first time).

    Earlier likelihoods and summaries are never replaced: they were read against
    the same window, and the follow-up was asked to stand by them. A scope's
    competing groups are the exception, for the scopes the follow-up was asked
    about (*asked*): the follow-up knows more about them — a likelihood that was
    missing — and gives them again in full, so its answer replaces the earlier
    one, including with ``[]``.

    A scope that gained a likelihood without the follow-up restating its groups
    loses its earlier assessment: that was made before the new score existed,
    and standing on it would let two likely pull requests through without their
    relation ever having been judged. :func:`_gaps` then asks for it again, or
    the review declines."""
    added = 0
    rescored: set[str] = set()
    for slug, answer in more.answers.items():
        kept = reply.answers[slug]
        for row_id, score in answer.likelihoods.items():
            if row_id not in kept.likelihoods:
                kept.likelihoods[row_id] = score
                rescored.add(row_id)
                added += 1
        if not kept.summary and answer.summary:
            kept.summary = answer.summary
            added += 1
        judged = {j.scope_id for j in kept.scopes}
        kept.scopes += [j for j in answer.scopes if j.scope_id not in judged]
    for sid, rows in scope_rows.items():
        if rows & rescored and sid not in more.competing:
            reply.competing.pop(sid, None)
    for sid, groups in more.competing.items():
        if sid not in asked:
            continue
        if sid not in reply.competing:
            added += 1
        reply.competing[sid] = set(groups)
    return added


def _unassessed_relations(
    reply: _JointReply, requests: Sequence[AttributionRequest],
    floor: float = _RELATION_FLOOR,
) -> tuple[str, ...]:
    """The scopes where two or more pull requests reach *floor* on some row
    and the reply has not said whether they compete.

    A row a pull request is not held responsible for does not count towards it,
    whatever the reply scored: that pull request can never be named a
    competing explanation there (:func:`_alternatives`), so a relation asked
    for it would answer nothing, and a missing one must not decline the
    window."""
    excluded = _exonerated_rows(requests)
    out = []
    for sid, rows in _scope_rows(requests[0]).items():
        if sid in reply.competing:
            continue
        likely = sum(
            1 for request in requests
            if max(
                (
                    reply.answers[request.slug].likelihoods.get(row, 0.0)
                    for row in rows - excluded[request.slug]
                ),
                default=0.0,
            ) >= floor
        )
        if likely >= 2:
            out.append(sid)
    return tuple(sorted(out, key=_scope_order))


def _gaps(
    reply: _JointReply, requests: Sequence[AttributionRequest],
    floor: float = _RELATION_FLOOR,
) -> _Gaps:
    """What the reply so far lacks (:class:`_Gaps`), with relations required
    where two or more pull requests reach *floor*."""
    subjects = {}
    for request in requests:
        answer = reply.answers[request.slug]
        rows = tuple(
            f.id for f in _attributed_facts(request) if f.id not in answer.likelihoods
        )
        if rows or not answer.summary:
            subjects[request.slug] = _Missing(rows=rows, summary=not answer.summary)
    return _Gaps(subjects=subjects, relations=_unassessed_relations(reply, requests, floor))


def _exonerated_rows(requests: Sequence[AttributionRequest]) -> dict[str, set[str]]:
    """``slug -> offered row ids`` it is not held responsible for
    (:data:`~k4bench.blame.attribute.EXONERATED_STATES`)."""
    return {
        r.slug: {f.id for f in _attributed_facts(r) if f.scope_state in EXONERATED_STATES}
        for r in requests
    }


def _alternatives(
    request: AttributionRequest,
    reply: _JointReply,
    requests: Sequence[AttributionRequest],
) -> dict[str, tuple[tuple[str, float], ...]]:
    """``row id -> ((slug, likelihood), …)``: for each row *request* was scored
    on, the pull requests named with it in a competing group of the row's scope
    and their likelihoods for that row — read from the final, merged answers.

    A pull request not held responsible for a row
    (:data:`~k4bench.blame.attribute.EXONERATED_STATES`) is never its competing
    explanation, whatever the reply scored it: that outranks a model's opinion
    here exactly as it does in the table
    (:func:`k4bench.blame.comment.table._likelihood`). The same holds for
    *request*'s own rows."""
    excluded = _exonerated_rows(requests)
    ids = scope_ids(_attributed_facts(request))
    scope_of = {f.id: ids[_fact_scope(f)] for f in _attributed_facts(request)}
    out: dict[str, tuple[tuple[str, float], ...]] = {}
    for row_id in reply.answers[request.slug].likelihoods:
        if row_id in excluded[request.slug]:
            continue
        rivals = sorted({
            slug
            for group in reply.competing.get(scope_of.get(row_id, ""), ())
            if request.slug in group
            for slug in group
            if slug != request.slug and row_id in reply.answers[slug].likelihoods
            and row_id not in excluded[slug]
        })
        if rivals:
            out[row_id] = tuple(
                (slug, reply.answers[slug].likelihoods[row_id]) for slug in rivals
            )
    return out


def _attributions(
    reply: _JointReply, requests: Sequence[AttributionRequest],
    floor: float = _RELATION_FLOOR,
) -> dict[str, Attribution]:
    """Every pull request's :class:`Attribution`, or ``{}`` while anything is
    still missing (:func:`_gaps`): a row without a verdict, a pull request
    without a summary, a scope whose relation was never assessed.

    The joint reading is one unit, and a part of it is not a review of the
    window. A row left to its first-pass score would set a second reading
    beside the joint one, and could not be repaired later either: the next
    night's complete review rests on the same benchmark facts, so the digest
    would refuse the edit."""
    gaps = _gaps(reply, requests, floor)
    if gaps:
        _log.warning(
            "attribute (joint): %s — still unanswered after the follow-up rounds: "
            "%s; no review for this window tonight",
            ", ".join(r.slug for r in requests),
            "; ".join(
                [
                    f"{slug}: {len(gap.rows)} row(s)" + (" + summary" if gap.summary else "")
                    for slug, gap in gaps.subjects.items()
                ]
                + ([f"competing in {', '.join(gaps.relations)}"] if gaps.relations else [])
            ),
        )
        return {}
    names = labels(requests)
    for sid, groups in sorted(reply.competing.items(), key=lambda kv: _scope_order(kv[0])):
        _log.info(
            "attribute (joint): %s competing: %s", sid,
            "; ".join(" / ".join(sorted(names[s] for s in g)) for g in sorted(groups, key=sorted))
            or "none",
        )
    out = {}
    for request in requests:
        answer = reply.answers[request.slug]
        for judgement in answer.scopes:
            _log.info(
                "attribute (joint): %s — %s %s: %.0f%% — reading: %s | mechanism: %s "
                "| supports: %s | contradicts: %s",
                request.slug, judgement.scope_id, " · ".join(judgement.scope),
                judgement.likelihood, judgement.reading or "-",
                judgement.mechanism or "-", judgement.supports or "-",
                judgement.contradicts or "-",
            )
        out[request.slug] = Attribution(
            summary=answer.summary, likelihoods=dict(answer.likelihoods),
            assessment=reply.assessment, scopes=tuple(answer.scopes),
            alternatives=_alternatives(request, reply, requests),
        )
    return out


def parse_joint(
    content: str, requests: Sequence[AttributionRequest],
    *, relation_floor: float = _RELATION_FLOOR,
) -> dict[str, Attribution]:
    """A single joint reply as one :class:`Attribution` per pull request, keyed
    by slug — or ``{}`` unless it answered everything (:func:`_attributions`)."""
    reply = _parse_round(content, requests)
    if reply is None or reply.assessment is None:
        return {}
    return _attributions(reply, requests, relation_floor)


# ── Review ────────────────────────────────────────────────────────────────────

def review_jointly(
    client: ChatClient, requests: Sequence[AttributionRequest],
    *, relation_floor: float = _RELATION_FLOOR,
) -> dict[str, Attribution]:
    """One joint review of *requests*: the first call, then up to
    :data:`~k4bench.blame.attribute._MAX_COMPLETION_ROUNDS` joint follow-ups
    for whatever it left out (:func:`_gaps`), each required to make progress.

    Every pull request in *requests* fully answered, or ``{}``: a call that
    fails, a reply without a step assessment, and anything still missing after
    the follow-ups — a row's verdict, a summary, a relation — all decline the
    whole window.

    *relation_floor* is where a pull request counts as likely for a scope when
    deciding whether its relation to the others must be stated — never above
    the comment threshold, or a competing explanation the comment would name
    could go unasked."""
    if not joinable(requests):
        return {}
    group = ", ".join(r.slug for r in requests)
    system = _joint_system_prompt(requests)
    try:
        content, finish_reason = client.complete(
            system, build_joint_prompt(requests),
            max_output_tokens=output_tokens(requests),
        )
    except Exception as exc:
        _log.warning(
            "attribute (joint): %s — LLM call failed (%s); no review for this "
            "window tonight", group, exc,
        )
        return {}
    reply = _parse_round(content, requests)
    if reply is None or reply.assessment is None:
        _log.warning(
            "attribute (joint): %s — unusable reply (finish_reason=%s, %s); no "
            "review for this window tonight; response prefix=%r",
            group, finish_reason,
            "not JSON" if reply is None else "no step_assessment", content[:500],
        )
        return {}

    for _ in range(_MAX_COMPLETION_ROUNDS):
        gaps = _gaps(reply, requests, relation_floor)
        if not gaps:
            break
        _log.info(
            "attribute (joint): %s — re-asking jointly for %s", group,
            "; ".join(
                [
                    f"{slug}: {len(gap.rows)} row(s)" + (" + summary" if gap.summary else "")
                    for slug, gap in gaps.subjects.items()
                ]
                + ([f"competing in {', '.join(gaps.relations)}"] if gaps.relations else [])
            ),
        )
        try:
            content, _finish = client.complete(
                system,
                build_joint_prompt(requests, earlier=reply, missing=gaps),
                max_output_tokens=output_tokens(requests, gaps),
            )
        except Exception as exc:
            _log.warning(
                "attribute (joint): %s — follow-up failed (%s)", group, exc,
            )
            break
        more = _parse_round(
            content, requests,
            wanted={slug: set(gap.rows) for slug, gap in gaps.subjects.items()},
        )
        if more is None or not _merge(
            reply, more, gaps.scopes(requests), _scope_rows(requests[0]),
        ):
            _log.warning(
                "attribute (joint): %s — follow-up answered nothing missing", group,
            )
            break
    return _attributions(reply, requests, relation_floor)


def output_tokens(
    requests: Sequence[AttributionRequest],
    missing: _Gaps | None = None,
) -> int:
    """The output allowance for a joint reply: the single review's, per pull
    request asked — for a follow-up, per pull request and row still missing,
    and per scope whose relation is."""
    if missing is None:
        rows = len(_attributed_facts(requests[0]))
        need = _OUTPUT_TOKENS_BASE * len(requests) + _OUTPUT_TOKENS_PER_ROW * rows * len(requests)
    else:
        need = sum(
            _OUTPUT_TOKENS_BASE + _OUTPUT_TOKENS_PER_ROW * len(gap.rows)
            for gap in missing.subjects.values()
        ) + _OUTPUT_TOKENS_PER_ROW * len(missing.relations) + (
            0 if missing.subjects else _OUTPUT_TOKENS_BASE
        )
    return min(MAX_OUTPUT_TOKENS, need)
