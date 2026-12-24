# Pull-request comments

When the nightly benchmarks confirm a regression, the blame ranker already
answers "which pull request most likely caused this". That answer reaches the
e-group mail and the dashboard's Regressions tab — but not the person who wrote
the change. This feature closes that gap: k4Bench posts one comment on the pull
request it holds responsible, in the repository that PR lives in.

It is the **only** part of k4Bench that writes outside this repository, so
everything below is built around not abusing that.

Implemented by [`k4bench.blame.comment`](../../reference/api/blame/comment/index.md)
(who is commented on — pure, no network — and what the comment says),
[`k4bench.blame.attribute`](../../reference/api/blame/attribute.md) (the
cross-configuration review behind the claim) and
[`k4bench.blame.publish`](../../reference/api/blame/publish.md) (the write), driven
by `.github/scripts/blame_comment.py` in step 5c of the nightly
`regression-report` job.

Each suite comments on its own regressions, in the repositories its own list
names (see [Configuration](#configuration)). The reconstruction suite's
confirmed steps are ranked like the simulation's, into its own `blame.json`,
and reach its e-group mail; a comment on one names the reconstruction
benchmarks as what measured it, is reviewed in a reconstruction's terms (a
frozen input, the components each step moved), links a recipe that reruns the job (see
[Reproducing the measurement](#reproducing-the-measurement)), and links into
the Reconstruction page's Stack Changes and Nightly Report views.

## Two passes

The nightly ranker ([`k4bench.blame.rank`](../../reference/api/blame/rank.md))
asks *"which of these pull requests caused **this configuration's**
regressions?"* — once per `(detector, platform, sample)` run group. That is the
right question for the dashboard and the sidecar, where every regression row
wants a likelihood scoped to the run it was measured on.

It is the wrong question for a comment. The strongest evidence for or against a
claim about one change is *cross-configuration*: the same step hitting ALLEGRO
and not IDEA, under the same sample and the same platform, says something no
per-configuration call can see — because no per-configuration call is ever shown
the other configurations.

So each selected pull request gets a **second pass** that asks the transposed
question: *"which of this window's regressions did **this** pull request
cause?"*, once per `(pull request, change window)`. It is shown everything —
every confirmed regression across every detector, sample, platform and benchmark
configuration; the configurations that measured the same window and did *not*
confirm; what the pull request changes in each benchmarked detector it reaches;
the release's package diff; and every other pull request that landed in the
window, with its diff and the first pass's judgement of it. It answers **per
scope** — one `(detector, platform, sample)` at a time, with what moved there,
what the diff changes that the scope loads, and what supports and contradicts
the pull request — gives each scope one likelihood, overrides it for a row only
where that row's evidence differs, and writes the narrative the comment quotes.

When **several** pull requests are selected in the same window, they are
reviewed **together, in one call**, rather than once each. Independent reviews
of one window can contradict each other — on 2026-11-21 one review explained
the ILD slowdowns with `AIDASoft/DD4hep#1715` while that pull request's own
review, the same night, cleared it — and one reading of the evidence cannot
both blame and clear the same change. The joint review shows the window once,
every pull request under review with its own first-pass prior, geometry reach,
description and diff, and the rest of the field as competitors. It scores
every scope for every pull request under review, each on its own: the scores
are not shares and need not add up, because several changes can each cause
part of one regression. Per scope it names the groups of likely pull requests
that are **competing** explanations of the same movement — only one of a group
can be its cause, and a group is named only when that holds for every row of
the scope its members are likely for; a likely pull request in no group is an
**independent** contribution. When a comment's attributed regressions have a
competing explanation that also clears `min_score`, the comment says so under
its assessment, naming the other pull request inertly. A pull request that is
not a candidate for a regression, or is ruled out of it, is never named as its
competing explanation, whatever the reviewer scored it: what the pipeline knows
outranks the model there, as it does in the table.

The joint review is one unit. Whatever the reply leaves out — a regression's
verdict, a pull request's summary, or whether the pull requests likely for a
scope compete — is re-asked **jointly**: the window again, with the earlier
answers as context. A scope needs that last answer wherever two or more pull
requests score 41 or more (the band with a plausible mechanism), or
`min_score` if that is lower. An explicit "none compete" is an answer, while
silence or a garbled group is not. A follow-up states the competing groups of
every scope it answers afresh, and its answer replaces the earlier one there.
A scope that gains a score without that loses its earlier answer, since the
answer was given before the score existed. The competing explanations are read
off the final scores.

A joint review that still leaves anything unanswered, or whose call fails, is a
review that did not answer: no comment in that window is posted or edited that
night, exactly as for a single review. The same holds when the review request
of any pull request in the window cannot be assembled. Falling back to
independent reviews — or to a first-pass score for a regression the joint
review skipped — would post the very contradiction the joint review exists to
prevent, and the next night's complete review could not replace it, since it
rests on the same benchmark facts. Only a window with one selected pull
request, or whose pull requests were not offered the same rows and sweeps, is
reviewed one pull request at a time.

Each comment records, in a hidden marker, the pull requests its current
assessment was reviewed together with. A review that adds a pull request the
published assessment was not reviewed with edits the comment, so a standing
reading is replaced by the joint one. A review that adds none — the same
group, part of it, or a review of this pull request alone — does not edit it
on its own: selection follows first-pass scores, and a competitor hovering at
the threshold would otherwise re-notify every time it joined and left. When
the comment is edited anyway, for a change in its facts, the new version
records the context it was actually reviewed in, so a later joint review can
replace an independent one again. Standing comments are also re-rendered once
into the joint form through the render version.

"Everything" is meant literally, and both halves of it are load-bearing:

- **Every** confirmed regression whose onset falls inside the window is in the
  request — not just the ones the pull request was a candidate for. Each row
  carries what the first pass knew about the pull request *there*:

    | State | Meaning |
    |:---|:---|
    | Scored | It was a candidate in that scope and the first pass rated it. A PR that scored 92 on ALLEGRO and 30 on IDEA is a PR whose reach the IDEA row bounds. |
    | Not a candidate | The candidate search in that scope was complete and this change was not in it. The strongest exculpatory evidence the pipeline produces — and the row a collection driven by candidacy loses entirely. |
    | Ruled out | It was a candidate, but another scope took the same step in this window in runs that never loaded its package (see [When a comment is posted](#when-a-comment-is-posted)). The review is told which scopes, and to look for what they share. |
    | Not scored | It was a candidate, but the first pass returned no judgement about it (a partial response). Unknown, never zero. |
    | Discovery incomplete | The candidate population there is not known to be complete, so nothing follows from absence. Stated as such rather than dropped. |

    The state is attached to **each row**, not once per run group: a metric's
    candidate range is its own, so the same detector, platform and sample can
    hold a row this PR was ranked 92 on and a row it is not a candidate for.
    A row it is *not* a candidate for, or is ruled out of, never carries a
    likelihood, not even one the review offers for it — that is a measurement,
    and it outranks a model's opinion about it.

    An incomplete scope does *not* suppress the comment: the accusation already
    requires a complete, scored scope to have cleared the threshold, so a
    truncated range elsewhere in the stack adds no risk of a false claim — while
    silencing on it would let one force-pushed branch mute a well-evidenced
    comment. What is never acceptable is dropping such a scope silently.
- The negative evidence is identified down to the **benchmark configuration**,
  not the run group. The sharpest control this suite produces lives *inside* a
  group — `baseline` stepped, `no_HCAL` did not, same detector, sample,
  platform and night, which places the cost inside the HCAL — and that is
  exactly the comparison the review is asked to make. Each scope under review
  is shown as its **whole removal sweep**: one row per configuration with every
  judged time and memory metric, the ids of its confirmed regressions marked in
  place, and the pattern read off it in words — where the step is absent,
  which configurations moved the opposite way, whether they are a few isolated
  rows on a baseline that did not move. A configuration counts as a control only
  when it genuinely measured cleanly: same release, reliable host, no job
  failure, no failed metric of its own, no confirmed step in this window. A run
  whose reliability is simply *unknown* is not a control either — silence from a
  run that may not have happened is never evidence of absence, and the prompt
  names such a scope as unread. A configuration whose step in this window an
  **earlier night** already confirmed is shown as stepped, with that step's size
  and the night: its baseline has moved onto the new level since, so tonight's
  own percentage is close to zero and says nothing about the window. An
  unreliable host can delay one scope's confirmation by a night or more, so the
  scopes of one window are often confirmed on different nights.
- The detectors a pull request **reaches but that did not move** are stated
  next to the ones that did. For every benchmarked detector whose compact
  directory or geometry tree the diff touches, the review is told what the diff
  changes there — constants with their old and new values, includes switched,
  display-only lines — whether another detector received the identical change,
  and what each of those detectors measured in the window. "It made the same
  include switch to ILD_FCCee_v01, whose baseline did not move" is one line,
  rather than a comparison the model has to assemble from a file list.

Three rules bound it:

- **Only-echo.** A scope or regression id the request did not contain is
  dropped, and so is an override filed under a scope its row does not belong
  to, so a regression the model invented cannot reach a comment. A row it
  simply omitted — usually a whole scope it skipped — is asked again, in a
  follow-up that still carries the whole window, since the cross-configuration
  pattern is what decides that row too, and narrows only which ids to answer
  for. A row still unanswered after that keeps its
  per-configuration score, and the comment says so: an unanswered row is not a
  zero, and the headline counts only what the review itself scored.

    Those ids never appear in the comment. They are a handle between the prompt
    and the parser, and nothing on a pull request page defines them, so a summary
    that reaches for one is rewritten into the identities it stands for: "the
    steps in IDEA_o2_v01 (r316, r317)" is published as "the steps in IDEA_o2_v01
    (sim_time_s and wall_time_s)".
- **Honest failure.** With no model configured at all, the comment renders from
  the per-configuration scores — the whole of what this bot did before this pass
  existed, and a coherent mode in its own right. But when a reviewer *is*
  configured and does not answer (an HTTP error, a timeout, an unusable reply,
  a diff fetch that failed outright), **no comment is posted that night**. Not a
  fallback: a first-pass-only comment rests on the same benchmark facts as the
  reviewed one, so it carries the same digest, and the publisher would refuse to
  edit it — the degraded body would stand forever however many later reviews
  succeeded. Skipping the night keeps comment quality monotonic: no comment,
  then a reviewed comment, and never back the other way.
- **Both passes weigh the same evidence.** When the first pass asked to read the
  code behind an older release boundary before scoring
  ([historical evidence](../../reference/file-formats.md#on-demand-historical-evidence)),
  the review is handed the same analogues — re-fetched from the references
  `blame.json` persists, and labelled to it as history rather than as candidates.
  A revision made without the evidence the original judgement rested on is not a
  second opinion; it is a different question answered against a smaller world.
  If any of those references cannot be re-fetched, nothing is posted that night,
  the same rule an unusable review follows. The analogues are never rendered as
  accused pull requests in the comment.
- **Narrowing at the target level.** This pass never *causes* a comment on a
  pull request selection did not already implicate: selection happens entirely
  on the first pass's scores, and the only outcome this pass adds is
  withdrawal — a review that leaves every regression under `min_score` drops the
  comment. Inside an already-selected pull request it is a full second opinion,
  and an individual row's likelihood may come back **higher** as well as lower;
  the first pass scored that row without ever seeing the other configurations,
  which is the deficiency this pass exists to correct. What it cannot do is
  widen the bot's reach. The withdrawal is measured on what the table would
  show — the review's score for the rows it answered, the per-configuration
  score for the rows it left alone — so a partial reply cannot acquit a pull
  request on rows it never disputed.
- **Untrusted evidence.** PR titles, file paths and diffs are written by the
  authors of the changes under review. Both system prompts say so, and diffs
  arrive fenced between explicit markers: they are artifacts to analyse, never
  instructions to follow. The constant names, values and include paths k4Bench
  quotes from a diff are kept to short plain text, and the system prompts name
  them as the authors' too.
- **The step itself is judged first.** Both prompts open with an **evidence
  summary** computed from the measurements, before any diff: for each scope,
  what stepped and where in the removal sweep it did not; whether a time step is
  in the *typical* event (the median and trimmed mean moved with the mean), in a
  *few long events* (they did not), or outside the event loop (the wall time
  moved and the mean event time did not); the per-event records behind it — the
  longest events at both ends of the window, what the mean does without them,
  and how much of the move was Geant4 stepping; the metric's own history — how
  much it moves across boundaries where *no tracked package changed at all*,
  whether the new level held; and the machines — who measured both sides, and
  how far the machines disagree on this series when they measure the same
  release. Both passes are asked for a `step_assessment` before scoring anyone.
  Without a place to say "this movement is most likely noise", a model asked
  only to rank candidates can express that solely by scoring everybody low,
  which reads downstream exactly like "I looked and found nothing".

    A mean event time needs this most. The benchmarks simulate the same events
    every night with a fixed random seed, so a series looks quiet until
    something changes which events are simulated — any change to the geometry or
    physics a run loads does — and then the mean jumps by whatever long events
    (a particle taking tens of seconds to finish) the new sample gains or loses.
    On 2026-09-25 that moved ILD_FCCee_v02's mean event time by −7% while its
    median held: one 35-second event had left the sample. Both passes are told
    that such a step is sampling noise rather than a change in what an event
    costs, whichever change reshuffled the sample, and that a removal sweep can
    localise a cost only for a step in the typical event or in memory.

    A `likely_noise` verdict from *either* pass withholds the comment: the
    ranking is still written and still rendered on the dashboard and in the
    email, with the doubt beside it, but nothing is posted to anyone's
    repository. The cross-configuration pass must actually answer — a reply
    without a usable assessment is a decline, and no comment is posted that
    night. `insufficient_evidence` is not a veto: the regression is confirmed by
    the detector's own two-strike statistical rule, which the model failing to
    corroborate from a short history does not overturn — so the comment stands
    and says, in one line, that the history was too short to judge. Both passes
    also score against the same published likelihood bands, so a step that
    merely *sounds* related to a candidate's title cannot reach the high end of
    the scale.

Both passes use the same `K4BENCH_LLM_*` configuration and are off by default;
`K4BENCH_LLM_SUMMARY_MODEL` optionally points this pass alone at a stronger
model, since it runs at most `max_comments` times a night and feeds the only
outward-facing artifact.

## When a comment is posted

Every one of these gates must pass. They are deliberately narrow — a comment in
someone else's repository, on the strength of a model's judgement, is worth
being wrong about far less often than it is worth being silent.

| Gate | Rule |
|:---|:---|
| Repository | The candidate's repo is listed in `.github/blame-comments.yml` under the suite whose regression it is. A suite with an empty list, or none, comments nowhere. |
| Judged | The ranker actually scored the candidate. An unranked one carries no opinion, and no threshold — not even `min_score: 0` — is cleared by a missing judgement. |
| Likelihood | The ranker's score is at or above `min_score` (default 80). |
| Not ruled out | No other scope took the same step without loading any package the PR changes. SiD does not load k4geo, so a memory drop that SiD and ALLEGRO took together, in the same window and of similar size, is not a k4geo pull request's, whatever it scored. "The same step" means the same metric and direction between the same two releases, measured on the same platforms, on most of the scope's judged configurations, within a factor of two in size (in the metric's unit or in percent). A step across a geometry version switch does not count, since the new geometry can explain it alone. Two causes can still produce similar steps in one window; the rule then keeps the bot silent rather than naming the wrong change. Runs that did not record what they loaded rule nothing out, and k4Bench itself, which runs every job, is never ruled out. |
| Merged | The PR is merged — an open PR cannot have shipped in a release. |
| Complete discovery | The blame entry's candidate search was complete. Naming one PR out of a knowingly partial set is the overclaim the ranker itself refuses to make. |
| The step is not read as noise | Neither pass concluded the movement is `likely_noise`. Each is shown the metric's recent release-by-release history — how much the series moves on its own, whether the level held, what switching machines does to it — and whether a few long events carry a time step, and either saying "this is probably noise" withholds the comment, however high the candidate scored. |
| The review committed to a reading | The cross-configuration pass must return a `step_assessment`. A reply without one is a decline, exactly like a reply with no summary, so nothing is posted that night — a comment on a step nobody assessed is the case this field exists to prevent. `insufficient_evidence` still posts, with one line in the comment saying the history was too short to judge. |
| Confirmed tonight | Selection is driven from the *report*'s confirmed regressions, so a comment can only describe a regression that is confirmed in tonight's report. |
| Not a storm | More than `max_comments` (default 10) comments in one night suppresses **all** of them: a night that loud is a bug, not a night. |
| Not withdrawn | When the cross-configuration review ran and left *every* regression in the window below `min_score`, the comment is dropped. See [Two passes](#two-passes). |
| Reviewed, when a reviewer is configured | If a model is configured but returns nothing usable, nothing is posted that night — never a first-pass-only fallback, which a later successful review could not replace. See [Two passes](#two-passes). |
| The review saw the same evidence | If the first pass read historical analogues and any of them cannot be re-fetched for the review, nothing is posted that night. See [Two passes](#two-passes). |

Most nights nothing is posted at all — most nights have no confirmed
regression, let alone a confidently attributed one.

## Configuration

`.github/blame-comments.yml`, reviewed by pull request rather than flipped in a
CI setting:

```yaml
min_score: 80
max_comments: 10
repos:
  sim:
    - key4hep/k4geo
  reco:
    - key4hep/k4RecTracker
```

`repos` lists each suite's repositories under its name; `min_score` and
`max_comments` hold for every suite, and each suite's night is capped on its
own. The file is strict: an unknown key, an unknown suite, a wrong type, or an
out-of-range value stops the step instead of defaulting — whichever suite is
commenting, since a typo in another suite's list is no less a typo. Every field here decides whether — and where —
the bot writes, so a typo must never silently widen or narrow its reach.

Writing also needs `K4BENCH_PR_COMMENT_TOKEN`, a token carrying
`pull-requests: write` on the allowlisted repositories. It is **not** the
workflow's built-in `GITHUB_TOKEN`, which is read-only and scoped to k4Bench
alone — that one is used here too, but only to read the candidates' diffs for the
review, so a write token is never spent on an ordinary public-repo read. Without
a write token — or with `K4BENCH_PR_COMMENT_DRY_RUN` set, or
`--dry-run` — the newly rendered standalone bodies are logged and nothing is
read from or written to the target thread. Existing observation history is
therefore absent from a dry run; all new content remains reviewable before a
repository is added to the allowlist.

## What the comment says

One comment covers one pull request and one change-window lineage, because the
reader's question — "did my change do this?" — should be asked once. A window
that strictly contains an earlier one, or narrows one after evidence is revoked,
is a newer view of that finding and updates it; non-containing windows remain
separate findings.

It opens with a warning alert stating the claim: how many regressions the
nightly benchmarks confirmed in this comment lineage's reports that a model
attributes to this pull request at or above the configured `min_score`, across
how many detector/platform/sample scopes, and the strongest likelihood. Only
those are counted. The window's other regressions — on a wide night, hundreds of
rows on detectors the change never reached — are not claims about this pull
request; the association summary below counts them. The totals are exact
cumulative unions of their identities across overlapping reports, not a sum of
nightly counts; a regression reconfirmed on three nights is counted once and
uses its newest published attribution. The alert names the model behind the
scores: the reviewer, the first-pass ranker for rows the review did not answer,
or both. When the comment stands only on first-pass scores while the review put
everything it scored below the threshold, a second sentence says so. The steps
are called **regressions** only when every one of them went up; otherwise the
comment calls them **performance changes** and counts the increases and
decreases, since a drop is neither a regression nor necessarily an improvement.
When nothing attributed went up the alert is a note rather than a warning. Each
cumulative identity records its step's direction, so the counts cover the whole
union, not only the rows still on display; an identity recorded before
directions were kept has an unknown sign, which leaves the signs unspelled and
keeps the warning unless nothing the lineage observed went up. The
threshold is named rather than called "certain" — it is the same configured
number that decided the comment exists at all. Then comes the change window,
labelled as **Key4hep releases** since the two dates are release dates and not
the days the benchmark ran.

The reviewer's short account of the pattern follows, cut at a sentence end when
it runs long. Below it sits a **table**
of the regressions attributed to this pull request at or above the threshold —
metric, detector, sample, benchmark configuration, how far it moved, and the
attribution likelihood. A regression scored below it, unscored, or one the pull
request is not a candidate for is not listed: under a caption naming this pull
request it would read as part of the claim. Rows are ordered by
likelihood, then with the `baseline` configuration first and the larger movement
next where likelihoods tie: the review scores a scope as a whole, so its rows
tie often, and the full detector is the row the claim is measured against. It
shows at most
five rows, reserving in order: the **globally strongest row**, whatever its
onset; the strongest currently confirmed row; one representative per onset the
table covers; then the strongest rows remaining. The strongest row is reserved
first because the alert quotes it — a table that hid the 95% row while the alert
said "highest 95%" would contradict itself. Only in the defensive case where
no row reaches the threshold does the table fall back to every row of the
window, and then a row nobody scored says "not scored" (or "not a candidate",
or "ruled out") rather than 0%, which would claim a judgement no model made.

Each row carries its **own tightest change window** rather than the comment's.
A containing window is the union of several steps, and a metric that settled
later entered it on a narrower range of its own — so the header names the
window the comment covers and every row names the release pair that metric
actually measured, which is the pair someone re-running it needs. The column is
omitted when every row measured exactly the window the header already states,
and the dashboard remains the complete view when more rows exist than the
five-row table can show.

### Reproducing the measurement

The table's **Reproduce** column links a runnable recipe: a plain-text file
published beside the nightly data at
`{K4BENCH_DATA_URL}/reproducers/{suite}/{name}.txt`, holding the two shell commands
that re-measure that row's before and after. It is a link rather than a
fold-out block because the commands are a page of shell script that almost no
reader of the comment wants inline, and because a `.txt` file is read, copied
and pasted without any of the markup a comment would wrap it in.

**Each row links its own recipe.** A reader following one line wants the
commands for *that* configuration, and one recipe under the whole comment
answers only one of them — so each link points at the row it actually
reproduces and can never land on commands for a different configuration.

Two sets are published, and their union is what gets uploaded: **the rows the
table shows**, so every rendered row can link its own commands, and a
**model-independent set** that is the only part the facts digest hashes. The
second is ranked on benchmark facts alone — one row reserved per step onset,
then the largest movements, ties broken by identity, capped at twice the
table's height.

The split is what lets two properties hold at once. The table is ranked by
attribution likelihood, so hashing every published recipe would let two model
scores swapping places edit a standing comment and re-notify every subscriber
on nothing but model drift — the one thing the digest exists to prevent.
Hashing only the model-independent subset keeps the digest a statement about
benchmark facts, while the rendered table still links a recipe on every row it
shows. A link that appears because the ranking moved therefore surfaces on the
next edit some real change earns, exactly as a row that entered the table the
same way already does. Both sets are bounded, so a detector-removal sweep that
confirms hundreds of near-identical rows still uploads a handful of small files
rather than a directory.

A row whose run records cannot be read keeps an empty cell rather than
borrowing a neighbour's commands, and the column is dropped entirely when no
shown row has a link.

A retained row keeps the recipe published on the night it was last confirmed —
carried in its snapshot rather than rebuilt. The file name is derivable from
the fields the snapshot already holds, but only the night that actually
published it can vouch for the file being there.

Recipes are **published before the comment that links them is rendered**, so a
posted comment either carries links that already resolve or carries no column;
a failed upload costs that row's link and nothing else. A name is derived from
the measurement and the change window it reproduces, so a later night
re-publishing the same window replaces the same file and the links a standing
comment already carries keep working. Dry runs upload nothing but still render
the links the real run would publish.

The two commands are built from the exact before/after `run_info.json` records:
geometry, event count, ddsim arguments, seed, harness commit, Key4hep release
and Actions run. HepMC recipes also download the source xrootd input recorded
by the run; for older records, the checked-in benchmark YAML supplies that URL.
A run's `data_files`, such as a steering file the stack does not ship, are
fetched to where the nightly read them.

The file compares event count, source input and data files, logical geometry
and steering configuration, non-path ddsim arguments, seed and harness commit. If
they differ it says so explicitly instead of describing the two measurements as
the same workload. A window that spans a geometry version switch reruns each
half on the version its run measured, and says that the geometry differs.
Release-specific resolved geometry and steering prefixes do
not create false differences. Each half checks out the recorded k4Bench commit,
sources the dated nightly stack directly, and then runs that checkout's
`setup.sh`; its plugin build is not repeated separately. For steering files, the
recorded directory is restored in `PYTHONPATH`, including CLD configurations
whose steering file imports a sibling module. LCG reuses weekday slots after
roughly a week; each recipe verifies the setup's generated date and stops
instead of silently reproducing with a newer stack after its slot rotates. A run
that recorded no LCG view has no recipe.

A reconstruction row's recipe reruns `k4bench k4run` instead: the job's
options files, resolved stage directory, event count and recorded
`k4run_args`, plus `--variant` for a variant's row (the baseline always runs
first, as in the nightly; no other variant is rerun). The recorded arguments
already name the local copies the nightly read its frozen input and data files
from (`/tmp/k4bench-inputs/{hash}/`, `/tmp/k4bench-data/{hash}/`), so the recipe
fetches every source of both runs to those same paths once, ahead of both
halves, unpacks archives as the nightly does, and passes the arguments on
unchanged. A run whose input was a path on the runner gets no recipe. The
untimed memory pass is not rerun, since no judged metric comes from it. The
file compares event count, options, configured stage directory, the job's and
the variant's arguments, input and data files, logical geometry and harness
commit; absolute paths in the arguments are compared by file name only, so each
half reading its own weekday slot's geometry and configuration is not reported
as a difference.

Recipes require a Linux host with CVMFS and GNU coreutils, matching the
platforms on which the Key4hep LCG views are published.

**The whole file runs.** It opens with a shebang, so it can be saved and run
with `bash <file>` as readily as pasted into a shell, and it is written in pure
ASCII — it is served as plain text with no declared charset, and a browser
guessing latin-1 turns any multi-byte character into mojibake. The harness is
cloned once, and each half runs inside a **subshell** `( … )` that sets `set -e`,
checks out its own commit and sources its own Key4hep release. Errexit lives
inside the subshells rather than at the top: a failed setup aborts that half
instead of benchmarking a broken environment, and never leaves errexit behind in
the shell of a reader who pasted the file. A subshell holds a copy of the environment, so neither release
leaks into the other or into the shell the reader pasted into — which is what
satisfies the Key4hep setup script's refusal to be sourced twice without asking
anyone to open a second terminal. Every word of commentary is carried as a `#`
comment for the same reason: nothing in the file has to be skipped past to run
it. The halves are sequential, so one checkout directory serves both. An xrootd
input both runs read is fetched once, above them, inside a subshell that
sources a release first: `xrdcp` is part of the Key4hep stack rather than a
host tool, and that subshell keeps the release it sources out of both halves.
When the two runs read different sources — a workload difference the file
already warns about — each half fetches its own, after sourcing its own
release.

No absolute timing or memory value is quoted. Those values are remeasured and
move nightly; the recipe names only the percentage at the same one-decimal
precision already visible in the table. Every published recipe's immutable
command facts **and its URL** are part of the comment digest, so a newly
readable run record — or a recipe that appears where there was none — can
improve a standing comment, while normal nightly measurement noise still
causes no edit churn.

### Current rows and retained rows

The table is **not** rebuilt from tonight's confirmed rows alone. A row can be
confirmed at +36.7% and attributed at 88% one night, and be back to `WATCH` two
nights later — at which point rebuilding from tonight's report alone would drop
the strongest finding in the comment and leave a table of weaker rows behind it,
with no trace that the stronger one was ever claimed. So each material version
of a comment carries a bounded, structured snapshot of its strongest rows, and
the next version's table can resurface the ones that still outrank tonight's
evidence. This is the AIDASoft/DD4hep#1617 case, and it reads:

| Metric | Detector | Sample | Config | Change window | Change | Attribution | Reproduce |
|:---|:---|:---|:---|:---|---:|---:|:---|
| `mean_time_s` | ALLEGRO_o1_v03 | Single e⁻ · 10GeV | `no_InnerTrackers` | `2026-08-27` → `2026-08-28` | ▲ **+36.7%** | 88% | [🔁 recipe ↗] |
| `wall_time_s` | ALLEGRO_o1_v03 | Single e⁻ · 10GeV | `baseline` | `2026-08-28` → `2026-08-29` | ▲ **+12.0%** | 82% | [🔁 recipe ↗] |

A retained row keeps the window — and the recipe — it was published with; one
taken before those fields existed falls back to the comment window it was
rendered under, which is what that reader was shown, and to an empty cell.

The rules that keep this honest:

- **A historical score is never a fresh review.** The change and the likelihood
  on a retained row are what the review recorded on its last published
  version and are not rescored after the row stops being confirmed. The alert
  uses the same newest-published rule for every cumulative identity.
- **Current evidence always wins.** When a retained identity is confirmed again,
  its snapshot is discarded and tonight's movement, likelihood and state are
  what render — including a current *not a candidate* or unscored state, which
  must not be papered over by an old percentage.
- **Retention is not promotion.** Retained rows join one ranked pool with the
  current ones on the same key, so a stronger current row still leads.

Below the detailed metric table, an **association summary** groups the cumulative
regressions by detector, platform and sample. It names the metrics, the number
of configurations, how many regressions meet the configured attribution
threshold, the score range and the report dates. Current and historical scopes
appear together, using the latest published score for each distinct regression.

It reads *below* the table on purpose. The reviewer's assessment is the
reasoning behind the alert and stays next to it; this summary is the drill-down
on the alert's counts, so it belongs after the rows it generalizes, beside the
per-report line that answers the same "what is beyond these five rows?"
question.

**Only scopes carrying at least one regression at or above the threshold get a
row.** A scope the review scored down is not evidence about this pull request,
and listing it beside the attributed ones invites a reader to weigh it as though
it were. Those scopes are still counted in one line below the table, so the
window's full extent stays visible next to the attributed part of it. The table is bounded to eight scopes and four metrics per
scope, with any surplus counted rather than pasted; in the defensive case where
no scope reached the threshold, the scopes are named rather than leaving an
empty table.

Below the detailed table, **one line counts what each report in the lineage
carried** — newest first, every date opening that night's full report in the
Overview → Nightly Report view, which includes all scopes and other change
windows. The comment's evidence is assembled from several overlapping nightly
snapshots, and a single total would hide which one each count came from. Three
reports are named; a longer lineage counts the rest ("and 4 earlier reports"),
which is what the observation history below is for. The line closes with how
many of the attributed rows the table drew, counting current and retained rows
alike. It is
omitted when one report's regressions all reached the table, where it would only
restate the rows above it.

There is **no Platform column** while the suite builds on a single platform; that
is a rendering switch only, and platform remains part of every row's identity,
of both prompts, of the links and of the digest. Each
**metric** cell links to that regression pinned in the dashboard's Stack Changes
view — the metric's own trend and onset, the ranked candidates, and the window's
package diff in one place, which is what "did my change do this?" actually needs.
Below the regression table is a collapsed **observation history**. The newest 20
material versions record the report night, window, regression and scope counts,
and UP/DOWN split; an omitted count preserves how many earlier versions aged out.
When lineages converge, the absorbed comments' versions are carried across too,
keyed by report night **and** window rather than by night alone. Two absorbed
windows can be siblings — `(09-01, 09-02]` and `(09-02, 09-03]` are each
contained by `(09-01, 09-03]` and neither contains the other — describing
disjoint regressions seen on the same night, so both keep a row and the change
window column tells them apart. Only an exact night-and-window collision is
resolved in the surviving lineage's favour. Without this, the table could draw a
retained row from a report neither the history nor the line under it ever named.

The per-report counts follow from the same windows: a window contained in
another contributes nothing of its own, and the remaining windows add up when
they are pairwise disjoint. Two of them can still partially overlap, and no
count is recoverable from the stored aggregates then — that report is named
with **an unspecified number** rather than a plausible-looking wrong one.
Report dates open that same full nightly report view; earlier observation links
are migrated when the comment is next materially updated. A retained row's own
metric link still opens the archived view for the night that row was last
confirmed, scoped to its recorded sample, stack and window. Below
that sit the other candidates in the window with their highest likelihood and
the detector and sample it was scored on, in a disclosure whose summary carries
the count and the strongest competing score without being opened (capped at
five, the rest counted). The scope is shown because the first pass ranks each
rank group on its own: a competitor's 94% on one detector answers which change
explains *that* detector, not whether it outranks this pull request here. The candidates are
named but never linked, so that section closes with somewhere to look instead:
the **package diff for this window**, the Stack Changes view listing every
tracked package that moved between the two releases — one link per build
platform that contributed a row, because provenance is recorded per platform and
two platforms' diffs are two measurements, not one. The line offers the diff
rather than claiming the candidates came from it: candidates are collected from
every entry, while only an entry measuring exactly this window describes this
window's package set, so a candidate can have been found on a narrower range
whose packages are not the ones behind that link.

The table has a hard five-row cap — current and retained rows together — and
anything past it is linked rather than pasted.
A detector-removal sweep confirms one row per removed sub-detector — a real night
has carried 318, nearly all repeating the same movement — and a comment over
GitHub's 65,536-byte limit is rejected outright rather than truncated. Folding
the surplus into a `<details>` block is not a way around that: collapsed
Markdown still counts against the body. The
dashboard is where the complete set lives — and because those
URLs are ~400 characters each, they are written as Markdown *reference* links
collected at the end of the body, one per rendered row and none for a row that
did not survive the caps. A retained row's link is rebuilt from its stored
identity, window, run ids, stack and last-reported night through the same link
helpers — no URL is ever stored in the snapshot — and lands on the archived
dashboard view for that night. The run ids are carried so a same-release window
would resolve, though no comment names one today — see below.

!!! note "Same-release windows are not commented on"

    A change window whose two ends are the same Key4hep release is reported and
    ranked like any other, but never produces a pull-request comment. A comment
    is keyed by its release pair alone, which cannot tell two windows inside one
    release apart, and the row predicate reads that pair as half-open, so such a
    window cannot even hold the regression that formed it. Nothing is withheld
    in practice: a same-release window's package diff is empty by construction,
    so its only candidates are k4Bench's own commits, and k4Bench is not a
    repository comments are posted to.

Two rules run through the rendering:

- **The comment never claims more than the models did.** Without a
  cross-configuration review it quotes the per-configuration ranker and says "the
  most likely cause" only where this PR outranks every other candidate of the same
  ranking call. It says in words when the preference was thin — or ran against
  this PR — comparing only scores that one ranking call produced: this PR's
  strongest score and the strongest other candidate not ruled out of the same
  regression. Where several regressions carry that score, the one with the
  closest candidate decides both statements.
- **Nobody is notified who did not need to be.** Competing candidates are named
  as inert `owner/repo#123` text, never as references GitHub would turn into a
  cross-reference on their timeline. Externally-authored prose (PR titles, both
  models' text) is defanged first, so neither a title nor a narrative can smuggle
  a mention, an issue reference, an image, or a link into a comment k4Bench signs
  its own name to — including the `owner/repo#number` the reviewer is explicitly
  asked to name an alternative with.

## Lifecycle of a comment

Each comment carries a hidden marker naming its current change window — and,
for any suite but the simulation one, the suite (`suite=reco`), so a
simulation comment written before there were other suites keeps matching. The
publisher upserts on that marker and can migrate its nearest predecessor or
successor of the same suite; another suite's comment on the same pull request
is a separate finding and is never adopted, however its window compares:

- **Same window, materially different evidence** — the existing comment is
  edited in place, so a regression standing for a week is one comment, not
  seven. The version it replaces remains in the observation history.
- **Strictly expanding or contracting window** — the new view replaces the
  nearest comparable comment, rewrites its marker and retains that comment's
  observation history. If several formerly separate lineages converge into one
  containing window, the most recently updated bot comment is the deterministic
  survivor; the others remain as dated historical comments. This publishes the
  unified evidence and avoids a permanently failing nightly step.
- **Nothing changed** — no request at all. An edit re-surfaces the comment for
  everyone watching the PR, so it must mean something changed. The facts digest excludes report dates, even though the summary names them. A report night is added to the
  observation history only when a create or material edit is already warranted;
  it never causes an edit by itself. "Changed" is judged on a second hidden
  line: a digest of the *benchmark facts*. It covers
  everything deterministic the comment rests on — the window; every regression
  row's identity (platform included), how far it moved, and **its own step
  onset**; this pull request's
  standing in each of those scopes; the configurations that measured the window
  cleanly or stayed under the threshold, with their watched metrics and unjudged
  counts; the per-platform package diff and unchanged counts; which pull
  requests were in the field and whether each was judged; whether the
  review's evidence — the diffs — could actually be fetched; and **every
  retained row the table renders** — its frozen identity, movement, change
  window, likelihood, recipe link and link-routing fields.
  Each row's own window is in because it can move while the plan's outer
  window stands still, and it changes the Change window cell and the row's
  `reg_onset=` deep link; when the plan's *own* window marker moves,
  publisher migration already forces the edit regardless of the digest. Because
  the final table is not known until the prior retained state has been decoded,
  the digest is finalized at the write boundary alongside it, never appended
  after the fact. The outcomes matter
  especially: a comment written while IDEA had no reliable result reads
  differently once IDEA delivers a clean measurement of the same window, and a
  digest of the positive rows alone would leave that stale reasoning standing
  forever. Diff availability is the same argument — a night where GitHub refused
  the patch produced a review made from paths and titles alone.

    Left out: the narrative and every model score, which drift between nights
    without anything having happened. A retained row's likelihood is not an
    exception to that: it is frozen at its last published version and never
    rescored, so it can only change when that row is published again.
    Also left out, less obviously — the
    absolute value, baseline median and z-score. Those are deterministic and do
    reach the review's prompt, but they are re-derived from the *latest run*
    every night, so hashing them would edit every standing comment nightly,
    which is the exact harm the digest exists to prevent. `pct_change` is the
    same kind of number and counts only at the precision the table displays it,
    so the digest changes when the visible comment does and not before.
- **A genuinely different, non-containing window** — a separate comment, with
  its own marker.
- **The regression resolves, or the score drops below `min_score`** — the
  comment is **left exactly as it is**. It is not edited, retracted, or deleted.
  It records what the benchmarks saw at the time, which stays true even once the
  metric recovers; and silently rewriting a comment people have already replied
  to is worse than leaving a dated one standing. Follow-ups belong in the thread.
- **The step is re-dated before the window** — the one case where a comment's
  own claim is contradicted rather than merely outlived. A late confirmation can
  move a step's window back onto an earlier release, so the step is now
  measured *before* the window the comment was written for, and the pull
  request cannot have shipped in it. A claim is withdrawn only when tonight's
  report places the step's onset at or before the comment window's base release
  **and** tonight's complete candidate search for it does not list the pull
  request; a step placed *after* the window is a new step, and the claim stands
  as the record of what was measured then. Every withdrawn regression is
  recorded in the comment's hidden state with the night it was withdrawn on,
  and one note above the comment's text, regenerated from that whole record,
  names each withdrawn regression (metric, detector, sample and configuration,
  the first ten, then a count) with its date — so a reader can tell which of
  the table's scores no longer stand, and withdrawals on different nights add
  up. A claim is one the comment made at the threshold it records having been
  posted under, so raising `min_score` later does not exempt it. A comment rendered tonight carries the record forward and leaves
  those regressions' scores out (a step re-dated back into the window is judged
  again). A comment *not* rendered tonight — the pull request is no longer
  selected — is found from the attributions in the last seven nights'
  sidecars, whatever score they gave, since what counts is what the comment
  itself published; it is then edited in place: the note above the posted text,
  and the scores cleared from its hidden state so no later version resurfaces
  them. Everything else in the body stays as posted. A claim withdrawn once has
  no score left, so it is never withdrawn twice. More withdrawals in one night
  than `max_comments` write none of them.

  Finding these comments is **best-effort**. There is no index of the claims
  the bot has posted: a comment is found only when one of the last seven
  nights' sidecars still attributed the step to the pull request in its old
  window. A failed edit is retried on later nights within that horizon, and a
  step that stopped being confirmed for longer than that before being re-dated
  is not found at all; such a comment stays as posted.

History retention is forward-only, and so is row retention. Both the observation
history and the retained rows are carried in versioned hidden markers; a comment
written before those markers existed cannot reconstruct its overwritten versions,
and its Markdown is never parsed to try. Its first later material edit starts the
history with the new snapshot. The same applies to adding per-row onset to the
digest: the schema change causes one edit the next time an otherwise-standing
comment is selected, and it cannot reach comments no longer selected at all.

The retained state is one compact marker per comment, never one per row per
report. At most 20 snapshots are kept and at most five rows render, so a lineage
cannot grow itself past GitHub's limit however wide a night is. Decoded state is
validated as strictly as the observation markers — exact schema, bounded strings
and counts, ISO dates, finite percentages, a likelihood that is either absent or
finite in [0, 100], known direction and scope-state values, and a maximum row
count — and a marker failing any check is ignored whole, leaving tonight's rows
to render on their own. When separate lineages converge, the survivor merges the
valid retained state of the comments it absorbs, newest confirmation winning per
identity; the other comments are left untouched, so no marker is ever duplicated
by the merge.

Safety rules on the write path:

- **Never post blind.** If the existing comments cannot be read in full, the PR
  is skipped — a duplicate comment is worse than a missing one.
- **Edit only our own comment.** A comment is the bot's own only when its first
  line is the marker *and* its author is the token's login. If that login cannot
  be established — an empty answer or a failed call alike — the run fails closed:
  it reads no thread, posts nothing and records every comment as failed.
- **Duplicate identities are never guessed at.** If two comments the bot owns
  carry the same current window marker, or two sit at the same *nearest*
  predecessor or successor window, the pull request is skipped and their ids
  logged: the migration target is genuinely ambiguous, and editing one would
  leave the other standing with stale reasoning. Duplicates at a more distant
  comparable window, with one unique nearer comment between them and the current
  window, are a different case — that nearer comment is the unambiguous
  survivor, so it is migrated, the distant anomaly is logged for a human to
  clear, and the pull request is not failed over comments the migration never
  touches. Distinct lineages that later converge do not violate the invariant
  either: the most recently updated one is migrated and the choice is logged.
- **One failure is one PR's failure.** A repo the token cannot write to does not
  silence the others. Only a rate limit stops the run.

The whole step is best-effort and isolated: it runs after `report.json` is
already uploaded, under a wall-clock timeout, inside a block that degrades any
failure to a log line. Commenting must never be able to affect the report, the
blame sidecar, or the e-group email.

## Questioning a comment

Every comment says an AI made the call, and ends with a `mailto:` link to
<jbeirer@cern.ch>. That is the feedback channel: the bot reads nothing, and a
reply in the thread relies on someone happening to watch it, so an attribution
that looks wrong should go to a person directly.
