# Reports and PR comments

After the benchmarks, `regression-report.yml` runs once for each suite. It judges the night, looks for responsible
pull requests, sends an email if a regression was confirmed or a job failed, and may comment on a pull request.
[Investigate a regression](../guides/regressions.md) describes the result from the reader's side.

## Report

`reports/{suite}/{night}/report.json` holds one group for each detector, platform and sample, and in it one verdict for each
configuration and metric. The fields are defined and documented in `k4bench/regression/models.py`, the rules in
`k4bench/regression/engine.py`. For anyone reading the file:

- `severity` is `OK`, `WATCH`, `CONFIRMED`, `FAILURE` or `UNKNOWN`. For `UNKNOWN`, `unjudged` gives the reason:
  `insufficient_history`, `unreliable_host`, `machine_change` (first release on a new CPU model) or `reported_only`.
- `run_id` is the date of the run, `run_date` that of the **Key4hep release**. Two releases can be measured on one date, so
  use both to identify a run.
- `last_accepted_run_date` and `onset_run_date` are the window: the last release before the step and the first after it.
- Confirmed verdicts carry their evidence: `history`, and `region_deltas`, `event_profile` or `component_deltas`.
- A missing field means *not known*, never *unchanged*. Older reports lack newer fields.

A missing run is reported as `no run uploaded for …`. `not judged: …` means something else: the store could not be read, so
the run may be fine. If too much of the store is unreadable, no report is published and the job fails. Run it again later.

`summary.json` is a small extract for views that compare many nights. If you replace a report by hand, write it again:

```bash
python -m k4bench.regression.summary reports/sim/*/report.json
```

## Responsible pull requests

`blame.json` lists, for each confirmed regression, the packages that changed in its window and the pull requests merged
there. A language model rates each from 0 to 100. The model sees the measurements, the unaffected configurations, and the
description and diff of each pull request.

- Packages that the benchmark did not load are left out.
- `ruled_out_by` names other detectors that took the same step without loading the package.
- `external_changes` lists changes with no pull request to blame, such as a new ROOT or Geant4.
- `assessment` says whether the step looks real (`real_change`, `likely_noise`, `insufficient_evidence`).
- A list of candidates that is known to be incomplete is not rated.

The model is set by `K4BENCH_LLM_URL` (any OpenAI-compatible endpoint), `K4BENCH_LLM_MODEL` and `K4BENCH_LLM_API_KEY`. Without
them, candidates are listed but not rated. `K4BENCH_LLM_HISTORICAL_DIFFS=0` stops the model from asking for older pull requests
to compare with.

## Comments on pull requests

This is the only place where k4Bench writes to other repositories, so it stays silent when in doubt. A comment is posted
only if

- the repository is listed in `.github/blame-comments.yml` for the suite;
- the regression was confirmed in tonight's report, and the pull request is merged;
- all pull requests in the window were found, and this one is not ruled out;
- its rating reaches `min_score`, also in a second review that sees all detectors together;
- neither review considers the step noise;
- there are no more than `max_comments` that night. Otherwise none is posted.

```yaml title=".github/blame-comments.yml (shortened)"
min_score: 70
max_comments: 10
repos:
  sim:
    - key4hep/k4geo
  reco:
    - key4hep/k4RecTracker
```

Unknown keys or suites are errors. To add a repository, list it here and give the token in `K4BENCH_PR_COMMENT_TOKEN` the
permission `pull-requests: write` there. Without the token, or with `K4BENCH_PR_COMMENT_DRY_RUN` set, comments are only
written to the job log, so you can read them first.

There is one comment for each pull request and window. It is edited when the measurements change, but not when only the
model's wording does. It stays when the regression disappears. If the step turns out to be older than the window, a note
at the top withdraws the claim. If the existing comments cannot be read, nothing is posted.

The rules are in `k4bench/blame/comment/selection.py`, the text in `render.py` next to it.
