# Investigate a regression

Every night k4Bench compares the FCC detectors and SiD with their own recent history and reports what
changed. This page follows one real finding from the report to its cause.

If k4Bench commented on your pull request, start [here](#k4bench-commented-on-my-pull-request).

## Read the finding

On 2 December 2026 the report confirmed a step for ALLEGRO:

| Metric | Baseline | Now | Change | Window |
| --- | --- | --- | --- | --- |
| Peak virtual memory | 5861 MB | 6995 MB | +19.3 % | releases 2026-11-26 → 2026-12-01 |

The **window** is the most useful part. The last release with the old value is that of 26 November, the first with
the new one that of 1 December. The cause is something that changed between these two releases.

[Open this report](https://k4bench-dashboard.app.cern.ch/?tab=Regressions&detector=ALLEGRO_o1_v04&platform=x86_64-el9-gcc16-opt&sample=single_e-_10GeV&stack=key4hep-2026-12-02&run=2026-12-02&releases=key4hep-2026-11-20..key4hep-2026-12-02&report=2026-12-02)
in the **Regressions** section of the dashboard. Selecting a finding shows its history, the window and the pull requests merged
in between.

## Look for the same step elsewhere

Before reading any code, check who else is affected:

![Peak virtual memory of four detectors: all rise on 1 December and fall on 12 December](../assets/figures/memory-history-light.png#only-light){ width="760" }
![Peak virtual memory of four detectors: all rise on 1 December and fall on 12 December](../assets/figures/memory-history-dark.png#only-dark){ width="760" }

*Nightly runs with single electrons, November and December 2026.*

All detectors gained 1.1 to 1.4 GB on the same night. For ALLEGRO the step was also the same, whichever
subdetector was removed. That makes a change in one geometry very unlikely, and points to software that all of them
load. SiD narrows it further: its geometry does not come from k4geo.

The overview of all detectors is under **Overview → Regression Status**.

## Find what changed

[**Stack Changes**](https://k4bench-dashboard.app.cern.ch/?tab=Stack+Changes&detector=ALLEGRO_o1_v04&platform=x86_64-el9-gcc16-opt&sample=single_e-_10GeV&stack=key4hep-2026-12-01&run=2026-12-01&from=2026-11-26&to=2026-12-01)
compares the two releases. 37 packages had changed, but this benchmark loads only two of them: podio, and
ROOT, which went from 6.40.04 to 6.42.00.

ROOT was now the main suspect, but not yet the cause. What settled it was a test of that change alone:
importing DDG4 in Python took 2.9 GB of virtual memory with the new ROOT, and 0.9 GB after a correction to its
Python bindings. When the correction reached the nightlies on 12 December, 0.8 of the 1.1 GB came back.

This order works for most regressions: window, who else is affected, what changed, then **one test that
changes only the suspect**.

## Reproduce it

Source the release before the window and the one after it in two separate shells, and run the same
benchmark in both. [Compare detector configurations](compare.md#two-key4hep-releases) shows how. Nightly builds stay on
CVMFS for about a week, so do this soon.

To see whether it is your own change, keep the release and run with and without it.

## k4Bench commented on my pull request

The nightly benchmarks confirmed a regression, and your pull request was merged in its window. A language
model compared all candidates with the pattern of affected detectors and rated yours as a likely cause.

**The measurement is solid; the attribution is a well-informed guess.** The table in the comment tells you what
moved, where, and between which releases. The percentage is the model's confidence, not a measured probability.

1. Does it make sense? Your change should be loaded by the detectors listed, and be able to affect the metric.
2. Follow **Reproduce** in the table. It links to a script with the commands for before and after, for any
   Linux machine with CVMFS.
3. If the change is expected, for example because of a more detailed geometry, there is nothing to do.
   k4Bench accepts the new level by itself.
4. If the comment is wrong, please write to the address at its end. Replies on the pull request may not
   be seen.

k4Bench updates its comment when the measurements change. It does not delete it once the regression is
fixed.

## When is a change reported?

A run is compared with the median of the last 14 reliable runs. To be flagged, a change must

- stand out from the usual night-to-night variation (robust z-score above 3.5), **and**
- be large enough to matter:

| Metric | At least |
| --- | --- |
| Time | 5 % and 10 ms |
| Memory | 5 % and 16 MB |
| Time per event of one algorithm | 8 % and 10 ms |
| Initialisation of one algorithm or service | 10 % and 1 s |

The first such night is a **watch**. If the next reliable night shows the same change, it is **confirmed**. A
confirmed level becomes the new baseline from the next release on, so each step is reported once. A
failed run is reported immediately.

Improvements are reported in the same way, because k4Bench cannot know whether a change was intended.

What it does **not** see:

- Slow drifts of less than 5 % at a time. Use Run Trends for those.
- Steps in the time of a single subdetector. [Which metrics are judged](../results/metrics.md) lists what is checked.
- Anything in the first week of a new detector or sample. At least seven reliable runs are needed.
