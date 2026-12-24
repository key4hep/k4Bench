# Investigate a regression

Every night k4Bench compares the FCC detectors and SiD with their own recent history and reports what
changed. This page shows how to get from a finding to its cause.

If k4Bench commented on your pull request, start [here](#k4bench-commented-on-my-pull-request).

## Read the finding

Open the [**Regressions**](https://k4bench-dashboard.app.cern.ch/?tab=Regressions) section of the dashboard and select a
finding. It shows the metric, its baseline and new value, its history, and the **window**: the last release with the
old value and the first with the new one. The cause is something that changed between these two releases.

## Look for the same step elsewhere

Before reading any code, check who else is affected. **Overview → Regression Status** shows all detectors.

| Affected | Look first at |
| --- | --- |
| One detector | Its geometry, steering file or options file |
| One detector, but not when a certain subdetector is removed | That subdetector |
| Several detectors of k4geo | What they share, such as a detector constructor |
| All detectors, including SiD, whose geometry is not from k4geo | Common software such as Geant4, ROOT or DD4hep |

## Find what changed

The finding lists the pull requests merged in the window. [**Stack
Changes**](https://k4bench-dashboard.app.cern.ch/?tab=Stack+Changes) compares any two releases package by package, and shows
which packages the benchmark loads. A package it does not load cannot be the cause.

What is left is a suspect, not yet the cause. Confirm it with **one test that changes only the suspect**.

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
