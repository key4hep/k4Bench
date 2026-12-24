# How reliable is a result?

Run the same software twice and you get two different times, even on the same machine. Repeats often agree within a
few percent, but a single run can be much slower for no visible reason.

Memory is another matter: peak virtual memory is almost the same every time. **A change of one percent in peak virtual
memory is almost certainly real; the same change in time usually is not.**

## What makes times vary

- **Other work on the machine.** This is the most common reason. Programs compete for CPU cores, shared caches and memory
  bandwidth, even if your process never has to wait.
- **The clock frequency**, which depends on temperature and on how many cores are busy.
- **The first run.** Software is fetched from CVMFS. Do one short run first and ignore it. `k4bench k4run`
  does so by itself.
- **Few events.** The slowest events can take many times as long as a typical one. A mean over 20 events depends
  on whether one of them is included.

## Is my difference real?

1. **Repeat both configurations** three times, alternating between them on the same idle machine.
2. Compare the difference with the spread between repeats. If they are similar, you have found nothing yet.
3. Use the **same events** (`--random.enableEventSeed --random.seed 42`) and a few hundred of them.
4. Compare **median event times**, and wall time only if start-up matters to you.
5. For reconstruction, also compare **instructions**. If the time changed but the instructions did not, the cause may be
   the machine, or how well the code uses the CPU, but not the amount of work.

On a shared machine such as lxplus, pinning the job to one core keeps it from moving around:

```bash
taskset -c 8 k4bench --xml ...
```

It does not keep others off that core.

## How the nightly runs are checked

A nightly run counts as **unreliable** if one of these held on its machine:

| Check | Limit |
| --- | --- |
| Share of time the process was on a CPU | below 95 % |
| Load of the machine | more than one busy process per physical core |
| CPU time taken by other virtual machines | above 2 % |
| Swapping or thermal throttling | any |

Unreliable runs are hidden from the dashboard's trends and never judged. Passing the checks
does not guarantee an undisturbed run. This is why a change must appear
[on two nights](../guides/regressions.md#when-is-a-change-reported) before it counts as a regression.

## Does measuring slow things down?

A little. The plugins read a clock at every Geant4 step or algorithm call, in every run alike, so comparisons are fair.
Absolute times are slightly higher than without k4Bench. Tracking the heap is much more expensive, which is why it has
[a run of its own](../guides/reconstruction.md#find-what-holds-the-memory).
