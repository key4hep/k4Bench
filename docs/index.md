---
title: k4Bench
hide: [toc]
---

![k4Bench](https://raw.githubusercontent.com/key4hep/k4Bench/main/assets/k4bench-logo-light.svg#only-light){ width="300" }
![k4Bench](https://raw.githubusercontent.com/key4hep/k4Bench/main/assets/k4bench-logo-dark.svg#only-dark){ width="300" }

# Where does the time go?

k4Bench measures how much time and memory a Key4hep simulation or reconstruction needs, and which
subdetector or algorithm is responsible. It runs your job unchanged, on any DD4hep geometry or Gaudi
options file. The FCC detectors and SiD are benchmarked every night.

<div class="k4-paths" markdown>

[**Explore benchmark results**<br>Compare detectors and Key4hep releases on the live dashboard. Nothing to install.](https://k4bench-dashboard.app.cern.ch/)

[**Run your first benchmark**<br>Install k4Bench on lxplus or any machine with CVMFS and time a detector.](getting-started.md)

[**Analyse results in Python**<br>Load the public nightly results into pandas. No Key4hep needed.](guides/python.md)

</div>

## A first look

How much does each part of the ALLEGRO detector cost to simulate? Run it in full, then again without
one subdetector at a time:

```bash
k4bench --xml $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v04/ALLEGRO_o1_v04.xml \
        --sweep-detectors ECalBarrel EMEC_turbine DCH_v2 --events 200 \
        --ddsim-args="--enableGun --gun.particle e- --gun.energy '10*GeV' --gun.distribution uniform"
```

Then look at the result in the [dashboard](guides/dashboard.md#show-your-own-results):

![The dashboard ranking the ALLEGRO subdetectors by what removing each one saves](assets/screenshots/config-impact-light.png#only-light){ width="760" }
![The dashboard ranking the ALLEGRO subdetectors by what removing each one saves](assets/screenshots/config-impact-dark.png#only-dark){ width="760" }

[Find the expensive subdetector](guides/subdetector-cost.md) explains how to read it.

## Find your way

| I want to… | |
| --- | --- |
| know which subdetector is expensive | [Find the expensive subdetector](guides/subdetector-cost.md) |
| test my own geometry, or compare two | [Compare detector configurations](guides/compare.md) |
| time a reconstruction, algorithm by algorithm | [Benchmark reconstruction](guides/reconstruction.md) |
| understand a k4Bench comment on my pull request | [Investigate a regression](guides/regressions.md#k4bench-commented-on-my-pull-request) |
| know whether a difference is real | [How reliable is a result?](results/reliability.md) |
| look up an option, a column or a key | [Reference](reference/cli.md) |

Questions and problems are welcome as [GitHub issues](https://github.com/key4hep/k4Bench/issues).
