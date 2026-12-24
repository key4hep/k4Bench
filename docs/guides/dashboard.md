# Use the dashboard

[**k4bench-dashboard.app.cern.ch**](https://k4bench-dashboard.app.cern.ch/) shows the nightly benchmarks
of the FCC detectors and SiD. You need neither an account nor an installation.

Choose **Simulation** or **Reconstruction** at the top, then a detector, sample and Key4hep release on the
left. The **Releases** slider sets how far back the trends go.

## Which section answers my question?

| Question | Simulation | Reconstruction |
| --- | --- | --- |
| How do the detectors compare? | Overview | Overview |
| Did something get slower or larger? | Regressions, Run Trends | Regressions |
| Which packages changed between two releases? | Stack Changes | Stack Changes |
| What does each subdetector or algorithm cost? | Config Impact, Region Timing | Time, Components |
| What uses the memory? Does it grow? | Event Memory | Memory |
| Why are some events expensive? | Event Timing, Correlations | Time, Correlations |
| What fills the output file? | Event Size | Event Size |
| Which algorithm feeds which? | | Data Flow |
| Was the machine fine? Why did a run fail? | Machine Info, Logs | Machine Info, Logs |

## Example: what makes ALLEGRO slow?

[Open **Config Impact**](https://k4bench-dashboard.app.cern.ch/?tab=Config+Impact&detector=ALLEGRO_o1_v04&platform=x86_64-el9-gcc16-opt&sample=single_e-_10GeV)
for the latest run, in which every subdetector was removed in turn.

![Config Impact: change from removing each ALLEGRO subdetector](../assets/screenshots/config-impact-light.png#only-light){ width="760" loading=lazy }
![Config Impact: change from removing each ALLEGRO subdetector](../assets/screenshots/config-impact-dark.png#only-dark){ width="760" loading=lazy }

The cards name the subdetector with the largest effect on time, memory and output size. The ranking below them
shows all of them for one metric. Region Timing gives the second view, the time spent *inside* each subdetector. The
two differ, for [good reasons](subdetector-cost.md#read-the-result).

## Example: where does CLD reconstruction spend its time?

[Open **Time**](https://k4bench-dashboard.app.cern.ch/reconstruction?tab=Time&detector=CLD_o2_v09&platform=x86_64-el9-gcc16-opt&sample=p8_ee_Zbb_ecm91)
on the Reconstruction page.

![Time: phases of a CLD reconstruction job and the share of each algorithm](../assets/screenshots/reconstruction-time-light.png#only-light){ width="760" loading=lazy }
![Time: phases of a CLD reconstruction job and the share of each algorithm](../assets/screenshots/reconstruction-time-dark.png#only-dark){ width="760" loading=lazy }

The cards show how long each phase of the job took, the rings which algorithms and services account for it. Switch
to **Historical Trends** to follow an algorithm over many releases, or open **Components** for everything
known about one.

## Good to know

- **Share what you see.** The address contains your selection. Copy it, and others see the same run.
- **Unreliable runs are hidden.** Runs on a busy or throttled machine are left out of trends. Where some were,
  a **Runs** switch offers *All runs*. See [How reliable is a result?](../results/reliability.md)
- **A release can have several runs.** Trends show the latest. Pick another under **Run**.
- **Colours, bins and smoothing** are under **Display options** and are not part of the address.
- **Ask in plain words.** The chat button answers questions from the benchmark data and links to its
  sources. It can be wrong, so check the links. Outside CERN it asks you to sign in with a CERN account.

## Show your own results

Start the dashboard from the repository and point it at an output directory:

```bash
cd dashboard
K4BENCH_DATA_DIR=../logs/ALLEGRO_o1_v04 streamlit run app.py
```

Then open <http://localhost:8501>. For a single run, start with **Region Timing**; **Config Impact** needs a sweep.
`setup.sh` has already installed what the dashboard needs; without it, run
`pip install -r dashboard/requirements.txt` first.

If the dashboard runs on a remote machine such as lxplus, forward the port from your own computer, using the name of
the node you are on (`hostname`):

```bash
ssh -L 8501:localhost:8501 <user>@<node>.cern.ch
```

Sections that need several nights, such as Regressions, are only available for the nightly data. To browse
that with a local dashboard, set `K4BENCH_DATA_URL=https://k4bench-data.web.cern.ch` instead.
