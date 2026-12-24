# Nightly pipeline and dashboard

Every night at 03:00 UTC, `nightly.yml` runs one job for each detector and sample, on machines reserved for it. All of
them use the same Key4hep release: the one of the day, or the last complete one if that is not ready.

```text
.github/benchmarks/  →  benchmark jobs  →  store on EOS  →  report, email, PR comments
                                                         →  dashboard
```

## Add a detector

1. Add `.github/benchmarks/{sim,reco}/{concept}/{detector}.yml`. Start from an existing file;
   [Nightly benchmark files](../reference/nightly-config.md) explains the keys.
2. Check it:

    ```bash
    python3 .github/scripts/list_benchmarks.py --only "sim/CLD/CLD_o2_v09"
    ```

3. For a simulation, run one event in each geometry:

    ```bash
    python3 .github/scripts/smoke_benchmarks.py .github/benchmarks/sim/CLD/CLD_o2_v09.yml
    ```

4. After merging, start *Nightly Benchmark* by hand with `configs` set to `sim/CLD/CLD_o2_v09`, or wait for the
   night. Do not start a job while the same one is running, because both write to the same place.

Choose the number of events so that the events, not the start-up, dominate, and all runs of a sweep fit into the
timeout.

**Reconstruction** reads a simulated file that never changes, so that a change in the simulation does not show up as one in the
reconstruction. Keep the file, a note on how it was made and the script that made it under
`inputs/reco/{concept}/{detector}/`. It must match the geometry in `xml`.

**A new version of a detector** can continue the history of the old one: add the pair to `DETECTOR_SUCCESSORS` in
`k4bench/regression/lineage.py`.

## Automatic detector updates

`detector-bump.yml` looks once a day for new versions of the simulated detectors in the nightly stack, and opens a
draft pull request that switches the benchmark over. There is only one such pull request at a time.

- Review the steering file, sweep and timeouts, then click **Ready for review**. This starts CI, which simulates one event in
  each geometry.
- To skip a version, close the pull request without merging. The next one appears with the next version.

This needs the repository setting *Allow GitHub Actions to create and approve pull requests* and the label
`detector-bump`. To see what it would do:

```bash
python .github/scripts/bump_detectors.py --k4geo "$K4GEO" --fcc-config "$FCCCONFIG"
```

## Where results are stored

The store is on EOS, and public at <https://k4bench-data.web.cern.ch>:

```text
runs/{suite}/{concept}/{detector}/{platform}/key4hep-{release}/{sample}/{date}/
reports/{suite}/{night}/        report.json, summary.json, blame.json
reproducers/{suite}/            commands linked from pull request comments
inputs/{suite}/{concept}/{detector}/
```

The suites `sim` and `reco` are independent, with their own benchmarks, reports and dashboard page. `k4bench/layout.py`
defines all paths. Use it instead of writing them out, and always name the suite.

Rules that every reader and writer relies on:

- **`run_info.json` marks a complete run.** The upload removes it first and writes it last. Readers check it before and
  after reading the other files, and skip the run if it is missing or changed. Runs before 26 November 2026 are exempt.
- **A finished run does not change**, so downloads are cached without asking again.
- **`index.json` replaces slow directory listings.** After adding or deleting directories by hand, rebuild it:

    ```bash
    python -m k4bench.store_index root://eosuser.cern.ch//eos/user/j/jbeirer/k4bench --suite sim
    ```

- **Record the software during the run.** Nightly builds disappear from CVMFS after about a week. `run_info.json` and the
  `LCG_*.txt.gz` files next to it hold the packages, their commits and which of them the job loaded.

## Dashboard

`deploy-dashboard.yml` builds the image from `dashboard/Dockerfile` and applies the files in `openshift/`, after each nightly and
when either directory changes on `main`. It reads the public store like any other user and keeps no data of its own.
[Run it locally](../guides/dashboard.md#show-your-own-results) to try a change.

| Variable | Default | |
| --- | --- | --- |
| `K4BENCH_DATA_DIR` | `logs` | Local run directory to show |
| `K4BENCH_DATA_URL` | | Store to read instead |
| `K4BENCH_CACHE_DIR` | `$TMPDIR/k4bench_cache` | Downloaded runs |
| `K4BENCH_DASHBOARD_URL` | the public address | Used in links |

### Chat

The chat appears once it has a key for CERN's AI gateway, created once by hand in the OpenShift project:

```bash
oc create secret generic k4bench-chat --from-literal=api-key=<key>
```

Delete the secret and restart the pod, or set `K4BENCH_CHAT_ENABLED=0`, to switch it off. Other settings are
`K4BENCH_CHAT_MODELS` (best first), `K4BENCH_CHAT_URL`, and the hourly limits `K4BENCH_CHAT_PER_CLIENT_HOURLY` (300) and
`K4BENCH_CHAT_GLOBAL_HOURLY` (3000).

Users outside CERN have to sign in. This needs an OpenID Connect client from the
[CERN Application Portal](https://application-portal.web.cern.ch), with the redirect address
`https://k4bench-dashboard.app.cern.ch/sso/callback`, in a second secret:

```bash
read -rp 'Client ID: ' CID
read -rsp 'Client secret: ' CSECRET; echo
oc create secret generic k4bench-chat-sso \
  --from-literal=client-id="$CID" --from-literal=client-secret="$CSECRET" \
  --from-literal=cookie-secret="$(openssl rand -base64 48)"
```

Without it, the chat is available only inside CERN. Whether a user is inside is found out by a request to
`openshift/route-intranet.yaml`, which must keep the platform's default `ip_whitelist`.
