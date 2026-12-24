"""Unit tests for the JSON artifact and shared label helpers
(:mod:`k4bench.regression.render`).

The e-group email body is rendered by :mod:`k4bench.regression.email` and tested
in ``test_regression_email.py``; this file covers only the ``report.json``
round-trip the dashboard reads back and the sample/platform prettifiers both
surfaces share.
"""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

from k4bench.regression.models import (
    AcceptedStep,
    ComponentDelta,
    Direction,
    EventProfile,
    EventSample,
    HostFact,
    HostLevel,
    LongEvent,
    MatchedEvent,
    MetricVerdict,
    NightlyReport,
    RegionDelta,
    ReleasePoint,
    RunGroupReport,
    Severity,
    Unjudged,
    REPORTED_ONLY_REASON,
    UNRELIABLE_HOST_REASON,
    unjudged_cause,
)
from k4bench.layout import RECO, SIM, SUITES
from k4bench.regression.render import (
    SUITE_PAGE_PATHS,
    SUITE_PROGRAMS,
    SUITE_REPORT_VIEWS,
    SUITE_TITLES,
    detector_badge,
    from_json,
    report_views_url,
    suite_page_url,
    to_json,
)


def test_nightly_report_link_names_the_existing_view_without_single_scope_filters():
    from urllib.parse import parse_qs, urlsplit
    from k4bench.regression.render import nightly_report_href

    href = nightly_report_href(
        "https://dash.test/?tab=Regressions&detector=IDEA&sample=electron&stack=new",
        "2026-09-03",
    )
    assert parse_qs(urlsplit(href).query) == {
        "tab": ["Overview"], "view": ["Nightly Report"], "report": ["2026-09-03"],
    }
    assert nightly_report_href(None, "2026-09-03") is None


def _verdict(**overrides) -> MetricVerdict:
    base = dict(
        detector="DET", platform="PLAT", sample="single_e", label="baseline",
        metric_family="time", metric="wall_time_s", sub_detector=None,
        run_id="2026-01-12", run_date="2026-01-12", value=120.0,
        baseline_median=100.0, baseline_mad=0.6, pct_change=0.20, z_score=33.0,
        severity=Severity.CONFIRMED, direction=Direction.UP,
        reason="+20.0% vs baseline median 100 (robust z=33.0)",
    )
    base.update(overrides)
    return MetricVerdict(**base)


def _full_report() -> NightlyReport:
    group = RunGroupReport(
        detector="DET", platform="PLAT", sample="single_e",
        k4h_release="key4hep-2026-01-01", run_date="2026-01-12", run_id="2026-01-12",
        verdicts=[
            _verdict(),
            _verdict(metric="mean_time_s", direction=Direction.DOWN, pct_change=-0.10),
            _verdict(metric="median_time_s", severity=Severity.WATCH),
            _verdict(metric="returncode", metric_family="status", value=1.0,
                     severity=Severity.FAILURE, direction=Direction.NONE,
                     reason="config exited with returncode 1"),
            _verdict(metric="peak_rss_mb", severity=Severity.OK,
                     direction=Direction.NONE, z_score=math.inf),
        ],
        job_failures=["config 'variant' produced no results tonight"],
        notes=["tonight's run failed the host reliability check"],
    )
    return NightlyReport(generated_at="2026-01-12T06:00:00+00:00", groups=[group])


def test_detector_badge_marks_groups_with_nothing_judged_as_unknown():
    unknown_group = RunGroupReport(
        detector="DET", platform="PLAT", sample="single_e",
        k4h_release="key4hep-2026-01-01", run_date="2026-01-12",
        run_id="2026-01-12",
        verdicts=[_verdict(
            severity=Severity.UNKNOWN,
            unjudged=Unjudged.UNRELIABLE_HOST,
        )],
    )
    assert detector_badge([unknown_group]) == "❔"
    assert detector_badge([]) == "❔"


def test_detector_badge_is_ok_when_any_group_has_a_judged_metric():
    unknown_group = RunGroupReport(
        detector="DET", platform="PLAT", sample="single_e",
        k4h_release="key4hep-2026-01-01", run_date="2026-01-12",
        run_id="2026-01-12",
        verdicts=[_verdict(
            severity=Severity.UNKNOWN,
            unjudged=Unjudged.REPORTED_ONLY,
        )],
    )
    judged_group = dataclasses.replace(
        unknown_group,
        sample="p8_ee_Zbb_ecm91",
        verdicts=[_verdict(severity=Severity.OK)],
    )
    assert detector_badge([unknown_group, judged_group]) == "✅"


def test_group_title_prettifies_known_sample_and_platform_layouts():
    from k4bench.regression.render import group_title

    group = RunGroupReport(
        detector="IDEA_o1_v03", platform="x86_64-almalinux9-gcc14.2.0-opt",
        sample="p8_ee_Zbb_ecm91", k4h_release="key4hep-2026-01-01",
        run_date="2026-01-12", run_id="2026-01-12",
    )
    assert group_title(group) == (
        "Pythia8: e⁺e⁻ → Z → bb (91 GeV) · AlmaLinux 9 · GCC 14.2.0 (optimized)"
    )

    group2 = RunGroupReport(
        detector="IDEA_o1_v03", platform="x86_64-almalinux9-gcc14.2.0-opt",
        sample="single_e-_10GeV", k4h_release="key4hep-2026-01-01",
        run_date="2026-01-12", run_id="2026-01-12",
    )
    assert group_title(group2) == "Single e⁻ · 10 GeV · AlmaLinux 9 · GCC 14.2.0 (optimized)"


def test_group_title_falls_back_to_raw_strings_for_unknown_layouts():
    from k4bench.regression.render import group_title

    group = RunGroupReport(
        detector="DET", platform="some-weird-platform-string",
        sample="a_totally_unknown_sample_name", k4h_release="key4hep-2026-01-01",
        run_date="2026-01-12", run_id="2026-01-12",
    )
    assert group_title(group) == "a_totally_unknown_sample_name · some-weird-platform-string"


def test_json_roundtrip_and_sanitization():
    report = _full_report()
    data = to_json(report)
    # Strict JSON: the infinite z-score must be serialized as null.
    text = json.dumps(data)  # would raise on raw inf with allow_nan=False semantics
    ok_verdict = [v for v in data["groups"][0]["verdicts"] if v["severity"] == "OK"]
    assert ok_verdict[0]["z_score"] is None
    assert data["summary"] == {
        "report_night": "2026-01-12",
        "n_detectors": 1,
        "n_regressions": 2,  # both directions confirmed — no good/bad split
        "n_new": 2,          # neither carries first_confirmed_run_id → both New
        "n_reconfirmed": 0,
        "n_watches": 1,
        "n_failures": 2,  # one config FAILURE + one job failure
        "has_alertable": True,
    }
    rebuilt = from_json(json.loads(text))
    assert rebuilt.report_night == report.report_night
    assert len(rebuilt.regressions) == 2
    assert all(v.severity is Severity.CONFIRMED for v in rebuilt.regressions)
    assert rebuilt.groups[0].job_failures == report.groups[0].job_failures
    assert rebuilt.has_alertable


def test_a_legacy_failure_or_unjudged_verdict_reads_as_the_release_it_measured():
    # Reports written before failure and unjudged verdicts recorded the release
    # carry their run date there. Every verdict of a group is of tonight's run,
    # whose release the group names, so that is what they read back as; a
    # judged verdict, which always named its release, is left as written.
    failed = _verdict(metric="returncode", metric_family="status", value=139.0,
                      severity=Severity.FAILURE, direction=Direction.NONE)
    unjudged = _verdict(metric="user_cpu_s", severity=Severity.UNKNOWN,
                        direction=Direction.NONE, unjudged=Unjudged.REPORTED_ONLY)
    judged = _verdict(run_date="2026-01-12")
    group = RunGroupReport(
        detector="DET", platform="PLAT", sample="single_e",
        k4h_release="key4hep-2026-01-11", run_date="2026-01-12", run_id="2026-01-12",
        verdicts=[failed, unjudged, judged],
    )
    data = to_json(NightlyReport(generated_at="", groups=[group]))
    assert "history_run_urls" not in data["groups"][0]

    restored = from_json(data).groups[0]
    assert [v.run_date for v in restored.verdicts] == ["2026-01-11", "2026-01-11", "2026-01-12"]
    assert restored.history_run_urls == ()


def test_every_run_group_field_survives_the_json_roundtrip():
    # Keep this constructor exhaustive on purpose. If RunGroupReport gains a
    # field, the test must choose a non-default value for it; otherwise a writer
    # can serialize the field while this production reader silently resets it
    # to its default.
    values = {
        "detector": "DET",
        "platform": "PLAT",
        "sample": "single_e",
        "k4h_release": "key4hep-2026-01-12",
        "run_date": "2026-01-12",
        "run_id": "run-12",
        "verdicts": [_verdict()],
        "job_failures": ["missing variant"],
        "notes": ["host evidence unavailable"],
        "reliable": False,
        "github_run_url": "https://github.example/actions/runs/12",
        "geometry_path": "FCCee/DET/compact/d.xml",
        "history_run_urls": ("https://github.example/actions/runs/11",),
    }
    assert set(values) == {f.name for f in dataclasses.fields(RunGroupReport)}
    group = RunGroupReport(**values)

    restored = from_json(to_json(
        NightlyReport(generated_at="2026-01-12T06:00:00+00:00", groups=[group])
    )).groups[0]

    assert restored == group


def test_an_outage_nights_report_night_survives_the_json_roundtrip():
    # A night that produced no run of its own is named by the report, not
    # derived from it, so the reader has to carry the name across the file —
    # otherwise the dashboard and the blame sidecar file it under the run it
    # holds instead of the night it covers.
    report = NightlyReport(
        generated_at="2026-01-14T06:00:00+00:00",
        night="2026-01-14",
        groups=[RunGroupReport(
            detector="DET", platform="PLAT", sample="single_e",
            k4h_release="key4hep-2026-01-01", run_date="2026-01-13",
            run_id="2026-01-13",
            job_failures=["no run uploaded for 2026-01-14 (latest is 2026-01-13)"],
        )],
    )
    data = to_json(report)
    assert data["night"] == "2026-01-14"
    assert data["summary"]["report_night"] == "2026-01-14"

    rebuilt = from_json(json.loads(json.dumps(data)))
    assert rebuilt.report_night == "2026-01-14"
    assert rebuilt.has_alertable


def test_a_healthy_nights_report_carries_no_night_key():
    # The key is the outage marker: present only when it *is* the report's
    # date. A healthy night is dated by its newest run, and an empty key would
    # read as a claim about the night.
    report = NightlyReport(
        generated_at="2026-01-13T06:00:00+00:00",
        groups=[RunGroupReport(
            detector="DET", platform="PLAT", sample="single_e",
            k4h_release="key4hep-2026-01-01", run_date="2026-01-13",
            run_id="2026-01-13",
        )],
    )
    data = to_json(report)
    assert "night" not in data
    assert data["summary"]["report_night"] == "2026-01-13"
    assert from_json(json.loads(json.dumps(data))).report_night == "2026-01-13"


def test_a_report_names_its_suite_and_one_written_before_suites_is_sims():
    report = NightlyReport(generated_at="2026-10-28T06:00:00+00:00", suite=RECO)
    data = to_json(report)
    assert data["suite"] == RECO
    assert from_json(json.loads(json.dumps(data))).suite == RECO
    del data["suite"]
    assert from_json(data).suite == SIM


def test_each_suite_links_to_its_own_dashboard_page():
    base = "https://k4bench-dashboard.app.cern.ch"
    assert suite_page_url(base, SIM) == base
    assert suite_page_url(f"{base}/", RECO) == f"{base}/reconstruction"
    assert suite_page_url(f"{base}/?tab=Overview", RECO) == f"{base}/reconstruction?tab=Overview"
    assert report_views_url(base, RECO) == f"{base}/reconstruction"
    assert report_views_url(None, RECO) is None


def test_every_suite_is_named_paged_and_linked_into():
    for table in (SUITE_TITLES, SUITE_PAGE_PATHS, SUITE_PROGRAMS, SUITE_REPORT_VIEWS):
        assert set(table) == set(SUITES)


def test_summary_splits_new_and_reconfirmed():
    # A confirmed verdict whose first confirmation was an earlier night of the
    # same release is Reconfirmed; a fresh one is New. The JSON summary carries
    # both counts distinctly so the subject/body never conflate them.
    report = NightlyReport(
        generated_at="2026-01-13T06:00:00+00:00",
        groups=[RunGroupReport(
            detector="DET", platform="PLAT", sample="single_e",
            k4h_release="key4hep-2026-01-01", run_date="2026-01-13", run_id="2026-01-13",
            verdicts=[
                _verdict(run_id="2026-01-13", first_confirmed_run_id="2026-01-13"),
                _verdict(metric="mean_time_s", run_id="2026-01-13",
                         first_confirmed_run_id="2026-01-12"),
            ],
        )],
    )
    summary = to_json(report)["summary"]
    assert summary["n_new"] == 1
    assert summary["n_reconfirmed"] == 1
    assert summary["n_regressions"] == 2


def test_blame_window_survives_the_json_roundtrip():
    report = _full_report()
    report.groups[0].verdicts = [_verdict(
        onset_run_id="2026-01-11", onset_run_date="2026-01-09",
        last_accepted_run_id="2026-01-10", last_accepted_run_date="2026-01-05",
    )]
    rebuilt = from_json(json.loads(json.dumps(to_json(report))))
    v = rebuilt.regressions[0]
    assert (v.onset_run_id, v.onset_run_date) == ("2026-01-11", "2026-01-09")
    assert (v.last_accepted_run_id, v.last_accepted_run_date) == ("2026-01-10", "2026-01-05")


def test_from_json_reads_reports_written_before_the_window_existed():
    report = _full_report()
    data = to_json(report)
    for v in data["groups"][0]["verdicts"]:
        for key in ("onset_run_id", "onset_run_date",
                    "last_accepted_run_id", "last_accepted_run_date"):
            del v[key]
    v = from_json(data).regressions[0]
    assert (v.onset_run_id, v.last_accepted_run_id) == (None, None)


def test_from_json_ignores_fields_it_does_not_know():
    # The deployed dashboard is not necessarily built from the commit that
    # wrote the report, so a report gaining a field must not break it.
    data = to_json(_full_report())
    for v in data["groups"][0]["verdicts"]:
        v["some_field_from_a_later_release"] = "surprise"
    assert len(from_json(data).regressions) == 2


def test_to_json_stays_free_of_blame():
    # Blame is a separate sidecar; the report JSON the dashboard reads back must
    # not gain blame fields.
    text = json.dumps(to_json(_full_report())).lower()
    assert "likelihood" not in text
    assert "candidate" not in text


#: The blame window fields added to every verdict.
_WINDOW_FIELDS = {
    "onset_run_id", "onset_run_date", "last_accepted_run_id", "last_accepted_run_date",
}
#: The repeat marker added with release-grouped verdicts (the night a change
#: was first confirmed for its release, letting reruns render as reconfirmed).
_REPEAT_FIELDS = {"first_confirmed_run_id"}
#: The release-level history tail carried on confirmed verdicts, so a reader can
#: weigh a step against the series it stepped out of, the region breakdown
#: saying where inside the detector a timing step landed, the per-event times
#: at both ends of its window, and which components of a reco job it moved.
_HISTORY_FIELDS = {"history", "region_deltas", "event_profile", "component_deltas"}
#: Machine-readable reason an UNKNOWN verdict was not judged.
_UNJUDGED_FIELDS = {"unjudged"}
#: The release a still-provisional baseline is re-anchoring onto, so a reader
#: can tell "has not moved again" from "did not move" without parsing `reason`,
#: and the step it is re-anchoring after.
_REANCHOR_FIELDS = {"reanchor_run_date", "accepted_step"}
#: The platform and detector config each window end was measured on, when a
#: series continues a replaced platform's or detector's history.
_ENDPOINT_PLATFORM_FIELDS = {
    "last_accepted_platform", "onset_platform",
    "last_accepted_detector", "onset_detector",
}
#: The verdict schema a reader deployed before these features knew about. The
#: compatibility contract is that the new fields are *purely additive* to this
#: set — anything else (a renamed or dropped field) breaks an old reader in a
#: way the new reader's unknown-key filter cannot rescue.
_PRE_WINDOW_FIELDS = {
    "detector", "platform", "sample", "label", "metric_family", "metric",
    "sub_detector", "run_id", "run_date", "value", "baseline_median",
    "baseline_mad", "pct_change", "z_score", "severity", "direction", "reason",
}


def test_new_report_is_additive_over_the_pre_window_schema():
    # The load-bearing compatibility direction: a report the *current* writer
    # emits must stay readable by a reader deployed before these fields existed
    # (once that reader also drops unknowns — the deployed reader must ship
    # first). That holds iff every newer field is purely additive, so a verdict
    # stripped of those fields reconstructs exactly the old schema.
    data = to_json(_full_report())
    for g in data["groups"]:
        for v in g["verdicts"]:
            assert v.keys() == (
                _PRE_WINDOW_FIELDS | _WINDOW_FIELDS | _REPEAT_FIELDS
                | _HISTORY_FIELDS | _UNJUDGED_FIELDS | _REANCHOR_FIELDS
                | _ENDPOINT_PLATFORM_FIELDS
            )
            old_view = {k: val for k, val in v.items() if k in _PRE_WINDOW_FIELDS}
            MetricVerdict(**{
                **old_view,
                "severity": Severity(old_view["severity"]),
                "direction": Direction(old_view["direction"]),
            })


def test_a_report_carrying_the_retired_inherited_baseline_field_still_loads():
    # Reports written while a successor platform borrowed its predecessor's
    # baseline recorded where it came from; that field no longer exists.
    data = to_json(_full_report())
    plain = from_json(json.loads(json.dumps(data)))
    for g in data["groups"]:
        for v in g["verdicts"]:
            v["baseline_inherited_from"] = "x86_64-almalinux9-gcc14.2.0-opt"
    assert from_json(json.loads(json.dumps(data))) == plain


def test_unjudged_cause_survives_json_roundtrip():
    verdict = _verdict(
        severity=Severity.UNKNOWN, direction=Direction.NONE,
        baseline_median=None, baseline_mad=None, pct_change=None, z_score=None,
        reason=REPORTED_ONLY_REASON, unjudged=Unjudged.REPORTED_ONLY,
    )
    report = NightlyReport(generated_at="", groups=[RunGroupReport(
        detector="DET", platform="PLAT", sample="single_e",
        k4h_release="key4hep-2026-01-12", run_date="2026-01-12",
        run_id="2026-01-12", verdicts=[verdict],
    )])

    data = to_json(report)
    assert data["groups"][0]["verdicts"][0]["unjudged"] == "reported_only"
    restored = from_json(json.loads(json.dumps(data))).groups[0].verdicts[0]
    assert restored.unjudged is Unjudged.REPORTED_ONLY
    assert unjudged_cause(restored) is Unjudged.REPORTED_ONLY


def test_reanchor_release_survives_json_roundtrip():
    restored = _round_trip(_verdict(
        severity=Severity.OK,
        direction=Direction.NONE,
        reanchor_run_date="2026-01-10",
    ))
    assert restored.reanchor_run_date == "2026-01-10"


_ACCEPTED = AcceptedStep(
    direction=Direction.DOWN, value=1690.0, baseline_median=2803.0, pct_change=-0.397,
    first_confirmed_run_id="2026-01-11", onset_run_id="2026-01-10",
    onset_run_date="2026-01-10", last_accepted_run_id="2026-01-09",
    last_accepted_run_date="2026-01-09",
)


def _settling():
    return _verdict(
        severity=Severity.OK, direction=Direction.NONE,
        reanchor_run_date="2026-01-10", accepted_step=_ACCEPTED,
    )


def test_the_accepted_step_survives_json_roundtrip():
    assert _round_trip(_settling()).accepted_step == _ACCEPTED


@pytest.mark.parametrize("broken", [
    None, "a step", {}, {"direction": "SIDEWAYS"}, {"direction": "NONE"}, {"value": None},
    {"baseline_median": float("nan")}, {"onset_run_date": None},
    {"first_confirmed_run_id": ""},
])
def test_an_accepted_step_that_cannot_be_placed_is_not_read(broken):
    report = _full_report()
    report.groups[0].verdicts[0] = _settling()
    data = to_json(report)
    raw = data["groups"][0]["verdicts"][0]
    if isinstance(broken, dict) and broken:
        raw["accepted_step"] = {**raw["accepted_step"], **broken}
    else:
        raw["accepted_step"] = broken
    restored = from_json(data).groups[0].verdicts[0]
    assert restored.accepted_step is None
    assert restored.reanchor_run_date == "2026-01-10"


def test_from_json_tolerates_missing_and_unknown_unjudged_cause():
    data = to_json(_full_report())
    verdicts = data["groups"][0]["verdicts"]
    verdicts[0].pop("unjudged")
    verdicts[1]["unjudged"] = "some_future_cause"

    restored = from_json(data).groups[0].verdicts
    assert restored[0].unjudged is None
    assert restored[1].unjudged is None


def test_unjudged_cause_places_legacy_reason_strings():
    cases = {
        UNRELIABLE_HOST_REASON: Unjudged.UNRELIABLE_HOST,
        REPORTED_ONLY_REASON: Unjudged.REPORTED_ONLY,
        "only 3 reliable baseline runs (<7) — not judged": (
            Unjudged.INSUFFICIENT_HISTORY
        ),
    }
    for reason, expected in cases.items():
        verdict = _verdict(
            severity=Severity.UNKNOWN, direction=Direction.NONE,
            reason=reason, unjudged=None,
        )
        assert unjudged_cause(verdict) is expected

    assert unjudged_cause(_verdict(reason=UNRELIABLE_HOST_REASON)) is None
    assert unjudged_cause(_verdict(
        severity=Severity.UNKNOWN, direction=Direction.NONE,
        reason="not judged for an unknown future reason",
    )) is None


# ── What the blame pipeline reads back ────────────────────────────────────────
#
# Everything the ranker sees comes through `from_json`, so a field written but
# never parsed is a field that does not exist in production. These two are the
# ones a step gets attributed against.

def _confirmed_with_evidence() -> MetricVerdict:
    return MetricVerdict(
        detector="ALLEGRO_o1_v03", platform="x86_64-almalinux9-gcc14.2.0-opt",
        sample="single_e", label="baseline", metric_family="time",
        metric="wall_time_s", sub_detector=None,
        run_id="2026-07-22", run_date="2026-07-22", value=14.6,
        baseline_median=12.0, baseline_mad=0.06, pct_change=0.21, z_score=42.0,
        severity=Severity.CONFIRMED, direction=Direction.UP, reason="step",
        onset_run_id="2026-07-18", onset_run_date="2026-07-18",
        last_accepted_run_id="2026-07-14", last_accepted_run_date="2026-07-14",
        history=(
            ReleasePoint("2026-07-14", 12.0, 1, 1, Severity.OK, Direction.NONE,
                         (HostFact("bench01", 64),)),
            ReleasePoint("2026-07-18", 14.6, 2, 2, Severity.CONFIRMED, Direction.UP,
                         (HostFact("bench02", 128),)),
        ),
        region_deltas=(RegionDelta("HCAL_barrel", 0.31, 4.52, 4.21),),
    )


def _round_trip(verdict: MetricVerdict) -> MetricVerdict:
    group = RunGroupReport(
        detector=verdict.detector, platform=verdict.platform, sample=verdict.sample,
        k4h_release="key4hep-2026-07-22", run_date="2026-07-22", run_id="2026-07-22",
        verdicts=[verdict],
    )
    report = NightlyReport(generated_at="2026-07-22T06:00:00", groups=[group])
    return from_json(to_json(report)).groups[0].verdicts[0]


def test_the_benchmark_host_survives_the_round_trip():
    # The blame CLI reads report.json back before building any prompt, so a host
    # dropped here can never reach the model — and "the machine changed exactly
    # at the onset" is one of the few facts that competes with a code change.
    restored = _round_trip(_confirmed_with_evidence())
    assert restored.history[0].hosts == (HostFact("bench01", 64),)
    assert restored.history[1].hosts == (HostFact("bench02", 128),)


def test_per_host_levels_survive_the_round_trip():
    # "fcc-ironic-01 reproduced the step" is only sayable if each machine's own
    # level reaches the blame reader, and it reads report.json back.
    verdict = _confirmed_with_evidence()
    onset = dataclasses.replace(
        verdict.history[1],
        hosts=(HostFact("bench02", 128), HostFact("bench01", 64)),
        host_levels=(
            HostLevel(HostFact("bench02", 128), 14.5),
            HostLevel(HostFact("bench01", 64), 14.7),
        ),
    )
    verdict = dataclasses.replace(verdict, history=(verdict.history[0], onset))
    data = json.loads(json.dumps(to_json(NightlyReport(
        generated_at="x",
        groups=[RunGroupReport(
            detector="D", platform="P", sample="S", k4h_release="k",
            run_date="2026-07-22", run_id="2026-07-22", verdicts=[verdict],
        )],
    ))))
    restored = from_json(data).groups[0].verdicts[0]
    assert restored.history[1].host_levels == onset.host_levels
    assert restored.history[0].host_levels == ()


def test_a_report_without_per_host_levels_reads_as_none():
    data = to_json(NightlyReport(
        generated_at="x",
        groups=[RunGroupReport(
            detector="D", platform="P", sample="S", k4h_release="k",
            run_date="2026-07-22", run_id="2026-07-22",
            verdicts=[_confirmed_with_evidence()],
        )],
    ))
    history = data["groups"][0]["verdicts"][0]["history"]
    for point in history:
        del point["host_levels"]
    history[1]["host_levels"] = [
        {"host": {"name": "bench02", "cpu_cores": 128}, "value": None},
        {"host": "not a host", "value": 14.6},
        {"value": 14.6},
    ]
    restored = from_json(data).groups[0].verdicts[0]
    assert restored.history[0].host_levels == ()
    assert restored.history[1].host_levels == ()


def test_a_null_benchmark_hostname_stays_unknown_after_the_round_trip():
    data = to_json(NightlyReport(
        generated_at="x",
        groups=[RunGroupReport(
            detector="D", platform="P", sample="S", k4h_release="k",
            run_date="2026-07-22", run_id="2026-07-22",
            verdicts=[_confirmed_with_evidence()],
        )],
    ))
    data["groups"][0]["verdicts"][0]["history"][0]["hosts"][0]["name"] = None
    restored = from_json(data).groups[0].verdicts[0]
    assert restored.history[0].hosts == (HostFact("", 64),)


def test_a_hex_benchmark_hostname_survives_the_round_trip():
    data = to_json(NightlyReport(
        generated_at="x",
        groups=[RunGroupReport(
            detector="D", platform="P", sample="S", k4h_release="k",
            run_date="2026-07-22", run_id="2026-07-22",
            verdicts=[_confirmed_with_evidence()],
        )],
    ))
    data["groups"][0]["verdicts"][0]["history"][0]["hosts"][0]["name"] = (
        "deadbeefcafe"
    )
    restored = from_json(data).groups[0].verdicts[0]
    assert restored.history[0].hosts == (HostFact("deadbeefcafe", 64),)


def test_the_region_breakdown_survives_the_round_trip():
    restored = _round_trip(_confirmed_with_evidence())
    assert restored.region_deltas == (RegionDelta("HCAL_barrel", 0.31, 4.52, 4.21),)


def _with_profile(verdict: MetricVerdict) -> MetricVerdict:
    return dataclasses.replace(verdict, event_profile=EventProfile(
        base=EventSample(
            nights=1, n_events=999, mean=0.5277, median=0.4302,
            stepping_mean=0.5248, mean_without_longest=0.4926,
            longest=(LongEvent(37, 35.53, "SET", 30.08), LongEvent(240, 3.7)),
        ),
        onset=EventSample(nights=2, n_events=999, mean=0.4939, median=0.4280),
        matched=(MatchedEvent(37, 35.53, 0.38), MatchedEvent(949, 3.14, 8.81)),
    ))


def test_the_event_profile_survives_the_round_trip():
    verdict = _with_profile(_confirmed_with_evidence())
    assert _round_trip(verdict).event_profile == verdict.event_profile


def test_an_unreadable_event_profile_is_no_profile():
    data = to_json(NightlyReport(
        generated_at="x",
        groups=[RunGroupReport(
            detector="D", platform="P", sample="S", k4h_release="k",
            run_date="2026-07-22", run_id="2026-07-22",
            verdicts=[_with_profile(_confirmed_with_evidence())],
        )],
    ))
    verdict = data["groups"][0]["verdicts"][0]
    verdict["event_profile"]["base"]["longest"][0]["seconds"] = "long"
    verdict["event_profile"]["base"]["stepping_mean"] = None
    restored = from_json(data).groups[0].verdicts[0].event_profile
    # A bad entry costs that entry, a missing figure is unknown.
    assert restored.base.longest == (LongEvent(240, 3.7),)
    assert restored.base.stepping_mean is None
    # Without an end there is nothing to compare, so there is no profile at all.
    verdict["event_profile"]["onset"] = {"mean": "fast"}
    assert from_json(data).groups[0].verdicts[0].event_profile is None
    verdict["event_profile"] = "not an object"
    assert from_json(data).groups[0].verdicts[0].event_profile is None


def test_unreadable_evidence_costs_the_evidence_and_never_the_report():
    data = to_json(NightlyReport(
        generated_at="x",
        groups=[RunGroupReport(
            detector="D", platform="P", sample="S", k4h_release="k",
            run_date="2026-07-22", run_id="2026-07-22",
            verdicts=[_confirmed_with_evidence()],
        )],
    ))
    verdict = data["groups"][0]["verdicts"][0]
    verdict["history"][0]["hosts"] = "not a list"
    verdict["history"][1]["hosts"] = [{"name": "bench02", "cpu_cores": "many"}]
    verdict["region_deltas"] = [{"region": "HCAL", "delta": "lots"}]
    restored = from_json(data).groups[0].verdicts[0]
    assert restored.history[0].hosts == () and restored.history[1].hosts == ()
    assert restored.region_deltas == ()
    # The verdict itself is untouched: this is context for a step, not the step.
    assert restored.severity is Severity.CONFIRMED and restored.pct_change == 0.21


def test_a_component_decomposition_survives_the_round_trip_and_its_bad_entries_do_not():
    deltas = (
        ComponentDelta("SimulateSiPMwithEdep", 3.885, 1.526, -2.359,
                       package="k4reccalorimeter", instructions_change=-0.659),
        ComponentDelta("NewAlg", None, 0.2, 0.2),
    )
    verdict = dataclasses.replace(_confirmed_with_evidence(), component_deltas=deltas)
    data = to_json(NightlyReport(
        generated_at="x",
        groups=[RunGroupReport(
            detector="D", platform="P", sample="S", k4h_release="k",
            run_date="2026-07-22", run_id="2026-07-22", verdicts=[verdict],
        )],
    ))
    raw = json.loads(json.dumps(data))
    assert from_json(raw).groups[0].verdicts[0].component_deltas == deltas
    raw["groups"][0]["verdicts"][0]["component_deltas"] = [
        {"component": "A", "delta": "lots"}, "not an object",
        {"component": "B", "delta": 0.5, "base": "x", "onset": 0.5, "instructions_change": None},
        # With neither end there is nothing to say how the component moved.
        {"component": "C", "delta": 0.5, "base": "x"},
    ]
    restored = from_json(raw).groups[0].verdicts[0].component_deltas
    assert restored == (ComponentDelta("B", None, 0.5, 0.5),)
    from k4bench.blame.prompt import component_lines
    assert component_lines("mean_time_s", restored)[1] == "      B: newly present at 0.5 s/event"


def test_a_version_switch_survives_the_round_trip():
    # The blame CLI reads report.json back; a window end or history point that
    # lost its detector would read as an ordinary release boundary there.
    verdict = _confirmed_with_evidence()
    verdict = dataclasses.replace(
        verdict,
        detector="ALLEGRO_o1_v04", last_accepted_detector="ALLEGRO_o1_v03",
        history=(
            dataclasses.replace(verdict.history[0], detector="ALLEGRO_o1_v03"),
            verdict.history[1],
        ),
    )
    restored = _round_trip(verdict)
    assert restored.spans_detector_switch
    assert (restored.base_detector, restored.onset_run_detector) == (
        "ALLEGRO_o1_v03", "ALLEGRO_o1_v04",
    )
    assert [p.detector for p in restored.history] == ["ALLEGRO_o1_v03", None]
