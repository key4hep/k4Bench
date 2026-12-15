from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from k4bench.analysis.loader import failed_config_mask, run_key, run_keys, with_cpu_efficiency
from k4bench.analysis.plots._theme import _TEMPLATE
from k4bench.metrics import metric_title
from remote_cache import cached_fetch_summaries
from tabs._historical_trends import render_stability_expander
from tabs._regression_flags import SEVERITY_RANK, add_severity_markers, render_flag_pills
from tabs._reliability import resolve_reliability_filter
from ui_utils import (
    DASHES,
    PALETTES,
    SYMBOLS,
    control_group,
    control_row,
    display_options,
    legend_below,
    opacity_control,
    palette_control,
    smooth_lines_control,
    style_cycling_control,
    style_cycling_flags,
    to_rgba,
)


_METRICS = [
    # Row 1 — performance: how fast, how many events, how efficiently
    ("wall_time_s", metric_title("wall_time_s")),
    ("events_per_sec", metric_title("events_per_sec")),
    ("cpu_efficiency", metric_title("cpu_efficiency")),
    # Row 2 — resources: CPU, memory, OS pressure
    ("user_cpu_s", metric_title("user_cpu_s")),
    ("peak_rss_mb", metric_title("peak_rss_mb")),
    ("peak_vmem_mb", metric_title("peak_vmem_mb")),
    ("involuntary_ctx_switches", metric_title("involuntary_ctx_switches")),
]

#: Memory metrics whose run-to-run movement is reported under the figure.
_STABILITY_METRICS = ["peak_vmem_mb", "peak_rss_mb"]

#: Plotted panels that carry a regression flag, mapped to the metric whose
#: verdict supplies it. Throughput has none of
#: its own — it is exactly ``n_events / wall_time_s`` (see the note on
#: ``catalog.RUN_METRICS``), so a throughput regression *is* a wall-time
#: regression inverted, and it borrows ``wall_time_s``'s verdict. CPU efficiency
#: and context switches aren't judged nightly, so they never ring a point.
_FLAG_SOURCE_METRIC = {
    "wall_time_s": "wall_time_s",
    "user_cpu_s": "user_cpu_s",
    "peak_vmem_mb": "peak_vmem_mb",
    "events_per_sec": "wall_time_s",
}


def _severity_lookup(
    data_url: str | None,
    suite: str | None,
    detector: str | None,
    platform: str | None,
    sample: str | None,
    run_ids: tuple[str, ...],
) -> dict[tuple[str, str, str], str]:
    """``{(label, run key, metric): severity}`` for the selected detector (see
    :func:`~k4bench.analysis.loader.run_key`).

    Reads the summaries of *suite*'s nightly reports for *run_ids* (report
    dates — a run dir's name is its report date) and keeps the run-level
    verdicts scoped to this detector/platform/sample. Keyed on the **run** that earned the verdict,
    because that run is what the reliability filter drops: a flag is evidence
    about one measurement, and joining on the nightly tag instead would let it
    survive on a sibling run of the same tag after its own run was excluded —
    or on a run of another release filed under the same date.
    :func:`_tag_severity` reduces this to the plotted point afterwards, over the
    runs still on the chart.

    *run_ids* must cover **every** run in the window, not just the ones the
    same-tag dedup keeps, so the reduction can see a flag the dedup drops. Empty
    when remote data is unavailable, so the caller draws no flags.
    """
    if not (data_url and suite and detector and platform and sample and run_ids):
        return {}
    summaries = cached_fetch_summaries(data_url, suite, run_ids)
    lookup: dict[tuple[str, str, str], str] = {}
    for summary in summaries.values():
        values = summary.values
        values = values[
            (values["detector"] == detector)
            & (values["platform"] == platform)
            & (values["sample"] == sample)
        ]
        for label, run_id, release, metric, severity in zip(
            values["label"], values["run_id"], values["release_date"],
            values["metric"], values["severity"], strict=True,
        ):
            key = (label, run_key(run_id, release), metric)
            if SEVERITY_RANK.get(severity, 0) > SEVERITY_RANK.get(lookup.get(key), 0):
                lookup[key] = severity
    return lookup


def _tag_severity(
    per_run: dict[tuple[str, str, str], str],
    runs: pd.DataFrame,
) -> dict[tuple[str, str, str], str]:
    """Reduce :func:`_severity_lookup`'s per-run verdicts onto the plotted point:
    ``{(label, k4h_release, metric): worst severity}``.

    This chart's x-axis is the Key4hep nightly **tag**, so a point is a
    *release*, not a run — and a release is the unit the engine itself judges on
    (:class:`k4bench.regression.models.ReleasePoint`). Its severity is therefore
    the release's, reduced the way the engine reduces it: the **worst** of the
    release's runs. Nights of one tag are judged against a shared baseline but
    can still differ (the first strike is only a WATCH, a marginal night can come
    out OK, and reports predating the release-grouped engine confirm on a single
    night), and a flag must not be masked by a quieter sibling.

    That the plotted *value* comes from the newest run while the severity comes
    from the worst is deliberate, and is the same pairing
    ``k4bench.regression.history`` makes when it summarises a release — value
    from one reduction over the release's runs, severity from another. Anchoring
    the marker to a single run instead would need a per-run x-axis, which is what
    the regression drill-down is for (see ``tabs.reports._blame.run_point``).

    *runs* is the window's runs **after** the reliability filter and **before**
    the same-tag dedup — every measurement still standing, including the ones
    dedup is about to collapse away. Reducing over those rather than over every
    run in the window is what keeps the filter honest: an excluded run
    contributes no key here, so a release whose only flagged run was dropped
    stops flagging.
    """
    if "run_id" not in runs.columns:
        return {}
    tags = {
        (label, run): release
        for label, run, release in zip(
            runs["label"], run_keys(runs), runs["k4h_release"], strict=True,
        )
    }
    reduced: dict[tuple[str, str, str], str] = {}
    for (label, run, metric), sev in per_run.items():
        release = tags.get((label, run))
        if release is None:
            continue
        key = (label, release, metric)
        if SEVERITY_RANK.get(sev, 0) > SEVERITY_RANK.get(reduced.get(key), 0):
            reduced[key] = sev
    return reduced


def _render_timeseries(
    df: pd.DataFrame,
    labels: list[str],
    palette: list[str],
    line_shape: str,
    line_alpha: float,
    use_dash: bool,
    use_marker: bool,
    severity: dict[tuple[str, str, str], str] | None = None,
    show_confirmed: bool = False,
    show_watch: bool = False,
    failures: pd.DataFrame | None = None,
) -> None:
    """Render the main time-series subplot figure.

    *labels* is every configuration in the trend window, which fixes the colour
    each one gets: a run missing from *df* still consumes its palette slot, so a
    configuration keeps its colour on a window where another one has no data.

    *severity* is the ``{(label, k4h_release, metric): severity}`` map from
    :func:`_severity_lookup`; when *show_confirmed*/*show_watch* are set the
    matching tags get a regression flag ring on the flagged panels
    (:data:`_FLAG_SOURCE_METRIC`), identical to the Overview tab.
    """
    marker_alpha = max(0.1, line_alpha - 0.2)

    if failures is not None and not failures.empty:
        df = pd.concat([df, failures], ignore_index=True)
    present_metrics = [(col, label) for col, label in _METRICS if col in df.columns]
    if not present_metrics:
        st.warning("No supported metrics found for the current dataframe.")
        return

    unique_dates = sorted(pd.to_datetime(df["x_date"].dropna().unique()))
    tick_labels  = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in unique_dates]
    n = len(present_metrics)

    # Lay out metrics in a 3-column grid (ceil(n/3) rows x 3 cols)
    n_cols = min(n, 3)
    n_rows = -(-n // n_cols)   # ceiling division

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        shared_xaxes="all",
        horizontal_spacing=0.08,
        vertical_spacing=0.14,   # room for per-row x-tick labels
    )

    for cfg_idx, cfg_label in enumerate(labels):
        cfg_df = df[df["label"] == cfg_label].sort_values("x_date")
        if cfg_df.empty:
            continue
        n_colors     = len(palette)
        cycle        = cfg_idx // n_colors
        color        = palette[cfg_idx % n_colors]
        line_color   = to_rgba(color, line_alpha)
        marker_color = to_rgba(color, marker_alpha)
        dash         = DASHES [cycle % len(DASHES) ] if use_dash   else "solid"
        symbol       = SYMBOLS[cycle % len(SYMBOLS)] if use_marker else "circle"
        failed_mask = cfg_df.get(
            "_config_failed", pd.Series(False, index=cfg_df.index)
        ).astype(bool)
        line_df = cfg_df.loc[~failed_mask]
        custom = line_df[["run_date_str", "k4h_release"]].values

        for plot_idx, (metric_col, metric_label) in enumerate(present_metrics):
            row = plot_idx // n_cols + 1
            col = plot_idx %  n_cols + 1
            if not line_df.empty:
                fig.add_trace(
                    go.Scatter(
                        x=line_df["x_date"],
                        y=line_df[metric_col],
                        mode="lines+markers",
                        name=cfg_label,
                        legendgroup=cfg_label,
                        showlegend=(plot_idx == 0),
                        line=dict(color=line_color, width=2, shape=line_shape, dash=dash),
                        marker=dict(size=7, color=marker_color, symbol=symbol,
                                    line=dict(color=color, width=1.5)),
                        customdata=custom,
                        hovertemplate=(
                            f"<b>{cfg_label}</b><br>"
                            "Tag: %{customdata[1]} (%{x|%Y-%m-%d})<br>"
                            f"{metric_label}: %{{y:.4g}}<br>"
                            "CI run: %{customdata[0]}<extra></extra>"
                        ),
                    ),
                    row=row, col=col,
                )
            failed = cfg_df.loc[failed_mask & cfg_df[metric_col].notna()]
            if not failed.empty:
                add_severity_markers(
                    fig, failed, x_col="x_date", y_col=metric_col,
                    name_col="label", severity="FAILURE", hover_y="%{y:.4g}",
                    row=row, col=col,
                )

    # Regression flags on top of the judged panels — the same halo+badge
    # overlay as the Overview tab, matched to each plotted run by nightly tag.
    # The throughput panel borrows wall_time_s's verdict (see _FLAG_SOURCE_METRIC).
    flag_severities = (
        *(("CONFIRMED",) if show_confirmed else ()),
        *(("WATCH",) if show_watch else ()),
    )
    if severity and flag_severities:
        failed = df.get(
            "_config_failed", pd.Series(False, index=df.index)
        ).astype(bool)
        healthy_panel = df.loc[~failed]
        for plot_idx, (metric_col, _) in enumerate(present_metrics):
            src_metric = _FLAG_SOURCE_METRIC.get(metric_col)
            if src_metric is None:
                continue
            row = plot_idx // n_cols + 1
            col = plot_idx %  n_cols + 1
            panel = healthy_panel.assign(_severity=[
                severity.get((lbl, rel, src_metric))
                for lbl, rel in zip(
                    healthy_panel["label"], healthy_panel["k4h_release"]
                )
            ])
            for sev in flag_severities:
                flagged = panel[panel["_severity"] == sev]
                if not flagged.empty:
                    add_severity_markers(
                        fig, flagged, x_col="x_date", y_col=metric_col,
                        name_col="label", severity=sev, hover_y="%{y:.4g}",
                        row=row, col=col,
                    )

    # Show tick labels on every row; axis title only on the bottom row.
    fig.update_xaxes(
        type="date",
        tickmode="array",
        tickvals=unique_dates,
        ticktext=tick_labels,
        tickangle=-30,
        showticklabels=True,
        title_text="",          # suppress by default; added to bottom row below
    )
    for col in range(1, n_cols + 1):
        fig.update_xaxes(title_text="Key4hep Nightly Tag", row=n_rows, col=col)

    for plot_idx, (_, metric_label) in enumerate(present_metrics):
        ykey = "yaxis" if plot_idx == 0 else f"yaxis{plot_idx + 1}"
        fig.update_layout({ykey: {"title": {"text": f"<b>{metric_label}</b>"}}})

    t_margin  = 40
    plot_h    = n_rows * 350
    # tick_clearance=75: rotated (-30°) date ticks + "Key4hep Nightly Tag" title.
    legend, b_margin = legend_below(
        len(labels), tick_clearance=75,
        entry_width=200, font_size=12,
    )
    fig.update_layout(
        template=_TEMPLATE,
        height=plot_h + t_margin + b_margin,
        margin=dict(l=20, r=20, t=t_margin, b=b_margin),
        legend=legend,
    )

    st.plotly_chart(fig, width="stretch", key="trends_timeseries_chart")



def render(
    trend_df: pd.DataFrame | None,
    reliability: dict[str, bool | None] | None = None,
    *,
    data_url: str | None = None,
    suite: str | None = None,
    detector: str | None = None,
    platform: str | None = None,
    sample: str | None = None,
) -> None:
    if trend_df is None:
        st.info("No trend data available. Run the nightly benchmark at least once.")
        return

    _trends_body(
        trend_df, reliability,
        data_url=data_url, suite=suite, detector=detector, platform=platform, sample=sample,
    )


@st.fragment
def _trends_body(
    trend_df: pd.DataFrame,
    reliability: dict[str, bool | None] | None,
    *,
    data_url: str | None,
    suite: str | None,
    detector: str | None,
    platform: str | None,
    sample: str | None,
) -> None:
    """Run Trends' controls, data prep and figures, scoped to a fragment so a
    style tweak or a Confirmed/Watch pill reruns only this block — not the whole
    app (sidebar, trend loads, reliability map). *trend_df* is loaded once
    outside it (``section_dispatch.PageContext.trend_results``) and replayed on
    a fragment rerun, which also reuses the cached nightly reports behind the
    flag lookup rather than re-issuing the threaded HTTPS fetch whose shutdown
    can race a rerun.
    """
    # Keep failed values for diagnostic markers, but never let them replace a
    # healthy rerun's ordinary line point for the same nightly tag.
    trend_df = trend_df.copy()
    trend_df["_config_failed"] = failed_config_mask(trend_df)

    # Every surviving configuration in the window is plotted; there is no
    # config selector here, so this is both the palette-sizing hint and trace
    # order.
    labels = sorted(trend_df["label"].dropna().unique()) if "label" in trend_df.columns else []

    # ── Control row: regression pills, run scope and display, on the right ─
    # Nothing here picks what is looked at, so the row's left stays empty. The
    # pills stay on the page because they change *which* nights are marked,
    # beside the run scope as on the Overview; everything that only changes how
    # the lines are drawn lives in the popover.
    _, actions = control_row(border=True)
    with actions:
        overlays = control_group()
        with overlays:
            show_confirmed, show_watch = render_flag_pills("trends_flags")
            reliability_slot = st.empty()
        display_options_slot = st.empty()
    display = display_options(
        palette_control("trends_palette", len(labels)),
        style_cycling_control("trends_style"),
        opacity_control("trends_alpha", default=0.75),
        smooth_lines_control("trends_smooth"),
        key_prefix="trends_display",
        slot=display_options_slot,
    )

    palette    = PALETTES[display["palette"]]
    alpha      = display["alpha"]
    line_shape = "spline" if display["smooth"] else "linear"
    use_dash, use_marker = style_cycling_flags(display["style"])

    # ── Data prep ─────────────────────────────────────────────────────────────
    # Dates and x_date are already normalised by cached_load_trend_results.
    df = trend_df.copy()
    df["x_date"]   = pd.to_datetime(df["x_date"])
    df["run_date"] = pd.to_datetime(df["run_date"])
    df = df.dropna(subset=["x_date"])
    if df.empty:
        st.warning("No dated trend data in the selected window.")
        return
    # Every run in the window, captured *before* the reliability filter and the
    # same-tag dedup below — the flag lookup must fetch the reports of the runs
    # both of them drop, since a dropped run's report can still carry the worse
    # verdict for its tag. Keeping the fetch set independent of the toggle also
    # means toggling reuses the cached reports rather than re-issuing a threaded
    # HTTPS fetch (whose shutdown can race a rerun); which of those verdicts
    # actually reach the plot is decided by _tag_severity, not here.
    all_run_ids = tuple(sorted(df["run_id"].dropna().unique())) if "run_id" in df.columns else ()

    window_tags = df["x_date"].nunique()

    # Derived metrics are needed for both the healthy line and failed markers.
    df = with_cpu_efficiency(df)

    # ── Reliability filter ──────────────────────────────────────────────────────
    # Reliability is a per-run verdict (one machine condition per run, shared by
    # all its configs), computed once per page from the full trend
    # (``section_dispatch.PageContext.reliability``) so it matches the Machine
    # Info tab's verdict for the same run.
    #
    # Applied *before* the same-tag dedup below, so excluding a run means the run
    # is gone rather than the tag: a tag whose newest run is unreliable falls back
    # to its newest reliable one instead of dropping off the chart entirely.
    # Reliable only hides the failed configs' markers too.
    judgeable_runs = df[~df["_config_failed"]]
    healthy_runs, _excluded, failed_runs = resolve_reliability_filter(
        judgeable_runs, reliability,
        key="trends_exclude_unreliable", slot=reliability_slot,
        failed=df[df["_config_failed"]],
    )

    # ── Data range ──────────────────────────────────────────────────────────────
    # The tags on the chart: a line point or a failed-config marker each. A tag
    # whose every run the filter dropped has neither, so it is counted apart
    # rather than left in a range the chart does not show.
    shown_tags = pd.concat([healthy_runs["x_date"], failed_runs["x_date"]])
    if not shown_tags.empty:
        n_shown = shown_tags.nunique()
        hidden = window_tags - n_shown
        st.caption(
            f"Data range: **{shown_tags.min():%Y-%m-%d}** → "
            f"**{shown_tags.max():%Y-%m-%d}** "
            f"({n_shown} nightly tag{'s' if n_shown != 1 else ''}"
            + (f" · {hidden} hidden as unreliable or failed" if hidden else "") + ")"
        )
    if healthy_runs.empty and failed_runs.empty:
        return

    # A tag's ordinary line point comes only from successful runs. Failed
    # reruns remain separate markers at their measured values, so neither run
    # can erase or impersonate the other during the one-point-per-tag collapse.
    df = healthy_runs.loc[
        healthy_runs.groupby(["label", "x_date"])["run_date"].idxmax()
    ].reset_index(drop=True) if not healthy_runs.empty else healthy_runs.copy()
    df["run_date_str"] = df["run_date"].dt.strftime("%Y-%m-%d").fillna("unknown")

    # ── Regression flags ────────────────────────────────────────────────────────
    # Sourced from the same nightly reports as the Overview/Regressions tabs and
    # joined per run, so a flag here means exactly what it means there. Only
    # fetched when a flag is actually switched on. The per-run verdicts are then
    # reduced onto the plotted point over the runs that survived the filter, so a
    # flag disappears with the run that earned it.
    severity: dict[tuple[str, str, str], str] = {}
    if (show_confirmed or show_watch) and all_run_ids:
        severity = _tag_severity(
            _severity_lookup(data_url, suite, detector, platform, sample, all_run_ids),
            healthy_runs,
        )

    # ── Time-series plots ──────────────────────────────────────────────────────
    _render_timeseries(
        df, labels, palette, line_shape, alpha, use_dash, use_marker,
        severity, show_confirmed, show_watch, failed_runs,
    )

    # Every successful run, before the same-tag collapse, which would discard
    # the same-release repeats the stability table is built from. Unreliable
    # runs are dropped inside regardless of the toggle.
    render_stability_expander(
        judgeable_runs, _STABILITY_METRICS, reliability, key="trends_stability",
    )
