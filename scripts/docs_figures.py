"""Draw the figures of the documentation from benchmark results, for its light and dark theme.

    pip install plotly pandas requests playwright && playwright install chromium
    python scripts/docs_figures.py subdetector-cost logs/sweep-1 logs/sweep-2 logs/sweep-3
    python scripts/docs_figures.py algorithms logs/CLDReconstruction
    python scripts/docs_figures.py memory-history

Each command writes docs/assets/figures/<name>-light.png and -dark.png. The first averages repeated
sweeps, the second compares a k4run benchmark's variant with its baseline, and the last reads the
public nightly reports. The pages using a figure say which runs it shows.
"""

from __future__ import annotations

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from k4bench import remote  # noqa: E402
from k4bench.analysis import (  # noqa: E402
    load_component_timing,
    load_event_timing,
    load_region_timing,
    load_results,
)

FIGURES = ROOT / "docs/assets/figures"
STORE = "https://k4bench-data.web.cern.ch"
WIDTH = 760

#: Colours of the site's two themes: text, grid lines, then the series.
THEMES = {
    "light": ("#1f2328", "#d8dee4", ("#16b05f", "#2a78d6", "#eda100")),
    "dark": ("#e6edf3", "#30363d", ("#16b05f", "#338ced", "#d28e05")),
}


def subdetector_cost(*sweeps: str) -> go.Figure:
    """What each removed subdetector costs, by three measures, averaged over *sweeps*."""
    rows = []
    n_events = set()
    for sweep in sweeps:
        runs = load_results(sweep).set_index("label")
        n_events |= set(runs["n_events"])
        wall = runs["wall_time_s"]
        loop = {k: v["event_time_s"].sum() for k, v in load_event_timing(sweep).items()}
        inside = load_region_timing(sweep, ["baseline"])["baseline"]["at_location"].sum()
        for label in wall.index.drop("baseline"):
            name = label.removeprefix("no_")
            rows.append({
                "name": name,
                "Stepping time inside it": inside[name],
                "Event loop saved by removing it": loop["baseline"] - loop[label],
                "Total time saved by removing it": wall["baseline"] - wall[label],
            })
    if len(n_events) != 1:
        raise SystemExit(f"The runs have different numbers of events: {sorted(n_events)}")
    table = pd.DataFrame(rows).groupby("name").mean()
    print(table.round(1).to_string())
    return grouped_bars(table.sort_values("Stepping time inside it"), f"Time for {n_events.pop()} events [s]")


def algorithms(run: str) -> go.Figure:
    """The mean time per event of the algorithms that take the most, without the first event."""
    names = {"baseline": "Baseline", "variant_truth_tracking": "With --truthTracking"}
    table = pd.DataFrame({
        names[label]: timing.execute["wall_s"].iloc[1:].mean()
        for label, timing in load_component_timing(run).items()
    })
    table = table[table.max(axis=1) > 0.1]
    table = table.loc[table.max(axis=1).sort_values().index]
    print(table.round(3).to_string())
    return grouped_bars(table, "Mean time per event [s]", digits=2)


def memory_history() -> go.Figure:
    """The nightly peak virtual memory of four detectors' 10 GeV electron baselines."""
    nights = [d for d in remote.list_report_dates(STORE, "sim", indexed=True)
              if "2026-11-21" <= d <= "2026-12-24"]

    def one(night: str) -> pd.DataFrame | None:
        summary = remote.fetch_report_summary(STORE, "sim", night, strict=True)
        if summary is None:  # a night without a summary
            return None
        values = pd.DataFrame(summary["values"])
        values = values[(values["metric"] == "peak_vmem_mb") & (values["label"] == "baseline")]
        return values.join(pd.DataFrame(summary["groups"])[["detector", "sample"]], on="group")

    with ThreadPoolExecutor(6) as pool:
        rows = pd.concat(pool.map(one, nights))
    rows = rows[rows["sample"] == "single_e-_10GeV"].drop_duplicates(["detector", "run_id"])
    figure = go.Figure()
    for detector in ("IDEA_o1_v04", "ALLEGRO_o1_v04", "CLD_o2_v09", "SiD"):
        line = rows[rows["detector"] == detector].sort_values("run_id")
        gb = line["value"] / 1024
        figure.add_scatter(x=line["run_id"], y=gb, mode="lines+markers", showlegend=False,
                           line_width=2, marker_size=5)
        figure.add_annotation(x=line["run_id"].iloc[-1], y=gb.iloc[-1], text=detector,
                              xanchor="left", xshift=8, showarrow=False)
    figure.update_xaxes(title_text="Night of the run", type="date", tickformat="%-d %b",
                        showgrid=False, range=["2026-11-20", "2026-12-25"])
    figure.update_yaxes(title_text="Peak virtual memory [GB]", rangemode="tozero")
    figure.update_layout(height=400, margin_r=130)
    return figure


def grouped_bars(table: pd.DataFrame, title: str, digits: int = 0) -> go.Figure:
    """One row per index entry of *table*, one bar per column, each with its value."""
    figure = go.Figure([
        go.Bar(name=column, y=table.index, x=table[column], orientation="h",
               texttemplate=f"%{{x:.{digits}f}}", textposition="outside", cliponaxis=False,
               marker_cornerradius=3)
        for column in table.columns
    ])
    # A horizontal bar chart is read from the top, and Plotly draws it from the bottom
    figure.data = figure.data[::-1]
    figure.update_layout(
        height=100 + len(table) * (24 * len(table.columns) + 18), bargap=0.25, bargroupgap=0.12,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "traceorder": "reversed"},
    )
    figure.update_xaxes(title_text=title)
    figure.update_yaxes(showgrid=False, ticksuffix="  ")
    return figure


def save(figure: go.Figure, name: str) -> None:
    """Write *figure* as a PNG for each theme, on a transparent background."""
    with sync_playwright() as playwright, tempfile.TemporaryDirectory() as scratch:
        browser = playwright.chromium.launch()
        for theme, (ink, grid, colours) in THEMES.items():
            for index, trace in enumerate(reversed(figure.data)):
                # Lines are named at their ends and share a colour, bars are told apart by theirs
                trace.marker.color = colours[index if trace.type == "bar" else 0]
            margin = figure.layout.margin
            figure.update_layout(
                template="none", width=WIDTH, font={"size": 14, "color": ink, "family": "Inter, Arial"},
                xaxis_title_font_size=14, yaxis_title_font_size=14,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin={"l": 60, "r": margin.r or 50, "t": 40, "b": 55},
            )
            figure.update_xaxes(gridcolor=grid, zeroline=False)
            figure.update_yaxes(gridcolor=grid, zeroline=False, automargin=True)
            page_file = Path(scratch) / "figure.html"
            figure.write_html(page_file, config={"displayModeBar": False})
            page = browser.new_page(
                viewport={"width": WIDTH + 20, "height": int(figure.layout.height) + 20},
                device_scale_factor=2,
            )
            page.goto(page_file.as_uri())
            page.wait_for_timeout(500)
            page.locator(".plotly-graph-div").screenshot(
                path=FIGURES / f"{name}-{theme}.png", omit_background=True
            )
            page.close()
        browser.close()


COMMANDS = {
    "subdetector-cost": subdetector_cost,
    "algorithms": algorithms,
    "memory-history": memory_history,
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(__doc__, file=sys.stderr)
        return 2
    save(COMMANDS[argv[0]](*argv[1:]), argv[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
