"""
Interactive Pareto-frontier explorer for DEA results of redistricting plans.

A standalone PyQt5 desktop app: it runs the DEA itself (the same calculation
as the parallel-coordinates script, dea_pcp.py). Its window layout is in
dea_frontier_app_qt.ui, which must sit in the same folder as this file.

  * a start window: open plan files or a folder (or drop them on the
    window), or the repo's example plans. The app reads the state from the
    plans and asks only for the base data that state still needs, then
    remembers it
  * a scatter plot of any two metrics, with every axis oriented so that
    up and right are better
  * the DEA-frontier plans in crimson
  * the n plans closest to the frontier (highest DEA scores among the
    off-frontier plans) in blue, with a slider for n
  * optionally, all other plans in light gray, and the 2-metric Pareto
    frontier as a dashed staircase line
  * a side panel with an overview of the plans: counts and the range of
    each metric
  * hover over a plan to see its values; click it to see its name, status
    and score under the chart, and in the side panel its metrics, its
    percentile on each one, the values it would need to reach the frontier,
    and its frontier peers (click a peer to jump to it)
  * a choice of county-split measure (split counties, county split pieces,
    spill ratio, or Herfindahl index); changing it rescores every plan. The
    axis dropdowns call it "County splits" whichever measure is chosen
  * zooming keeps the same zoom when you switch metrics: each axis shows the
    same share of its metric's range as before

Note: the DEA frontier uses ALL metrics at once, so a crimson plan can sit
inside the dashed 2-metric line. That's expected: it earns its place on the
frontier with a metric that isn't on the current axes.

Plan status
-----------
The side panel labels each plan with one of the names in STATUS_LABELS.
These avoid the economics term "efficient":

  on frontier          no blend of other plans beats it
  on frontier (weak)   scores 1, but could still improve one metric without
                       losing on any other. Drawn as amber diamonds. Only
                       radial scoring (run_dea, used for --csv and for
                       make_mock_metrics) produces this.
  off frontier         a blend of frontier plans beats it

Real plans loaded from files are scored with SBM (slacks-based measure),
which counts that leftover room in the score itself. Under SBM a "weak"
plan scores below 1, so real plans are only ever on or off the frontier.

Usage
-----
    pip install PyQt5 pyqtgraph scipy pandas numpy
    python dea_frontier_app_qt.py                     # load plan files
    python dea_frontier_app_qt.py --csv metrics.csv   # a metrics table
    python dea_frontier_app_qt.py --n 15

Close the window to stop the app.

In code (functions take DataFrames, not file paths):

    results = run_dea(metrics_df)
    show_app(results)

Layout and code
---------------
The .ui file holds the layout: title, controls, chart, and side panel. Edit
it in Qt Designer. The chart is a pyqtgraph PlotWidget, placed in Designer as
a QGraphicsView "promoted" to PlotWidget with header file ``pyqtgraph``.
This file finds the widgets by the names they have in the .ui file
(``xCombo``, ``nSlider``, ``plotWidget``, ...), so keep those names when
editing the layout. The plan strip under the chart and the side panel
change with each plan, so their contents are built here in code. The start
window is small and built here in code too.

The data columns keep the standard DEA names (DEA_Efficient, DEA_Status with
values "efficient", "weakly efficient", "inefficient"), as in dea_pcp.py, so
saved results stay compatible. Only the text shown in the window changes.

Requirements: PyQt5, pyqtgraph, numpy, pandas, scipy
"""

import argparse
import html
import json
import sys
import warnings
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from scipy.optimize import linprog

# PyQt5 must be imported before pyqtgraph, so pyqtgraph uses it rather than
# another Qt binding (PyQt6, PySide6) that may also be installed.
from PyQt5 import uic
from PyQt5.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (QApplication, QComboBox, QDialog,
                             QDialogButtonBox, QFileDialog, QFormLayout,
                             QFrame, QGridLayout, QHBoxLayout, QLabel,
                             QLineEdit, QMainWindow, QMessageBox,
                             QProgressBar, QProgressDialog, QPushButton,
                             QToolButton, QVBoxLayout, QWidget)
import pyqtgraph as pg

from redistricting import plan_metrics
from redistricting.DEA import dea
from redistricting.us_states import STATES, state_name

# Window layout, made in Qt Designer.
UI_FILE = Path(__file__).with_suffix(".ui")

# The repo's example plans and their base data, for the Example plans button
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE_PLANS = EXAMPLES / "plans" / "pa_senate"
EXAMPLE_BASE_DATA = EXAMPLES / "base_data" / "pa"
EXAMPLE_STATE = "42"
EXAMPLE_COLUMNS = {"shapes_geoid": "GEOID20", "geoid": "GEOID20",
                   "population": "pop", "county": "county",
                   "dem": "ndv", "rep": "nrv"}

# Base data dialog: the label for each plan_metrics.ATTRIBUTE_ROLES entry,
# and common column names to guess from, best first (any case).
ROLE_LABELS = {
    "shapes_geoid": "Shapes GEOID",
    "geoid": "Table GEOID",
    "population": "Population",
    "county": "County",
    "dem": "Democratic votes",
    "rep": "Republican votes",
}
COLUMN_GUESSES = {
    "shapes_geoid": ["GEOID20", "GEOID", "GEOID10"],
    "geoid": ["GEOID20", "GEOID", "GEOID10"],
    "population": ["pop", "population", "P0010001", "TOTPOP", "tot_pop"],
    "county": ["county", "COUNTYFP20", "COUNTYFP", "county_name"],
    "dem": ["ndv", "dem", "dem_votes", "votes_dem"],
    "rep": ["nrv", "rep", "rep_votes", "votes_rep"],
}
COUNTY_FROM_GEOID = "From the GEOID (state + county code)"

TITLE = "DEA Frontier of Prospective Redistricting Plans"

# What the start window says. Rich text.
START_TEXT = """
<p>Find the redistricting plans that no other plan beats on every metric:
the <b>DEA frontier</b>.</p>
<p>Open the plans you want to compare: CSV files exported from Dave's
Redistricting App, by block or by <i>Precinct Assignment</i>. Open the
files, a folder of them, or drop either on this window. The app then tells
you what other files it needs for your state.</p>
<p>New here? Click <b>Example plans</b>: 50 citizen plans for the
Pennsylvania Senate.</p>
"""

# The base data dialog: one entry per file. Each hint says what the file
# must hold; any file name works. The example names the public file for
# the state: {fips}, {abbr} and {abbr_lower} are its FIPS and postal codes.
SHAPES_FILE = ("Voting district shapes",
               "A shapes file with one shape per voting district and its "
               "GEOID, for compactness. For example, the Census TIGER/Line "
               "file <code>tl_2020_{fips}_vtd20.zip</code>.")
TABLE_FILE = ("Population and votes",
              "A CSV with one row per voting district: GEOID, population, "
              "and Democratic and Republican votes. For example, ALARM's "
              "<code>{abbr_lower}_2020_vtd.csv</code>.")
BLOCK_FILE = ("Census blocks",
              "Your plans assign census blocks. The app needs each block's "
              "GEOID, voting district and population, to count each "
              "block's people in its own district. For example, the Census "
              "redistricting data <code>{abbr_lower}2020.pl.zip</code>, or "
              "a CSV with those three columns.")

# Column name -> True if higher values are better, False if lower is better.
# Edit this (or pass your own dict) to match your collaborators' output table.
DEFAULT_METRICS: dict[str, bool] = {
    "Compactness": True,      # e.g. mean Polsby-Popper, 0-1
    "County_Splits": False,   # count of split counties
    "Pop_Dev_Pct": False,     # max population deviation, percent
    "Partisan_Gap": False,    # e.g. |efficiency gap| or partisan bias
}

# County-split measures in the mock data (and a --csv table that has these
# columns). Any of them can replace County_Splits in DEFAULT_METRICS.
MOCK_COUNTY_METHODS: dict[str, bool] = {
    "County_Splits": False,        # counties split between 2+ districts
    "County_Split_Pieces": False,  # district pieces inside split counties
    "Spill_Ratio": False,          # share of people outside their county's main district
    "County_HHI": True,            # Herfindahl index; 1 = no county split
}

DISPLAY_NAMES: dict[str, str] = {
    "Compactness": "Compactness (PP)",
    "County_Splits": "Split Counties",
    "County_Split_Pieces": "County Split Pieces",
    "Spill_Ratio": "Spill Ratio",
    "County_HHI": "Herfindahl Index",
    "Pop_Dev_Pct": "Pop. Deviation (%)",
    "Partisan_Gap": "Partisan Gap",
}

TOL = 1e-6

# The axis dropdowns' name for the county-split metric, whichever measure
# the County-split measure dropdown has chosen.
COUNTY_AXIS_NAME = "County splits"

# Display names for the metrics in plan_metrics.DIRECTION and
# plan_metrics.COUNTY_SPLIT_DIRECTION.
PLAN_METRIC_NAMES: dict[str, str] = {
    "polsby_popper": "Polsby-Popper (mean)",
    "max_pop_deviation": "Max Pop. Deviation (%)",
    "split_counties": "Split Counties",
    "county_split_intersections": "County Split Pieces",
    "spill_ratio": "Spill Ratio",
    "county_hhi": "Herfindahl Index",
    "efficiency_gap": "Efficiency Gap (abs)",
}

# DEA_Status value -> what the window calls it. Change the wording here.
STATUS_LABELS: dict[str, str] = {
    "efficient": "on frontier",
    "weakly efficient": "on frontier (weak)",
    "inefficient": "off frontier",
}

# Share of a metric's range added on each side of the full view.
VIEW_PADDING = 0.1


# --------------------------------------------------------------------------
# Mock data
# --------------------------------------------------------------------------
def make_mock_metrics(n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Synthetic plan metrics with realistic trade-offs.

    Unlike independent random columns, these build in tension between goals
    (more compact plans tend to split more counties, tighter population
    balance costs a little compactness), so the DEA frontier is meaningful.
    """
    rng = np.random.default_rng(seed)
    quality = rng.uniform(0, 1, n)        # overall plan quality
    tradeoff = rng.uniform(0, 1, n)       # compactness-vs-county-splits lean

    compactness = 0.20 + 0.30 * quality * (0.5 + 0.5 * tradeoff) + rng.normal(0, 0.02, n)
    county_splits = np.round(4 + 14 * (1 - quality) * (0.4 + 0.6 * tradeoff)
                             + rng.normal(0, 1.5, n))
    pop_dev = 0.05 * (1 - quality) ** 1.5 + 0.004 * tradeoff + np.abs(rng.normal(0, 0.003, n))
    partisan_gap = np.abs(0.08 * (1 - quality) * rng.uniform(0.3, 1.0, n) + rng.normal(0, 0.01, n))
    splits = np.clip(county_splits, 0, None).astype(int)

    # The other county-split measures, drawn after everything above so the
    # columns above stay the same for a given seed. They follow the split
    # count but not exactly, so each one gives a somewhat different frontier.
    pieces = 2 * splits + rng.poisson(0.35 * splits)     # >= 2 per split county
    spill = 0.0045 * splits * rng.uniform(0.6, 1.4, n)   # 0 when nothing is split
    hhi = 1 - spill * rng.uniform(1.3, 1.7, n)           # 1 when nothing is split

    return pd.DataFrame({
        "Plan_ID": [f"Plan_{i:03d}" for i in range(1, n + 1)],
        "Compactness": np.clip(compactness, 0.05, 0.95).round(4),
        "County_Splits": splits,
        "Pop_Dev_Pct": np.clip(pop_dev, 0.0, None).round(4),
        "Partisan_Gap": partisan_gap.round(4),
        "County_Split_Pieces": pieces,
        "Spill_Ratio": spill.round(4),
        "County_HHI": hhi.round(4),
    })


# --------------------------------------------------------------------------
# DEA
# --------------------------------------------------------------------------
def pareto_nondominated(values: np.ndarray, higher_better: np.ndarray) -> np.ndarray:
    """Boolean mask of plans not dominated by any other plan.

    values: (n, m) array; higher_better: (m,) bool array.
    """
    v = np.where(higher_better, values, -values)  # flip so higher is always better
    n = v.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        ge = np.all(v >= v[i], axis=1)
        gt = np.any(v > v[i], axis=1)
        if np.any(ge & gt):
            mask[i] = False
    return mask


def _solve_bcc(X, Y, x_o, y_o, orientation, x_scale, y_scale):
    """Two-phase BCC model for a single plan against reference set (X, Y).

    X: (k, m_in) inputs of reference plans; Y: (k, m_out) outputs.
    Returns (score, input_slacks, output_slacks, lambdas).
    """
    k, m_in = X.shape
    m_out = Y.shape[1]
    bounds_l = [(0, None)] * k

    # ---- Phase 1: radial score.  Variables: [eff, lambda_1..k]
    c = np.zeros(1 + k)
    A_ub, b_ub = [], []
    if orientation == "input":
        c[0] = 1.0                                      # min theta
        for i in range(m_in):                           # sum l x_i - theta x_io <= 0
            A_ub.append(np.r_[-x_o[i], X[:, i]]); b_ub.append(0.0)
        for r in range(m_out):                          # -sum l y_r <= -y_ro
            A_ub.append(np.r_[0.0, -Y[:, r]]); b_ub.append(-y_o[r])
    else:
        c[0] = -1.0                                     # max phi
        for i in range(m_in):                           # sum l x_i <= x_io
            A_ub.append(np.r_[0.0, X[:, i]]); b_ub.append(x_o[i])
        for r in range(m_out):                          # phi y_ro - sum l y_r <= 0
            A_ub.append(np.r_[y_o[r], -Y[:, r]]); b_ub.append(0.0)
    A_eq = [np.r_[0.0, np.ones(k)]]                     # VRS convexity
    res1 = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=[1.0],
                   bounds=[(None, None)] + bounds_l, method="highs")
    if not res1.success:
        raise RuntimeError(f"Phase 1 LP failed: {res1.message}")
    eff = res1.x[0]

    # ---- Phase 2: max normalized slacks.  Variables: [lambda, s_in, s_out]
    n_var = k + m_in + m_out
    c2 = np.zeros(n_var)
    c2[k:k + m_in] = -1.0 / x_scale
    c2[k + m_in:] = -1.0 / y_scale
    A_eq2, b_eq2 = [], []
    for i in range(m_in):
        row = np.zeros(n_var); row[:k] = X[:, i]; row[k + i] = 1.0
        A_eq2.append(row)
        b_eq2.append(eff * x_o[i] if orientation == "input" else x_o[i])
    for r in range(m_out):
        row = np.zeros(n_var); row[:k] = Y[:, r]; row[k + m_in + r] = -1.0
        A_eq2.append(row)
        b_eq2.append(y_o[r] if orientation == "input" else eff * y_o[r])
    row = np.zeros(n_var); row[:k] = 1.0
    A_eq2.append(row); b_eq2.append(1.0)
    res2 = linprog(c2, A_eq=np.array(A_eq2), b_eq=b_eq2,
                   bounds=[(0, None)] * n_var, method="highs")
    if not res2.success:
        raise RuntimeError(f"Phase 2 LP failed: {res2.message}")

    lam = res2.x[:k]
    s_in = res2.x[k:k + m_in]
    s_out = res2.x[k + m_in:]
    score = eff if orientation == "input" else 1.0 / eff
    return score, s_in, s_out, lam


def run_dea(
    df: pd.DataFrame,
    id_col: str = "Plan_ID",
    metrics: dict[str, bool] | None = None,
    orientation: str = "input",
) -> pd.DataFrame:
    """Run BCC DEA on a table of plan metrics.

    Parameters
    ----------
    df : one row per plan, with an ID column and the metric columns.
    id_col : name of the plan ID column.
    metrics : {column: higher_is_better}. Defaults to DEFAULT_METRICS.
    orientation : "input"  - how far could the lower-is-better metrics shrink?
                  "output" - how far could the higher-is-better metrics grow?

    Returns a copy of df with added columns:
      DEA_Score       radial score, 0-1 (1 = on the frontier)
      DEA_Efficient   1 if score == 1 and all slacks are 0, else 0
      DEA_Status      "efficient", "weakly efficient", or "inefficient";
                      the window shows these as STATUS_LABELS
      Pareto_Optimal  1 if no other single plan beats it on every metric
      DEA_Peers       IDs of the efficient plans that benchmark this plan
      Slack_<metric>  remaining improvement possible on each metric after
                      the radial adjustment
    """
    metrics = metrics or DEFAULT_METRICS
    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'")
    missing = [c for c in [id_col, *metrics] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    data = df.dropna(subset=list(metrics)).reset_index(drop=True)
    if len(data) < len(df):
        print(f"Note: dropped {len(df) - len(data)} plan(s) with missing metric values.")

    in_cols = [m for m, hb in metrics.items() if not hb]
    out_cols = [m for m, hb in metrics.items() if hb]
    values = data[list(metrics)].to_numpy(dtype=float)
    if np.any(values < 0):
        raise ValueError("DEA requires non-negative metrics. Use absolute values "
                         "for signed measures like efficiency gap or mean-median.")

    # DEA needs at least one input and one output; pad with a constant if not.
    X_all = data[in_cols].to_numpy(dtype=float) if in_cols else np.ones((len(data), 1))
    Y_all = data[out_cols].to_numpy(dtype=float) if out_cols else np.ones((len(data), 1))
    if not in_cols and orientation == "input":
        print("Note: no lower-is-better metrics; switching to output orientation.")
        orientation = "output"
    if not out_cols and orientation == "output":
        print("Note: no higher-is-better metrics; switching to input orientation.")
        orientation = "input"

    # Reference set: only nondominated plans can span the frontier.
    nd = pareto_nondominated(values, np.array(list(metrics.values())))
    ref_idx = np.flatnonzero(nd)
    X_ref, Y_ref = X_all[ref_idx], Y_all[ref_idx]

    def _scale(a):
        s = a.max(axis=0) - a.min(axis=0)
        return np.where(s > 0, s, 1.0)
    x_scale, y_scale = _scale(X_all), _scale(Y_all)

    ids = data[id_col].astype(str).to_numpy()
    scores, s_ins, s_outs, peers = [], [], [], []
    for o in range(len(data)):
        score, s_in, s_out, lam = _solve_bcc(X_ref, Y_ref, X_all[o], Y_all[o],
                                             orientation, x_scale, y_scale)
        scores.append(score)
        s_ins.append(s_in)
        s_outs.append(s_out)
        peer_ids = [ids[ref_idx[j]] for j in np.flatnonzero(lam > TOL) if ref_idx[j] != o]
        peers.append(", ".join(peer_ids))

    out = data.copy()
    out["DEA_Score"] = np.clip(np.round(scores, 6), 0, 1)
    s_ins, s_outs = np.array(s_ins), np.array(s_outs)
    norm_slack = np.c_[s_ins / x_scale, s_outs / y_scale]
    has_slack = np.any(norm_slack > 1e-5, axis=1)
    on_frontier = out["DEA_Score"].to_numpy() >= 1 - 1e-6

    out["DEA_Efficient"] = (on_frontier & ~has_slack).astype(int)
    out["DEA_Status"] = np.select(
        [on_frontier & ~has_slack, on_frontier & has_slack],
        ["efficient", "weakly efficient"], default="inefficient")
    out["Pareto_Optimal"] = nd.astype(int)
    out["DEA_Peers"] = np.where(out["DEA_Efficient"] == 1, "", peers)
    for i, col in enumerate(in_cols):
        out[f"Slack_{col}"] = np.round(s_ins[:, i], 6)
    for r, col in enumerate(out_cols):
        out[f"Slack_{col}"] = np.round(s_outs[:, r], 6)
    return out


# Same colors as the parallel coordinates plot.
FRONTIER = "#dc143c"   # crimson
NEAR = "#4a78a8"       # steel blue
OTHER = "#c4c8ce"      # light gray
INK = "#1f2933"
MUTED = "#6b7280"
RULE = "#e5e7eb"

STATUS_COLORS = {"efficient": FRONTIER, "weakly efficient": "#b45309",
                 "inefficient": NEAR}

# White chart background. Must be set before any PlotWidget is created.
pg.setConfigOptions(antialias=True, background="w", foreground=INK)


# --------------------------------------------------------------------------
# Real plans
# --------------------------------------------------------------------------
def score_sbm(metrics: pd.DataFrame, direction: dict[str, str],
              id_col: str = "Plan_ID") -> pd.DataFrame:
    """Score plans with SBM DEA, in the columns FrontierWindow reads.

    ``metrics`` has one row per plan, indexed by plan name. A plan is on
    the frontier when its SBM score is 1. SBM gives no peers or slacks, so
    the side panel leaves those out.
    """
    metrics = metrics[list(direction)]
    scores = dea.score(metrics, direction, "sbm")
    efficient = (scores >= 1 - TOL).astype(int)

    results = metrics.rename_axis(id_col).reset_index()
    results["DEA_Score"] = scores.to_numpy()
    results["DEA_Efficient"] = efficient.to_numpy()
    results["DEA_Status"] = np.where(efficient, "efficient", "inefficient")
    return results


def read_plan_files(paths: list[str]) -> dict[str, pd.DataFrame]:
    """Read plan CSVs, each named by its file name without ".csv"."""
    # Geoids are text: a number type would drop leading zeros.
    return {Path(p).stem: pd.read_csv(p, dtype=str) for p in sorted(paths)}


def sbm_rescorer(table: pd.DataFrame, id_col: str = "Plan_ID"
                 ) -> Callable[[dict[str, bool]], pd.DataFrame]:
    """A function that scores ``table`` with SBM for a given set of metrics.

    FrontierWindow calls it when the county-split measure changes.
    """
    def rescore(metrics: dict[str, bool]) -> pd.DataFrame:
        direction = {m: "higher" if hb else "lower" for m, hb in metrics.items()}
        return score_sbm(table, direction, id_col)
    return rescore


# plan_metrics.DIRECTION and COUNTY_SPLIT_DIRECTION as {metric: higher_is_better}
def higher_is_better(direction: dict[str, str]) -> dict[str, bool]:
    return {m: d == "higher" for m, d in direction.items()}


@dataclass
class LoadReport:
    """What happened while loading plan files, to tell the user."""

    files: int
    # plan -> how many VTDs the block plan splits between districts
    split_vtds: dict[str, int] = field(default_factory=dict)
    # plan kept -> plans left out because they draw the same districts
    repeats: dict[str, list[str]] = field(default_factory=dict)

    @property
    def left_out(self) -> int:
        return sum(len(copies) for copies in self.repeats.values())


@dataclass
class PlanFiles:
    """Plan files to load, and what base data they need."""

    paths: list[str]
    state: str     # FIPS code
    blocks: bool   # True if any plan assigns census blocks

    @property
    def state_name(self) -> str:
        return state_name(self.state)


def plan_files(paths: list[str]) -> PlanFiles:
    """Look at the first rows of each plan file, to learn the state and
    whether any plan assigns census blocks. Fast, so the UI thread can call
    it. Raises ValueError for a file that is not a plan."""
    heads = {Path(p).stem: pd.read_csv(p, dtype=str, nrows=20) for p in paths}
    geography = plan_metrics.plan_geography(heads)
    return PlanFiles(sorted(paths), geography.state, geography.blocks)


def csv_paths(paths: list[str]) -> list[str]:
    """The CSV files among ``paths``, with each folder's CSV files in
    place of the folder."""
    found = []
    for path in map(Path, paths):
        if path.is_dir():
            found += sorted(str(p) for p in path.glob("*.csv"))
        elif path.suffix.lower() == ".csv":
            found.append(str(path))
    return found


@dataclass
class BaseData:
    """The user's base data files for one state, which column is which,
    and, once read, the geounits and block-to-VTD table built from them."""

    shapes_path: str
    table_path: str
    columns: dict[str, str | None]   # plan_metrics.ATTRIBUTE_ROLES
    block_table_path: str | None = None
    state: str | None = None         # FIPS code of the plans it is for
    geounits: gpd.GeoDataFrame | None = field(
        default=None, repr=False, compare=False)
    blocks: pd.DataFrame | None = field(
        default=None, repr=False, compare=False)

    def read(self):
        """Read the files, once. Slow for big files: call it off the UI
        thread."""
        if self.geounits is None:
            geounits = plan_metrics.build_geounits(
                gpd.read_file(self.shapes_path),
                pd.read_csv(self.table_path, dtype=str), self.columns)
            self._check_state(geounits.index)
            self.geounits = geounits
        if self.block_table_path and self.blocks is None:
            self.blocks = read_blocks(self.block_table_path)

    def fits(self, plans: PlanFiles) -> bool:
        """True if this base data can measure ``plans``, and its files
        are still there."""
        files = [self.shapes_path, self.table_path]
        if plans.blocks:
            files.append(self.block_table_path)
        return (self.state == plans.state
                and all(f and Path(f).is_file() for f in files))

    def describe(self) -> str:
        files = [self.shapes_path, self.table_path, self.block_table_path]
        return " + ".join(Path(f).name for f in files if f)

    def _check_state(self, geoids: pd.Index):
        if self.state is None or (geoids.str[:2] == self.state).any():
            return
        found = geoids.str[:2].value_counts().index[0]
        raise ValueError(
            f"The plans are for {state_name(self.state)}, but the base data "
            f"is for {state_name(found)}. Choose base data for "
            f"{state_name(self.state)}.")


def example_base_data() -> BaseData:
    """The Pennsylvania base data that ships with the example plans."""
    return BaseData(str(EXAMPLE_BASE_DATA / "tl_2020_42_vtd20.zip"),
                    str(EXAMPLE_BASE_DATA / "pa_2020_vtd.csv"),
                    dict(EXAMPLE_COLUMNS), state=EXAMPLE_STATE)


def example_plans() -> PlanFiles:
    return PlanFiles(sorted(str(p) for p in EXAMPLE_PLANS.glob("*.csv")),
                     EXAMPLE_STATE, blocks=False)


def _settings() -> QSettings:
    """Where the app keeps the user's base data choices between runs."""
    return QSettings("redistricting", "DEA Frontier")


def saved_base_data(state: str) -> BaseData | None:
    """The base data last used for ``state``, if any."""
    saved = _settings().value(f"base_data/{state}")
    if not saved:
        return None
    try:
        return BaseData(**json.loads(saved), state=state)
    except (TypeError, ValueError):   # saved by another version of the app
        return None


def save_base_data(base: BaseData):
    """Remember ``base`` for its state, so the next load needn't ask."""
    if base.state is None:
        return
    settings = _settings()
    settings.setValue(f"base_data/{base.state}", json.dumps({
        "shapes_path": base.shapes_path, "table_path": base.table_path,
        "columns": base.columns, "block_table_path": base.block_table_path}))
    settings.sync()


def read_blocks(path: str) -> pd.DataFrame:
    """Read each census block's voting district and population: the Census
    2020 redistricting data (PL 94-171) .zip, or a CSV with block GEOID,
    VTD GEOID and population columns."""
    if not path.lower().endswith(".zip"):
        return plan_metrics.blocks_from_table(pd.read_csv(path, dtype=str))
    with zipfile.ZipFile(path) as archive:
        def read(suffix: str, fields: dict[str, int]) -> pd.DataFrame:
            names = [n for n in archive.namelist() if n.endswith(suffix)]
            if not names:
                raise ValueError(
                    f"{Path(path).name} is not the Census redistricting "
                    f"data (PL 94-171): it has no *{suffix} file")
            with archive.open(names[0]) as file:
                table = pd.read_csv(file, sep="|", header=None, dtype=str,
                                    encoding="latin-1",
                                    usecols=list(fields.values()))
            return table.set_axis(list(fields), axis=1)
        return plan_metrics.blocks_from_pl(
            read("geo2020.pl", plan_metrics.PL_GEO_FIELDS),
            read("000012020.pl", plan_metrics.PL_COUNT_FIELDS))


def guess_column(columns: list[str], role: str) -> str | None:
    """The first column whose name is a common one for ``role``."""
    by_lower = {c.lower(): c for c in columns}
    return next((by_lower[g.lower()] for g in COLUMN_GUESSES[role]
                 if g.lower() in by_lower), None)


class PlanLoader(QThread):
    """Reads plan files, measures them and scores them, off the UI thread.

    Measures all four county-split metrics, so the window can switch between
    them without measuring again. Scores with split_counties to start.
    Leaves out plans that repeat another plan's districts. Emits
    ``reported`` with a LoadReport just before ``done``.
    """

    done = pyqtSignal(object)      # (metric table, score_sbm results)
    failed = pyqtSignal(str)       # an error message for the user
    reported = pyqtSignal(object)  # a LoadReport

    def __init__(self, paths: list[str], base: BaseData):
        super().__init__()
        self.paths = paths
        self.base = base

    def run(self):
        try:
            self.base.read()
            tables = read_plan_files(self.paths)
            table, results, report = measure_plans(
                tables, self.base.geounits, self.base.blocks)
            self.reported.emit(report)
            self.done.emit((table, results))
        except Exception as error:  # show any failure to the user
            self.failed.emit(str(error))


def measure_plans(tables: dict[str, pd.DataFrame],
                  geounits: gpd.GeoDataFrame,
                  blocks: pd.DataFrame | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame, LoadReport]:
    """Measure and score plan tables: (metric table, score_sbm results,
    what happened). Slow: call it off the UI thread.

    ``tables`` maps a plan name to its geoid-to-district table. Measures
    all four county-split metrics, so the window can switch between them
    without measuring again. Leaves out plans that repeat another plan's
    districts.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", plan_metrics.SplitVTDWarning)
        warnings.simplefilter("always", plan_metrics.RepeatedPlanWarning)
        plans = plan_metrics.combine_plans(tables, blocks=blocks)
        by_block = plan_metrics.block_plans(tables)
        plans = plan_metrics.drop_repeated_plans(plans, blocks, by_block)

    report = LoadReport(files=len(tables))
    for w in caught:
        if isinstance(w.message, plan_metrics.SplitVTDWarning):
            report.split_vtds[w.message.plan] = w.message.count
        elif isinstance(w.message, plan_metrics.RepeatedPlanWarning):
            report.repeats[w.message.kept] = w.message.left_out

    table = plan_metrics.measure(
        plans, geounits,
        county_metrics=list(plan_metrics.COUNTY_SPLIT_DIRECTION),
        blocks=blocks, block_plans=by_block)
    results = score_sbm(table, plan_metrics.DIRECTION)
    return table, results, report


# --------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------
def off_frontier(results: pd.DataFrame) -> pd.Series:
    """True for plans off the frontier (not on it, not even weakly)."""
    return results["DEA_Status"] == "inefficient"


def near_frontier(results: pd.DataFrame, n: int) -> pd.DataFrame:
    """The n off-frontier plans with the highest DEA scores."""
    return results[off_frontier(results)].nlargest(n, "DEA_Score")


def pareto_2d(results: pd.DataFrame, x: str, y: str, metrics: dict) -> pd.DataFrame:
    """Plans on the Pareto frontier for just two metrics, in drawing order."""
    vals = results[[x, y]].to_numpy(dtype=float)
    hb = np.array([metrics[x], metrics[y]])
    front = results[pareto_nondominated(vals, hb)].copy()
    # sort along the x axis from worst to best, so the staircase draws cleanly
    front["_u"] = front[x] if metrics[x] else -front[x]
    front["_v"] = front[y] if metrics[y] else -front[y]
    return front.sort_values(["_u", "_v"], ascending=[True, False])


def staircase(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Corner points of a step line that goes across, then up or down.

    pyqtgraph draws straight lines between points, so the corners are added
    here: (x0, y0) -> (x1, y0) -> (x1, y1) -> ...
    """
    if len(xs) < 2:
        return xs, ys
    return np.repeat(xs, 2)[1:], np.repeat(ys, 2)[:-1]


def frontier_targets(row: pd.Series, metrics: dict, orientation: str) -> dict:
    """Values this plan would need to reach the DEA frontier.

    These are the metrics of the blend of peer plans that beats it: the radial
    adjustment (DEA score) plus any leftover slack.
    """
    score = float(row["DEA_Score"])
    targets = {}
    for col, higher_better in metrics.items():
        v = float(row[col])
        slack = float(row.get(f"Slack_{col}", 0.0))
        if higher_better:
            base = v / score if (orientation == "output" and score > 0) else v
            targets[col] = base + slack
        else:
            base = v * score if orientation == "input" else v
            targets[col] = base - slack
    return targets


def fmt(v: float) -> str:
    return f"{v:,.0f}" if float(v).is_integer() and abs(v) >= 1 else f"{v:.4g}"


def _label(text: str, style: str = "", wrap: bool = False) -> QLabel:
    """A QLabel with an optional style sheet."""
    label = QLabel(text)
    if style:
        label.setStyleSheet(style)
    label.setWordWrap(wrap)
    return label


# A message box shows its text in bold; this keeps the explanations plain.
PLAIN = 'style="font-weight: normal"'


def load_message(report: LoadReport) -> str:
    """Rich text that tells the user what the load changed, or "" if
    nothing."""
    parts = []
    if report.repeats:
        items = "".join(
            f"<li>Kept {html.escape(kept)}. Left out: "
            f"{html.escape(', '.join(copies))}</li>"
            for kept, copies in report.repeats.items())
        parts.append(
            "<p><b>Same map in more than one file</b></p>"
            f"<p {PLAIN}>{report.left_out} file(s) draw exactly the same "
            "districts as another file, sometimes with different district "
            "numbers. Copies would count one map more than once, so the app "
            f"scores each map once.</p><ul {PLAIN}>{items}</ul>")
    if report.split_vtds:
        items = "".join(
            f"<li>{html.escape(plan)}: {count} voting district(s)</li>"
            for plan, count in report.split_vtds.items())
        parts.append(
            "<p><b>Voting districts split by a block plan</b></p>"
            f"<p {PLAIN}>These block plans put parts of one voting "
            "district in different districts. The app counts population, "
            "counties and votes block by block, so each part counts in "
            "its own district. Votes are shared among the parts by "
            "population. Compactness uses whole voting districts, each in "
            "the district with most of its people.</p>"
            f"<ul {PLAIN}>{items}</ul>")
    return "".join(parts)


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------
class BaseDataDialog(QDialog):
    """Ask for the base data that plans need, and say which file to get.

    Shows a file only when the plans need it: the block file only for
    block plans. The column choices stay folded away unless a guess fails.
    """

    def __init__(self, parent: QWidget | None = None,
                 plans: PlanFiles | None = None,
                 base: BaseData | None = None):
        super().__init__(parent)
        self.plans = plans
        self.state = plans.state if plans else (base.state if base else None)
        name = state_name(self.state) if self.state else "your state"
        self.setWindowTitle(f"Base data for {name}")
        self.setMinimumWidth(640)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(self._rich(self._intro(plans, name)))

        if self.state == EXAMPLE_STATE and EXAMPLE_BASE_DATA.is_dir():
            example = QPushButton(f"Use the example {name} files")
            example.clicked.connect(
                lambda: self._fill_from(example_base_data()))
            layout.addWidget(example, 0, Qt.AlignLeft)

        codes = self._file_codes(self.state)
        _, self.shapesPath = self._file_row(
            layout, SHAPES_FILE, codes,
            "Shapes (*.zip *.shp *.gpkg *.geojson *.json)", self.set_shapes)
        _, self.tablePath = self._file_row(
            layout, TABLE_FILE, codes, "CSV files (*.csv *.txt)",
            self.set_table)
        blockRow, self.blockPath = self._file_row(
            layout, BLOCK_FILE, codes,
            "Census block data (*.zip *.csv)", self.set_block_table)
        # Without plans to go by, the block file is offered but optional.
        self.needs_blocks = plans is not None and plans.blocks
        blockRow.setVisible(plans is None or plans.blocks)

        self.combos = {role: QComboBox() for role in plan_metrics.ATTRIBUTE_ROLES}
        layout.addLayout(self._columns_header())
        self.columnsBox = QWidget()
        form = QFormLayout(self.columnsBox)
        for role, combo in self.combos.items():
            form.addRow(ROLE_LABELS[role], combo)
            combo.currentIndexChanged.connect(self._update_ok)
        self.columnsBox.setVisible(False)
        layout.addWidget(self.columnsBox)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.okButton = buttons.button(QDialogButtonBox.Ok)
        if plans is not None:
            self.okButton.setText("Measure plans")
        layout.addWidget(buttons)

        if base is not None:
            self._fill_from(base)
        self._update_ok()

    def set_shapes(self, path: str):
        try:
            fields = list(pyogrio.read_info(path)["fields"])
        except Exception as error:  # show any failure to the user
            QMessageBox.warning(self, "Could not read shapes", str(error))
            return
        self.shapesPath.setText(path)
        self._fill(self.combos["shapes_geoid"], "shapes_geoid", fields)
        self._update_ok()

    def set_table(self, path: str):
        try:
            columns = list(pd.read_csv(path, nrows=0).columns)
        except Exception as error:  # show any failure to the user
            QMessageBox.warning(self, "Could not read table", str(error))
            return
        self.tablePath.setText(path)
        for role in plan_metrics.ATTRIBUTE_ROLES[1:]:
            self._fill(self.combos[role], role, columns)
        self._update_ok()

    def set_block_table(self, path: str):
        self.blockPath.setText(path)
        self._update_ok()

    def base_data(self) -> BaseData:
        """What the user chose."""
        return BaseData(
            self.shapesPath.text(), self.tablePath.text(),
            {role: combo.currentData() for role, combo in self.combos.items()},
            self.blockPath.text() or None, state=self.state)

    def show_columns(self, shown: bool):
        self.columnsToggle.setChecked(shown)
        self.columnsToggle.setArrowType(Qt.DownArrow if shown else Qt.RightArrow)
        self.columnsBox.setVisible(shown)

    @staticmethod
    def _intro(plans: PlanFiles | None, name: str) -> str:
        if plans is None:
            return f"<p>The files the app measures plans with, for {name}.</p>"
        unit = "census block" if plans.blocks else "voting district"
        return (f"<p><b>{len(plans.paths)} plan file(s) for {name}</b>, "
                f"by {unit}.</p><p>To measure them, the app needs these "
                f"files for {name}. It remembers them for next time.</p>")

    @staticmethod
    def _file_codes(state: str | None) -> dict[str, str]:
        """What fills in the file names in the hints."""
        abbr = STATES[state][0] if state in STATES else "XX"
        return {"fips": state or "SS", "abbr": abbr,
                "abbr_lower": abbr.lower()}

    @staticmethod
    def _rich(text: str, style: str = "") -> QLabel:
        label = _label(text, style, wrap=True)
        label.setTextFormat(Qt.RichText)
        return label

    def _file_row(self, layout: QVBoxLayout, file: tuple[str, str],
                  codes: dict[str, str], filter: str,
                  choose: Callable[[str], None]) -> tuple[QWidget, QLineEdit]:
        """A titled file picker with a hint that names the file to get."""
        title, hint = file
        row = QWidget()
        rows = QVBoxLayout(row)
        rows.setContentsMargins(0, 4, 0, 0)
        rows.setSpacing(2)
        rows.addWidget(_label(title, "font-weight: 600;"))
        rows.addWidget(self._rich(hint.format(**codes), f"color: {MUTED};"))

        path = QLineEdit()
        path.setReadOnly(True)
        path.setPlaceholderText("No file chosen")
        browse = QPushButton("Choose…")

        def pick():
            chosen, _ = QFileDialog.getOpenFileName(self, title, "", filter)
            if chosen:
                choose(chosen)
        browse.clicked.connect(pick)

        picker = QHBoxLayout()
        picker.addWidget(path, 1)
        picker.addWidget(browse)
        rows.addLayout(picker)
        layout.addWidget(row)
        return row, path

    def _columns_header(self) -> QHBoxLayout:
        self.columnsToggle = QToolButton()
        self.columnsToggle.setText("Columns")
        self.columnsToggle.setCheckable(True)
        self.columnsToggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.columnsToggle.setArrowType(Qt.RightArrow)
        self.columnsToggle.setStyleSheet("border: none; font-weight: 600;")
        self.columnsToggle.toggled.connect(self.show_columns)
        self.columnsNote = _label("", f"color: {MUTED};")

        header = QHBoxLayout()
        header.setContentsMargins(0, 6, 0, 0)
        header.addWidget(self.columnsToggle)
        header.addWidget(self.columnsNote, 1)
        return header

    def _fill_from(self, base: BaseData):
        self.set_shapes(base.shapes_path)
        self.set_table(base.table_path)
        for role, column in base.columns.items():
            self.combos[role].setCurrentIndex(
                self.combos[role].findData(column))
        if base.block_table_path:
            self.set_block_table(base.block_table_path)

    def _fill(self, combo: QComboBox, role: str, columns: list[str]):
        combo.blockSignals(True)
        combo.clear()
        guess = guess_column(columns, role)
        if role == "county":
            combo.addItem(COUNTY_FROM_GEOID, None)
        elif guess is None:
            # Blank, so the user must choose: not the first column.
            combo.addItem("Choose a column", None)
        for column in columns:
            combo.addItem(column, column)
        combo.setCurrentIndex(combo.findData(guess) if guess else 0)
        combo.blockSignals(False)

    def _columns_chosen(self) -> bool:
        return all(combo.currentData() is not None
                   for role, combo in self.combos.items() if role != "county")

    def _update_ok(self, *_):
        files = bool(self.shapesPath.text() and self.tablePath.text())
        chosen = self._columns_chosen()
        if files and not chosen:
            self.columnsNote.setText("Choose which column holds each value.")
            self.show_columns(True)
        elif files:
            self.columnsNote.setText("Found from the column names.")
        else:
            self.columnsNote.setText("")
        blocks = bool(self.blockPath.text()) or not self.needs_blocks
        self.okButton.setEnabled(files and chosen and blocks)


class PlanLoading:
    """Opening plans, for a QMainWindow to mix in.

    Opening plans first looks at their first rows, to learn the state and
    whether they assign census blocks. The app uses the base data saved for
    that state, or asks for it. Then it reads, measures and scores the plans
    off the UI thread, opens a FrontierWindow for them and closes this
    window.
    """

    base: BaseData | None = None     # the base data in use
    plans: PlanFiles | None = None   # the plans this window shows
    _report: LoadReport | None = None

    def _add_load_actions(self, toolbar: bool):
        """The File menu, and optionally a toolbar with its main actions.
        Files and folders dropped on the window open too."""
        menu = self.menuBar().addMenu("&File")
        self.openAction = menu.addAction("Open plans…", self.open_plans)
        self.openAction.setShortcut(QKeySequence.Open)
        self.folderAction = menu.addAction("Open plan folder…",
                                           self.open_folder)
        self.examplesAction = menu.addAction("Example plans",
                                             self.load_examples)
        menu.addSeparator()
        self.baseAction = menu.addAction("Change base data…",
                                         self.change_base_data)
        self.examplesAction.setEnabled(
            EXAMPLE_PLANS.is_dir() and EXAMPLE_BASE_DATA.is_dir())
        self.baseAction.setEnabled(self.plans is not None)
        if toolbar:
            bar = self.addToolBar("Plans")
            bar.setMovable(False)
            bar.addAction(self.openAction)
            bar.addAction(self.folderAction)
            bar.addAction(self.examplesAction)
        self.setAcceptDrops(True)

    def open_plans(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open plans", "", "CSV files (*.csv)")
        if paths:
            self.open_paths(paths)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Open plan folder")
        if folder:
            self.open_paths([folder])

    def open_paths(self, paths: list[str]):
        """Open plan files, or folders of them: get the base data they
        need, then load them."""
        found = csv_paths(paths)
        if not found:
            QMessageBox.warning(self, "No plans",
                                "There are no CSV files in what you opened.")
            return
        try:
            plans = plan_files(found)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Could not open plans", str(error))
            return
        base = self._base_for(plans)
        if base is not None:
            self._start_loading(plans, base)

    def change_base_data(self):
        """Choose other base data for the plans shown, and measure them
        again."""
        base = self._ask_base_data(self.plans, self.base)
        if base is not None:
            self._start_loading(self.plans, base)

    def load_examples(self):
        example = example_base_data()
        # Not saved: it would replace the user's own Pennsylvania choice.
        self._start_loading(example_plans(),
                            self.base if self.base == example else example,
                            remember=False)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.open_paths([url.toLocalFile() for url in event.mimeData().urls()])

    def _base_for(self, plans: PlanFiles) -> BaseData | None:
        """The base data saved for the plans' state, or the user's choice.
        None if the user cancels."""
        saved = saved_base_data(plans.state)
        if saved is not None and saved.fits(plans):
            # Same files as the base data in use: keep that, it is read.
            return self.base if self.base == saved else saved
        return self._ask_base_data(plans, saved)

    def _ask_base_data(self, plans: PlanFiles,
                       base: BaseData | None) -> BaseData | None:
        dialog = BaseDataDialog(self, plans, base)
        if dialog.exec_() != QDialog.Accepted:
            return None
        return dialog.base_data()

    def _start_loading(self, plans: PlanFiles, base: BaseData,
                       remember: bool = True):
        """Load ``plans`` with ``base``. ``remember`` saves the base data
        for the state once the load works."""
        self._loading = (plans, base, remember)
        self._progress = QProgressDialog(
            f"Reading base data, then measuring and scoring "
            f"{len(plans.paths)} plan file(s)…", None, 0, 0, self)
        self._progress.setWindowModality(Qt.WindowModal)
        self._progress.show()

        self._report = None
        self._loader = PlanLoader(plans.paths, base)
        self._loader.reported.connect(self._set_report)
        self._loader.done.connect(self._loaded)
        self._loader.failed.connect(self._load_failed)
        self._loader.start()

    def _set_report(self, report: LoadReport):
        self._report = report

    def _loaded(self, loaded: tuple[pd.DataFrame, pd.DataFrame]):
        self._progress.close()
        plans, base, remember = self._loading
        if remember:
            save_base_data(base)
        table, results = loaded
        window = FrontierWindow(
            results, metrics=higher_is_better(plan_metrics.DIRECTION),
            display_names=PLAN_METRIC_NAMES,
            county_methods=higher_is_better(plan_metrics.COUNTY_SPLIT_DIRECTION),
            rescore=sbm_rescorer(table), report=self._report,
            base=base, plans=plans)
        # Keep a reference, or Python deletes the new window.
        QApplication.instance().frontier_window = window
        window.show()
        self.close()

        message = load_message(self._report) if self._report else ""
        if message:
            QMessageBox.information(window, "About the loaded plans", message)

    def _load_failed(self, message: str):
        """Say what went wrong, and offer to choose other base data."""
        self._progress.close()
        plans, base, _remember = self._loading
        box = QMessageBox(QMessageBox.Warning, "Could not load plans",
                          message, QMessageBox.Close, self)
        other = box.addButton("Choose other base data…",
                              QMessageBox.ActionRole)
        box.exec_()
        if box.clickedButton() is other:
            new = self._ask_base_data(plans, base)
            if new is not None:
                self._start_loading(plans, new)


class StartWindow(PlanLoading, QMainWindow):
    """The first window: what the app does, and buttons to open plans."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(12)
        layout.addWidget(_label(TITLE, "font-size: 22px; font-weight: 600;"))
        # No text color: the system's own follows light and dark mode.
        text = _label(START_TEXT, "font-size: 14px;", wrap=True)
        text.setTextFormat(Qt.RichText)
        layout.addWidget(text)

        self._add_load_actions(toolbar=False)
        self.openButton = QPushButton("Open plans…")
        self.openButton.clicked.connect(self.open_plans)
        self.folderButton = QPushButton("Open plan folder…")
        self.folderButton.clicked.connect(self.open_folder)
        self.examplesButton = QPushButton("Example plans")
        self.examplesButton.clicked.connect(self.load_examples)
        self.examplesButton.setEnabled(self.examplesAction.isEnabled())
        buttons = QHBoxLayout()
        for button in (self.openButton, self.folderButton,
                       self.examplesButton):
            button.setStyleSheet("font-size: 14px; padding: 6px 16px;")
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        layout.addStretch(1)

        self.setCentralWidget(body)
        self.resize(760, 420)


class FrontierWindow(PlanLoading, QMainWindow):
    """The app window: layout from dea_frontier_app_qt.ui, behavior from here."""

    def __init__(
        self,
        results: pd.DataFrame,
        id_col: str = "Plan_ID",
        metrics: dict[str, bool] | None = None,
        display_names: dict[str, str] | None = None,
        orientation: str = "input",
        n_default: int = 10,
        title: str = TITLE,
        county_methods: dict[str, bool] | None = None,
        rescore: Callable[[dict[str, bool]], pd.DataFrame] | None = None,
        report: LoadReport | None = None,
        base: BaseData | None = None,
        plans: PlanFiles | None = None,
        load_actions: bool = True,
    ):
        """
        county_methods : {column: higher_is_better} of county-split measures
            the user can choose between. One of them must be in ``metrics``.
        rescore : function that takes a metrics dict like ``metrics`` and
            returns new results for it. Needed to switch county measures.
        The county-split dropdown is hidden unless both are given.
        report : what happened while loading the plans, for the overview.
        base : the base data the plans were measured with, for later loads.
        plans : the plan files shown, to measure again with other base data.
        load_actions : False to leave out the File menu and toolbar that
            open plans, when another window loads them.
        """
        super().__init__()
        # Creates every widget in the .ui file as an attribute of this
        # window, named as in Qt Designer: self.xCombo, self.nSlider, ...
        uic.loadUi(str(UI_FILE), self)

        self.id_col = id_col
        self.names = {**DISPLAY_NAMES, **(display_names or {})}
        self.orientation = orientation
        self.county_methods = county_methods or {}
        self.rescore = rescore
        self.report = report
        self.base = base
        self.plans = plans
        self.selected: str | None = None   # plan shown under the chart
        self._axes = None                  # (x, y) last drawn
        # Visible part of each axis, as shares of its metric's full view
        # (0 = worst end, 1 = best end). Kept when the metrics change, so
        # the zoom stays the same. Starts as the full view.
        self._view = ((0.0, 1.0), (0.0, 1.0))
        self._drawing = False              # True while the code moves the view

        # Text
        self.setWindowTitle(title)
        self.titleLabel.setText(title)

        # Controls. Each dropdown item shows the display name and stores the
        # column name, which currentData() returns.
        self._set_results(results, metrics or DEFAULT_METRICS)
        self.yCombo.setCurrentIndex(1 if len(self.metrics) > 1 else 0)
        self.nSlider.setValue(n_default)
        self.nValue.setText(str(self.nSlider.value()))
        self._setup_county_combo()

        # Chart
        self.plot = self.plotWidget.getPlotItem()
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        # show real values (0.004), not rescaled ones with a "(x0.001)" label
        for side in ("bottom", "left"):
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        # The legend goes in a row below the chart, not on it. The axes put
        # the worst plans in the lower-left corner, where a legend inside
        # the chart would hide them. PlotItem adds named items to .legend.
        self.plot.legend = pg.LegendItem(colCount=4, labelTextColor=INK)
        self.plot.layout.addItem(self.plot.legend, 4, 1)
        # Remember the zoom whenever the user scrolls, drags or resets it
        self.plot.getViewBox().sigRangeChanged.connect(self._view_changed)

        # Under the chart: the selected plan's name, status and score
        strip = QHBoxLayout(self.planStrip)
        strip.setContentsMargins(8, 0, 8, 4)
        self.stripName = _label("")
        self.stripName.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.stripBadge = _label("")
        self.stripScore = _label("", f"color: {MUTED};")
        for widget in (self.stripName, self.stripBadge, self.stripScore):
            strip.addWidget(widget)
        strip.addStretch(1)

        # Chart gets 2/3 of the width, side panel 1/3
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([860, 400])

        # Redraw whenever a control changes
        self.xCombo.currentIndexChanged.connect(self.redraw)
        self.yCombo.currentIndexChanged.connect(self.redraw)
        self.nSlider.valueChanged.connect(self._n_changed)
        self.showOthers.toggled.connect(self.redraw)
        self.showLine.toggled.connect(self.redraw)

        if load_actions:
            self._add_load_actions(toolbar=True)

        self.redraw()
        self.update_panel()

    # ---- results and county-split measure -------------------------------
    def _set_results(self, results: pd.DataFrame, metrics: dict[str, bool]):
        """Show new scores: refill the axis dropdowns, slider and summary.

        Keeps the axes on the same metrics (or the metric that replaced one)
        and keeps the selected plan. Call redraw() afterwards.
        """
        old = getattr(self, "metrics", {})
        # old metric -> new metric in the same position (the county swap)
        swap = dict(zip(old, metrics))
        x, y = (swap.get(c, c) for c in (self.xCombo.currentData(),
                                          self.yCombo.currentData()))

        self.results = results.reset_index(drop=True)
        self.metrics = metrics
        self._scores = dict(zip(self.results[self.id_col].astype(str),
                                self.results["DEA_Score"]))

        for combo, col in ((self.xCombo, x), (self.yCombo, y)):
            combo.blockSignals(True)   # redraw once at the end, not per item
            combo.clear()
            for c in metrics:
                combo.addItem(self._axis_name(c), c)
            if col in metrics:
                combo.setCurrentIndex(list(metrics).index(col))
            combo.blockSignals(False)

        n_ineff = int(off_frontier(self.results).sum())
        n_eff = int(self.results["DEA_Efficient"].sum())
        self.nSlider.blockSignals(True)
        self.nSlider.setRange(0, n_ineff)   # also caps the current value
        self.nSlider.blockSignals(False)
        self.nValue.setText(str(self.nSlider.value()))

        self.summaryLabel.setText(
            f"{n_eff} of {len(self.results)} plans are on the DEA frontier (crimson). "
            "Axes are flipped where needed so up and right are always better. "
            "The DEA frontier uses all metrics, so a crimson plan can sit inside "
            "the dashed line, which uses only the two metrics shown. Scroll to zoom, "
            "drag to pan, and click the small \"A\" in the corner to reset the view.")

    def _county_choice(self) -> bool:
        """True if the user can choose the county-split measure."""
        return self.rescore is not None and len(self.county_methods) > 1

    def _axis_name(self, col: str) -> str:
        """The name of ``col`` in the axis dropdowns. The county-split
        metric keeps one name while its measure changes."""
        if self._county_choice() and col in self.county_methods:
            return COUNTY_AXIS_NAME
        return self.names.get(col, col)

    def _axis_title(self, col: str) -> str:
        """The chart's axis title: the dropdown name, and for county splits
        the measure too, since its values change with the measure."""
        name = self._axis_name(col)
        if name == COUNTY_AXIS_NAME:
            return f"{name}: {self.names.get(col, col)}"
        return name

    def _county_metric(self) -> str | None:
        """The county-split measure in use, if any."""
        return next((m for m in self.metrics if m in self.county_methods), None)

    def _setup_county_combo(self):
        current = self._county_metric()
        usable = self._county_choice() and current is not None
        self.countyLabel.setVisible(usable)
        self.countyCombo.setVisible(usable)
        if not usable:
            return
        for col in self.county_methods:
            self.countyCombo.addItem(self.names.get(col, col), col)
        self.countyCombo.setCurrentIndex(list(self.county_methods).index(current))
        self.countyCombo.currentIndexChanged.connect(self._county_changed)

    def _county_changed(self, index: int):
        """Rescore every plan with the chosen county-split measure."""
        new, old = self.countyCombo.itemData(index), self._county_metric()
        if new is None or new == old:
            return
        # Same metrics in the same order, with the county measure swapped
        metrics = {(new if m == old else m): (self.county_methods[new] if m == old else hb)
                   for m, hb in self.metrics.items()}

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            results = self.rescore(metrics)
        except Exception as error:  # show any failure to the user
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Could not rescore plans", str(error))
            self.countyCombo.blockSignals(True)
            self.countyCombo.setCurrentIndex(list(self.county_methods).index(old))
            self.countyCombo.blockSignals(False)
            return
        QApplication.restoreOverrideCursor()

        self._drawing = True   # the view is redrawn below; don't record it
        try:
            self._set_results(results, metrics)
        finally:
            self._drawing = False
        self.redraw()
        self.update_panel()

    # ---- selection ------------------------------------------------------
    def select(self, plan_id: str | None):
        """Show a plan in the side panel and circle it on the chart."""
        self.selected = plan_id
        self.redraw()
        self.update_panel()

    def _point_clicked(self, _item, points, *_):
        if len(points):
            self.select(str(points[0].data()))

    def _n_changed(self, n: int):
        self.nValue.setText(str(n))
        self.redraw()

    # ---- chart ----------------------------------------------------------
    def redraw(self, *_):
        """Draw the chart for the current controls and selection."""
        x, y = self.xCombo.currentData(), self.yCombo.currentData()
        if x is None or y is None:
            return
        # Drawing moves the view (flipping axes, fitting new metrics); only
        # the user's own zooming should change the remembered zoom.
        self._drawing = True
        try:
            self._draw(x, y)
        finally:
            self._drawing = False

    def _draw(self, x: str, y: str):
        r, m = self.results, self.metrics
        eff = r[r["DEA_Efficient"] == 1]
        weak = r[r["DEA_Status"] == "weakly efficient"]
        near = near_frontier(r, self.nSlider.value())
        others = r.drop(index=eff.index.union(weak.index).union(near.index))

        self.plot.clear()   # also empties the legend

        # Layers from bottom to top, so frontier plans draw over the rest
        if self.showOthers.isChecked() and len(others):
            self._add_points(others, x, y, f"Other plans ({len(others)})", OTHER, 8, "o")
        if self.showLine.isChecked():
            front = pareto_2d(r, x, y, m)
            xs, ys = staircase(front[x].to_numpy(float), front[y].to_numpy(float))
            self.plot.addItem(pg.PlotDataItem(
                xs, ys, pen=pg.mkPen(MUTED, width=2, style=Qt.DashLine),
                name="Frontier for these 2 metrics only"))
        if len(near):
            self._add_points(near, x, y, f"{len(near)} closest to frontier", NEAR, 11, "o")
        if len(weak):
            self._add_points(weak, x, y, f"On frontier, weak ({len(weak)})",
                             STATUS_COLORS["weakly efficient"], 12, "d")
        self._add_points(eff, x, y, f"DEA frontier ({len(eff)})", FRONTIER, 14, "d")
        self._draw_selected(x, y)

        # Flip lower-is-better axes so better is always up and right
        self.plot.invertX(not m[x])
        self.plot.invertY(not m[y])
        self.plot.setLabel("bottom", f"{self._axis_title(x)}  (better →)")
        self.plot.setLabel("left", f"{self._axis_title(y)}  (better ↑)")

        # Move the view only when the axes change, so changing n or the
        # checkboxes leaves it alone. New metrics get the same zoom: each
        # axis shows the same share of its metric's range as before.
        if (x, y) != self._axes:
            self._axes = (x, y)
            self.plot.setRange(xRange=self._from_shares(x, self._view[0]),
                               yRange=self._from_shares(y, self._view[1]),
                               padding=0)

    # ---- zoom -----------------------------------------------------------
    def _full_view(self, col: str) -> tuple[float, float]:
        """The range that shows every plan, plus VIEW_PADDING on each side."""
        values = self.results[col].astype(float)
        lo, hi = float(values.min()), float(values.max())
        span = hi - lo if hi > lo else (abs(hi) or 1.0)
        return lo - VIEW_PADDING * span, hi + VIEW_PADDING * span

    def _to_shares(self, col: str, lo: float, hi: float) -> tuple[float, float]:
        """A visible range of ``col`` as shares of its full view, 0 = worst end."""
        a, b = self._full_view(col)
        s0, s1 = (lo - a) / (b - a), (hi - a) / (b - a)
        # lower-is-better axes are flipped, so measure from the other end
        return (s0, s1) if self.metrics[col] else (1 - s1, 1 - s0)

    def _from_shares(self, col: str, shares: tuple[float, float]) -> tuple[float, float]:
        """The inverse of _to_shares: a range of ``col`` in its own units."""
        s0, s1 = shares if self.metrics[col] else (1 - shares[1], 1 - shares[0])
        a, b = self._full_view(col)
        return a + s0 * (b - a), a + s1 * (b - a)

    def _view_changed(self, *_):
        """Remember the user's zoom as shares of each axis."""
        if self._drawing or self._axes is None:
            return
        (x0, x1), (y0, y1) = self.plot.getViewBox().viewRange()
        x, y = self._axes
        self._view = (self._to_shares(x, x0, x1), self._to_shares(y, y0, y1))

    def _add_points(self, df, x, y, name, color, size, symbol):
        """Add one group of plans as clickable points with hover text."""
        item = pg.ScatterPlotItem(
            x=df[x].to_numpy(float), y=df[y].to_numpy(float),
            data=df[self.id_col].astype(str).tolist(),   # plan id of each point
            size=size, symbol=symbol, brush=pg.mkBrush(color),
            pen=pg.mkPen("w", width=1.5), name=name,
            hoverable=True, tip=self._hover_text(x, y))
        item.sigClicked.connect(self._point_clicked)
        self.plot.addItem(item)

    def _hover_text(self, x_col, y_col):
        """Function pyqtgraph calls for a point's hover text."""
        nx, ny = self.names.get(x_col, x_col), self.names.get(y_col, y_col)

        def tip(x, y, data):
            return (f"{data}\n{nx}: {fmt(x)}\n{ny}: {fmt(y)}\n"
                    f"DEA score: {self._scores[data]:.3f}")
        return tip

    def _draw_selected(self, x, y):
        """Ring and label around the selected plan."""
        if self.selected is None:
            return
        sel = self.results[self.results[self.id_col].astype(str) == self.selected]
        if sel.empty:
            return
        px, py = float(sel[x].iloc[0]), float(sel[y].iloc[0])
        self.plot.addItem(pg.ScatterPlotItem(
            x=[px], y=[py], size=26, symbol="o",
            brush=pg.mkBrush(0, 0, 0, 0), pen=pg.mkPen(INK, width=2)))
        label = pg.TextItem(self.selected, color=INK, anchor=(0.5, 1.7))
        label.setPos(px, py)
        self.plot.addItem(label)

    # ---- side panel -----------------------------------------------------
    def update_panel(self):
        """Show the selected plan under the chart, and rebuild the side
        panel: an overview, or the selected plan's metrics."""
        self._update_strip()
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(4)

        if self.selected is None:
            self._fill_overview(layout)
        else:
            self._fill_panel(layout)

        layout.addStretch(1)
        # Swap in the new panel. setWidget() alone would delete the old panel
        # immediately, and this method can run from a click on a peer button
        # inside that panel; deleting a button during its own click handler
        # can crash Qt. deleteLater() waits until the click has finished.
        old = self.panelScroll.takeWidget()
        self.panelScroll.setWidget(panel)
        if old is not None:
            old.deleteLater()

    def _selected_row(self) -> pd.Series | None:
        r = self.results
        match = r[r[self.id_col].astype(str) == self.selected]
        return None if match.empty else match.iloc[0]

    def _update_strip(self):
        row = None if self.selected is None else self._selected_row()
        if row is None:
            self.stripName.setText("Click a point to see a plan.")
            self.stripName.setStyleSheet(f"color: {MUTED}; font-size: 14px;")
            self.stripBadge.hide()
            self.stripScore.hide()
            return

        status = row["DEA_Status"]
        self.stripName.setText(self.selected)
        self.stripName.setStyleSheet("font-size: 15px; font-weight: 600;")
        self.stripBadge.setText(STATUS_LABELS.get(status, status))
        self.stripBadge.setStyleSheet(
            f"background: {STATUS_COLORS.get(status, MUTED)}; color: white; "
            "border-radius: 9px; padding: 2px 10px; font-size: 12px;")
        self.stripScore.setText(f"DEA score {row['DEA_Score']:.3f}")
        self.stripBadge.show()
        self.stripScore.show()

    def _fill_overview(self, layout: QVBoxLayout):
        """Counts for the whole set of plans, and each metric's range."""
        r = self.results
        n_eff = int(r["DEA_Efficient"].sum())
        layout.addWidget(_label("Overview", "font-size: 17px; font-weight: 600;"))
        layout.addWidget(_label(
            f"{len(r)} plans, {n_eff} on the DEA frontier", "font-size: 14px;"))

        if self.report is not None:
            lines = [f"{self.report.files} file(s) loaded"]
            if self.report.left_out:
                lines.append(f"{self.report.left_out} copies of other plans "
                             "left out")
            if self.report.split_vtds:
                split = sum(self.report.split_vtds.values())
                lines.append(f"{split} voting district(s) split by block plans")
            if self.base is not None:
                lines.append(f"Base data: {self.base.describe()}")
            layout.addWidget(_label("\n".join(lines), f"color: {MUTED};",
                                    wrap=True))
        layout.addSpacing(12)

        layout.addWidget(_label("Metric ranges", "font-weight: 600;"))
        small = f"color: {MUTED}; font-size: 12px;"
        for col, higher_better in self.metrics.items():
            values = r[col].astype(float)
            best, worst = ((values.max(), values.min()) if higher_better
                           else (values.min(), values.max()))
            layout.addSpacing(4)
            layout.addWidget(_label(
                f"{self.names.get(col, col)} {'↑' if higher_better else '↓'}"))
            layout.addWidget(_label(
                f"best {fmt(best)} · median {fmt(values.median())} · "
                f"worst {fmt(worst)}", small))
        layout.addSpacing(12)

        layout.addWidget(_label(
            "Click a point to see how that plan compares with the others.",
            f"color: {MUTED};", wrap=True))

    def _fill_panel(self, layout: QVBoxLayout):
        r = self.results
        row = self._selected_row()
        if row is None:
            layout.addWidget(_label(f"{self.selected} not found."))
            return
        status = row["DEA_Status"]
        color = STATUS_COLORS.get(status, MUTED)
        efficient = row["DEA_Efficient"] == 1
        # SBM results (score_sbm) have no peers or slacks to show.
        has_peers = "DEA_Peers" in r.columns
        targets = frontier_targets(row, self.metrics, self.orientation)

        layout.addWidget(_label("How this plan compares",
                                "font-size: 17px; font-weight: 600;"))
        layout.addSpacing(8)

        # One block per metric: value, percentile bar, frontier target
        for col, higher_better in self.metrics.items():
            v = float(row[col])
            allv = r[col].astype(float)
            pct = float((allv <= v).mean() if higher_better else (allv >= v).mean())
            t = targets[col]
            show_target = (has_peers and not efficient
                           and abs(t - v) > 1e-6 * max(1.0, abs(v)))

            top = QHBoxLayout()
            top.addWidget(_label(f"{self.names.get(col, col)} {'↑' if higher_better else '↓'}",
                                 "font-weight: 600;"))
            top.addStretch(1)
            top.addWidget(_label(fmt(v)))
            layout.addLayout(top)

            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(round(pct * 100))
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet(
                f"QProgressBar {{ background: {RULE}; border: none; border-radius: 3px; }}"
                f"QProgressBar::chunk {{ background: {color}; border-radius: 3px; }}")
            layout.addWidget(bar)

            bottom = QHBoxLayout()
            small = f"color: {MUTED}; font-size: 12px;"
            bottom.addWidget(_label(f"As good as or better than {pct:.0%} of plans", small))
            bottom.addStretch(1)
            if show_target:
                bottom.addWidget(_label(f"frontier target {fmt(t)}", small))
            layout.addLayout(bottom)
            layout.addSpacing(10)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet(f"color: {RULE};")
        layout.addWidget(line)
        layout.addSpacing(6)

        # Peers
        if efficient:
            layout.addWidget(_label(
                "This plan is on the DEA frontier: no blend of other plans "
                "beats it on every metric.", f"color: {MUTED};", wrap=True))
            return
        if not has_peers:
            return

        layout.addWidget(_label("Frontier peers", "font-weight: 600;"))
        layout.addWidget(_label(
            "A blend of these frontier plans beats this plan. Click one to compare.",
            f"color: {MUTED};", wrap=True))

        peer_ids = [p.strip() for p in str(row["DEA_Peers"]).split(",") if p.strip()]
        grid = QGridLayout()
        grid.setSpacing(6)
        for i, p in enumerate(peer_ids):
            button = QPushButton(p)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                f"QPushButton {{ border: 1px solid {FRONTIER}; color: {FRONTIER}; "
                "background: white; border-radius: 6px; padding: 4px 10px; }"
                f"QPushButton:hover {{ background: #fbeaec; }}")
            # p=p keeps each button's own plan id
            button.clicked.connect(lambda _checked=False, p=p: self.select(p))
            grid.addWidget(button, i // 3, i % 3)
        layout.addLayout(grid)

        layout.addWidget(_label(
            "Targets are what that blend achieves. They can be fractional "
            "(e.g. 6.3 county splits) because they average several plans.",
            f"color: {MUTED}; font-size: 12px;", wrap=True))


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
def show_app(results: pd.DataFrame, **kwargs) -> int:
    """Open the explorer for run_dea() output and wait until it is closed.

    Keyword arguments go to FrontierWindow: id_col, metrics, display_names,
    orientation, n_default, title, county_methods, rescore. Returns Qt's
    exit code.
    """
    app = _application()
    window = FrontierWindow(results, **kwargs)
    window.show()
    return app.exec_()


def show_start() -> int:
    """Open the start window, where the user loads plan files, and wait
    until the app is closed. Returns Qt's exit code."""
    app = _application()
    window = StartWindow()
    window.show()
    return app.exec_()


def _application() -> QApplication:
    app = QApplication.instance()
    if app is None:
        # sharper text on high-resolution screens
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
        app = QApplication(sys.argv)
    return app


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Interactive DEA frontier explorer")
    p.add_argument("--csv", help="metrics table (one row per plan); "
                   "omit to start by loading plan files")
    p.add_argument("--id-col", default="Plan_ID")
    p.add_argument("--orientation", choices=["input", "output"], default="input")
    p.add_argument("--n", type=int, default=10, help="plans closest to the frontier to show")
    args = p.parse_args()
    if not args.csv:
        sys.exit(show_start())

    df = pd.read_csv(args.csv)
    results = run_dea(df, id_col=args.id_col, orientation=args.orientation)

    # Offer the county-split measures this table has
    county_methods = {c: hb for c, hb in MOCK_COUNTY_METHODS.items() if c in df.columns}

    def rescore(metrics: dict[str, bool]) -> pd.DataFrame:
        return run_dea(df, id_col=args.id_col, metrics=metrics,
                       orientation=args.orientation)

    sys.exit(show_app(results, id_col=args.id_col, orientation=args.orientation,
                      n_default=args.n, county_methods=county_methods,
                      rescore=rescore))


if __name__ == "__main__":
    main()
