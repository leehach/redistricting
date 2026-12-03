"""
Tests for dea_frontier_app_qt.py.

Run from the top folder of the project (the one that holds both the
redistricting/ and tests/ folders):

    python -m pytest tests/test_dea_frontier_app_qt.py -v

The DEA calculation itself (run_dea) is the same code as in dea_pcp.py and
is tested in test_dea_pcp.py. These tests cover what is new in the Qt app:
the chart helpers and the window (controls, chart layers, side panel, and
clicking between plans).

The window tests need PyQt5 and pyqtgraph. They run without showing a
window (Qt's "offscreen" platform), so they also work over SSH or in CI.
If PyQt5 or pyqtgraph is missing, the whole file is skipped.
"""

import os
import socket
import warnings
import zipfile
from types import SimpleNamespace

# Must be set before Qt starts: draw into memory instead of on screen.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")

import pyqtgraph as pg
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QSettings
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QToolBar

from redistricting import dea_frontier_app_qt as app_module
from redistricting import plan_metrics
from redistricting.DEA import dea
from redistricting.dea_frontier_app_qt import (
    DEFAULT_METRICS,
    EXAMPLE_COLUMNS,
    MOCK_COUNTY_METHODS,
    STATUS_LABELS,
    BaseData,
    BaseDataDialog,
    FrontierWindow,
    LoadReport,
    PlanFiles,
    PlanLoader,
    StartWindow,
    csv_paths,
    fmt,
    example_base_data,
    frontier_targets,
    guess_column,
    load_message,
    make_mock_metrics,
    near_frontier,
    off_frontier,
    pareto_2d,
    plan_files,
    read_blocks,
    run_dea,
    save_base_data,
    saved_base_data,
    sbm_rescorer,
    score_sbm,
    staircase,
)


# --------------------------------------------------------------------------
# Small hand-checkable data set
# --------------------------------------------------------------------------
# One "higher is better" metric (Good) and one "lower is better" (Bad).
LINE_METRICS = {"Good": True, "Bad": False}


@pytest.fixture
def line_plans():
    """P1, P2, P3 sit on a straight line, so all three are on the frontier.

    P4 and P5 are each beaten by a frontier plan:
      P4 (Good 1, Bad 3) is beaten by P1 (Good 1, Bad 1): score 1/3
      P5 (Good 2, Bad 3) is beaten by P2 (Good 2, Bad 2): score 2/3
    """
    return pd.DataFrame({
        "Plan_ID": ["P1", "P2", "P3", "P4", "P5"],
        "Good":    [1.0, 2.0, 3.0, 1.0, 2.0],
        "Bad":     [1.0, 2.0, 3.0, 3.0, 3.0],
    })


@pytest.fixture
def line_results(line_plans):
    return run_dea(line_plans, metrics=LINE_METRICS)


def row_of(results, plan_id):
    return results[results["Plan_ID"] == plan_id].iloc[0]


# --------------------------------------------------------------------------
# Chart helpers
# --------------------------------------------------------------------------
def test_line_plans_scores(line_results):
    """The helpers below rely on these scores, so check them first."""
    scores = dict(zip(line_results["Plan_ID"], line_results["DEA_Score"]))
    assert scores["P1"] == pytest.approx(1)
    assert scores["P2"] == pytest.approx(1)
    assert scores["P3"] == pytest.approx(1)
    assert scores["P4"] == pytest.approx(1 / 3)
    assert scores["P5"] == pytest.approx(2 / 3)


def test_near_frontier_picks_highest_scoring_inefficient_plans(line_results):
    assert near_frontier(line_results, 1)["Plan_ID"].tolist() == ["P5"]
    assert near_frontier(line_results, 2)["Plan_ID"].tolist() == ["P5", "P4"]


def test_near_frontier_never_includes_efficient_plans(line_results):
    # asking for more plans than exist returns only the inefficient ones
    assert set(near_frontier(line_results, 10)["Plan_ID"]) == {"P4", "P5"}


def test_near_frontier_zero(line_results):
    assert near_frontier(line_results, 0).empty


def test_pareto_2d_keeps_nondominated_plans_in_order(line_results):
    front = pareto_2d(line_results, "Good", "Bad", LINE_METRICS)
    # sorted from worst to best along the x axis (Good, higher is better)
    assert front["Plan_ID"].tolist() == ["P1", "P2", "P3"]


def test_pareto_2d_sorts_lower_is_better_x_axis(line_results):
    front = pareto_2d(line_results, "Bad", "Good", LINE_METRICS)
    # x is Bad (lower is better), so worst-to-best is high Bad to low Bad
    assert front["Plan_ID"].tolist() == ["P3", "P2", "P1"]


def test_staircase_adds_corners():
    xs, ys = staircase(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]))
    # (1,3) -> (2,3) -> (2,2) -> (3,2) -> (3,1)
    assert xs.tolist() == [1, 2, 2, 3, 3]
    assert ys.tolist() == [3, 3, 2, 2, 1]


@pytest.mark.parametrize("n", [0, 1])
def test_staircase_short_input_unchanged(n):
    xs, ys = staircase(np.arange(n, dtype=float), np.arange(n, dtype=float))
    assert len(xs) == len(ys) == n


# run_dea rounds scores and slacks to 6 decimals, so targets built from them
# can be off by about 1e-6.
TARGET_TOL = 1e-4


@pytest.mark.parametrize("plan, target", [
    ("P4", {"Good": 1.0, "Bad": 1.0}),   # P4's target is P1
    ("P5", {"Good": 2.0, "Bad": 2.0}),   # P5's target is P2
    ("P3", {"Good": 3.0, "Bad": 3.0}),   # efficient: its own values
])
def test_frontier_targets(line_results, plan, target):
    got = frontier_targets(row_of(line_results, plan), LINE_METRICS, "input")
    assert got == pytest.approx(target, abs=TARGET_TOL)


def test_frontier_targets_output_orientation(line_plans):
    results = run_dea(line_plans, metrics=LINE_METRICS, orientation="output")
    # Output orientation grows Good while keeping Bad <= 3: P4 and P5 can
    # both reach P3 (Good 3, Bad 3).
    for plan in ("P4", "P5"):
        got = frontier_targets(row_of(results, plan), LINE_METRICS, "output")
        assert got == pytest.approx({"Good": 3.0, "Bad": 3.0}, abs=TARGET_TOL)


@pytest.mark.parametrize("value, text", [
    (12.0, "12"),
    (1234.0, "1,234"),
    (0.5, "0.5"),
    (0.004, "0.004"),
    (0.0, "0"),
    (6.333333, "6.333"),
])
def test_fmt(value, text):
    assert fmt(value) == text


# --------------------------------------------------------------------------
# Window
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    """Keep saved base data in a temporary file, not the user's own
    settings."""
    path = str(tmp_path / "settings.ini")
    monkeypatch.setattr(app_module, "_settings",
                        lambda: QSettings(path, QSettings.IniFormat))


@pytest.fixture
def mock_results():
    return run_dea(make_mock_metrics())


@pytest.fixture
def window(qapp, mock_results):
    w = FrontierWindow(mock_results, n_default=10)
    yield w
    w.close()
    w.deleteLater()
    qapp.processEvents()


@pytest.fixture
def line_window(qapp, line_results):
    w = FrontierWindow(line_results, metrics=LINE_METRICS,
                       display_names={"Good": "Goodness", "Bad": "Badness"},
                       n_default=1, title="Test frontier")
    yield w
    w.close()
    w.deleteLater()
    qapp.processEvents()


def scatter_items(w):
    return [i for i in w.plot.items if isinstance(i, pg.ScatterPlotItem)]


def legend_names(w):
    return [label.text for _sample, label in w.plot.legend.items]


def panel_texts(w):
    return [label.text() for label in w.panelScroll.widget().findChildren(QLabel)]


def strip_texts(w):
    """The visible text in the plan strip under the chart."""
    return [label.text() for label in (w.stripName, w.stripBadge, w.stripScore)
            if label.isVisibleTo(w)]


def peer_buttons(w):
    return w.panelScroll.widget().findChildren(QPushButton)


def first_inefficient(results):
    return str(results.loc[off_frontier(results), "Plan_ID"].iloc[0])


def first_efficient(results):
    return str(results.loc[results["DEA_Efficient"] == 1, "Plan_ID"].iloc[0])


# ---- setup ---------------------------------------------------------------
def test_window_loads_ui_widgets(window):
    for name in ("titleLabel", "summaryLabel", "xCombo", "yCombo", "nSlider",
                 "nValue", "showOthers", "showLine", "plotWidget", "panelScroll"):
        assert hasattr(window, name), name


def test_title_and_summary(line_window):
    assert line_window.windowTitle() == "Test frontier"
    assert line_window.titleLabel.text() == "Test frontier"
    assert line_window.summaryLabel.text().startswith("3 of 5 plans")


def test_combos_use_display_names_and_store_columns(line_window):
    combo = line_window.xCombo
    assert [combo.itemText(i) for i in range(combo.count())] == ["Goodness", "Badness"]
    assert [combo.itemData(i) for i in range(combo.count())] == ["Good", "Bad"]
    assert line_window.xCombo.currentData() == "Good"
    assert line_window.yCombo.currentData() == "Bad"


def test_slider_range_is_number_of_off_frontier_plans(window, mock_results):
    n_ineff = int((mock_results["DEA_Status"] == "inefficient").sum())
    assert window.nSlider.minimum() == 0
    assert window.nSlider.maximum() == n_ineff
    assert window.nSlider.value() == 10
    assert window.nValue.text() == "10"


def test_n_default_capped_at_inefficient_count(line_window):
    # only 2 inefficient plans
    line_window.nSlider.setValue(99)
    assert line_window.nSlider.value() == 2


# ---- chart ---------------------------------------------------------------
def test_chart_layers(window, mock_results):
    n_eff = int(mock_results["DEA_Efficient"].sum())
    n_weak = int((mock_results["DEA_Status"] == "weakly efficient").sum())
    n_others = len(mock_results) - n_eff - n_weak - 10
    assert legend_names(window) == [
        f"Other plans ({n_others})",
        "Frontier for these 2 metrics only",
        "10 closest to frontier",
        f"On frontier, weak ({n_weak})",
        f"DEA frontier ({n_eff})",
    ]


def test_chart_points_match_groups(line_window):
    # n = 1: P5 is near, P4 is "other", P1-P3 are the frontier
    others, near, eff = scatter_items(line_window)
    assert sorted(others.data["data"]) == ["P4"]
    assert sorted(near.data["data"]) == ["P5"]
    assert sorted(eff.data["data"]) == ["P1", "P2", "P3"]


def test_hide_others_and_line(window):
    window.showOthers.setChecked(False)
    window.showLine.setChecked(False)
    names = legend_names(window)
    assert not any(n.startswith("Other plans") for n in names)
    assert "Frontier for these 2 metrics only" not in names
    assert len(scatter_items(window)) == 3   # near, weak, frontier


def test_slider_changes_near_group(window):
    window.nSlider.setValue(3)
    assert window.nValue.text() == "3"
    assert "3 closest to frontier" in legend_names(window)
    window.nSlider.setValue(0)
    assert not any("closest to frontier" in n for n in legend_names(window))


def test_axes_flip_for_lower_is_better(line_window):
    vb = line_window.plot.getViewBox()
    # x = Good (higher better), y = Bad (lower better)
    assert not vb.state["xInverted"]
    assert vb.state["yInverted"]
    line_window.xCombo.setCurrentIndex(1)   # Bad
    line_window.yCombo.setCurrentIndex(0)   # Good
    assert vb.state["xInverted"]
    assert not vb.state["yInverted"]


def test_axis_labels(line_window):
    assert "Goodness" in line_window.plot.getAxis("bottom").labelText
    assert "Badness" in line_window.plot.getAxis("left").labelText


def test_hover_text(line_window):
    tip = line_window._hover_text("Good", "Bad")
    text = tip(2.0, 3.0, "P5")
    assert text.splitlines() == ["P5", "Goodness: 2", "Badness: 3",
                                 "DEA score: 0.667"]


def test_point_click_selects_plan(line_window):
    class FakePoint:
        def data(self):
            return "P4"
    line_window._point_clicked(None, [FakePoint()])
    assert line_window.selected == "P4"


def test_point_click_with_no_points_does_nothing(line_window):
    line_window._point_clicked(None, [])
    assert line_window.selected is None


def test_selected_plan_is_ringed_and_labelled(line_window):
    line_window.select("P4")
    labels = [i for i in line_window.plot.items if isinstance(i, pg.TextItem)]
    assert [label.toPlainText() for label in labels] == ["P4"]
    ring = scatter_items(line_window)[-1]
    assert ring.data["x"].tolist() == [1.0]
    assert ring.data["y"].tolist() == [3.0]


# ---- side panel ----------------------------------------------------------
def test_starts_with_overview_and_click_hint(window):
    assert "Overview" in panel_texts(window)
    assert strip_texts(window) == ["Click a point to see a plan."]
    assert peer_buttons(window) == []


def test_overview_counts_and_ranges(line_window, line_results):
    texts = panel_texts(line_window)
    n_eff = int(line_results["DEA_Efficient"].sum())
    assert f"{len(line_results)} plans, {n_eff} on the DEA frontier" in texts

    # Goodness: higher is better, so best is the max
    good = line_results["Good"]
    assert (f"best {fmt(good.max())} · median {fmt(good.median())} · "
            f"worst {fmt(good.min())}") in texts
    # Badness: lower is better, so best is the min
    bad = line_results["Bad"]
    assert (f"best {fmt(bad.min())} · median {fmt(bad.median())} · "
            f"worst {fmt(bad.max())}") in texts


def test_overview_shows_load_report(qapp, line_results):
    report = LoadReport(files=6, split_vtds={"b": 14},
                        repeats={"a": ["a_copy"]})
    w = FrontierWindow(line_results, metrics=LINE_METRICS, report=report)
    try:
        assert ("6 file(s) loaded\n1 copies of other plans left out\n"
                "14 voting district(s) split by block plans") in panel_texts(w)
    finally:
        w.close()


def test_strip_for_inefficient_plan(line_window):
    line_window.select("P4")
    assert strip_texts(line_window) == ["P4", "off frontier", "DEA score 0.333"]


def test_panel_for_inefficient_plan(line_window):
    line_window.select("P4")
    texts = panel_texts(line_window)
    assert "How this plan compares" in texts
    # P4 needs Badness 1 to reach the frontier; Goodness is already there
    assert "frontier target 1" in texts
    assert sum(t.startswith("frontier target") for t in texts) == 1
    assert [b.text() for b in peer_buttons(line_window)] == ["P1"]


def test_panel_percentiles(line_window):
    line_window.select("P4")
    texts = panel_texts(line_window)
    # Goodness 1: 2 of 5 plans are <= 1. Badness 3: 3 of 5 plans are >= 3.
    assert "As good as or better than 40% of plans" in texts
    assert "As good as or better than 60% of plans" in texts


def test_panel_for_efficient_plan(window, mock_results):
    plan = first_efficient(mock_results)
    window.select(plan)
    texts = panel_texts(window)
    assert "on frontier" in strip_texts(window)
    assert any("on the DEA frontier" in t for t in texts)
    assert not any(t.startswith("frontier target") for t in texts)
    assert peer_buttons(window) == []


def test_panel_unknown_plan(window):
    window.select("No_Such_Plan")
    assert "No_Such_Plan not found." in panel_texts(window)


def test_peer_buttons_match_dea_peers(window, mock_results):
    plan = first_inefficient(mock_results)
    window.select(plan)
    expected = row_of(mock_results, plan)["DEA_Peers"].split(", ")
    assert [b.text() for b in peer_buttons(window)] == expected


def test_clicking_peer_selects_it(qapp, line_window):
    line_window.select("P5")
    (button,) = peer_buttons(line_window)
    peer = button.text()
    button.click()
    qapp.processEvents()
    assert line_window.selected == peer
    assert peer in strip_texts(line_window)


def test_clicking_peers_repeatedly_does_not_crash(qapp, window, mock_results):
    """Each click rebuilds the panel that holds the clicked button."""
    inefficient = mock_results.loc[off_frontier(mock_results), "Plan_ID"]
    for plan in inefficient.astype(str).head(15):
        window.select(plan)
        old_panel = window.panelScroll.widget()
        peer_buttons(window)[0].click()
        # The old panel is still alive right after the click (deleteLater).
        assert not sip.isdeleted(old_panel)
        # In the app, Qt's event loop deletes it once the click has finished.
        # The tests have no running event loop, so flush deletions by hand.
        qapp.sendPostedEvents(None, QEvent.DeferredDelete)
        assert sip.isdeleted(old_panel)
        assert window.selected != plan


def test_deselect(line_window):
    line_window.select("P4")
    line_window.select(None)
    assert "Overview" in panel_texts(line_window)
    assert strip_texts(line_window) == ["Click a point to see a plan."]
    assert not [i for i in line_window.plot.items if isinstance(i, pg.TextItem)]


# ---- plan status wording --------------------------------------------------
def first_weak(results):
    return str(results.loc[results["DEA_Status"] == "weakly efficient", "Plan_ID"].iloc[0])


def test_status_labels_avoid_efficient():
    assert set(STATUS_LABELS) == {"efficient", "weakly efficient", "inefficient"}
    assert not any("efficien" in label for label in STATUS_LABELS.values())


def test_mock_data_has_weak_frontier_plans(mock_results):
    # radial DEA on the default mock data gives 2 weak frontier plans
    assert (mock_results["DEA_Status"] == "weakly efficient").sum() == 2


def test_weak_plans_are_not_counted_as_closest(mock_results):
    near = near_frontier(mock_results, len(mock_results))
    assert set(near["DEA_Status"]) == {"inefficient"}


def test_weak_plans_drawn_as_own_group(window, mock_results):
    weak = sorted(mock_results.loc[mock_results["DEA_Status"] == "weakly efficient",
                                   "Plan_ID"])
    named = [i for i in scatter_items(window) if i.name()]
    (item,) = [i for i in named if i.name().startswith("On frontier, weak")]
    assert sorted(item.data["data"]) == weak


def test_panel_for_weak_plan(window, mock_results):
    window.select(first_weak(mock_results))
    assert "on frontier (weak)" in strip_texts(window)


# ---- zoom ----------------------------------------------------------------
def view_shares(w):
    """The visible part of each axis, as shares of its full view."""
    (x0, x1), (y0, y1) = w.plot.getViewBox().viewRange()
    x, y = w.xCombo.currentData(), w.yCombo.currentData()
    return w._to_shares(x, x0, x1), w._to_shares(y, y0, y1)


def zoom_to(w, x_shares, y_shares):
    """Zoom as a user would, by moving the view box."""
    x, y = w.xCombo.currentData(), w.yCombo.currentData()
    w.plot.getViewBox().setRange(xRange=w._from_shares(x, x_shares),
                                 yRange=w._from_shares(y, y_shares), padding=0)


def assert_shares(got, expected):
    for g, e in zip(got, expected):
        assert g == pytest.approx(e, abs=1e-6)


def test_starts_at_full_view(window):
    assert_shares(view_shares(window), [(0, 1), (0, 1)])


def test_full_view_pads_each_side(line_window):
    # Good runs 1-3, so the full view adds 10% of 2 on each side
    assert line_window._full_view("Good") == pytest.approx((0.8, 3.2))


def test_shares_measure_from_worst_end(line_window):
    # Bad is lower-is-better: its worst end is the high value
    assert line_window._to_shares("Bad", 2.6, 3.2) == pytest.approx((0, 0.25))
    assert line_window._from_shares("Bad", (0, 0.25)) == pytest.approx((2.6, 3.2))


@pytest.mark.parametrize("axis, index", [("y", 2), ("y", 3), ("x", 1), ("x", 2)])
def test_zoom_kept_when_metric_changes(window, axis, index):
    zoom_to(window, (0.2, 0.6), (0.5, 0.9))
    combo = window.yCombo if axis == "y" else window.xCombo
    combo.setCurrentIndex(index)
    assert_shares(view_shares(window), [(0.2, 0.6), (0.5, 0.9)])


def test_zoom_kept_through_several_changes(window):
    zoom_to(window, (0.1, 0.4), (0.3, 0.7))
    for x, y in [(1, 2), (3, 0), (2, 1), (0, 3)]:
        window.xCombo.setCurrentIndex(x)
        window.yCombo.setCurrentIndex(y)
        assert_shares(view_shares(window), [(0.1, 0.4), (0.3, 0.7)])


def test_zoom_kept_when_controls_change(window):
    zoom_to(window, (0.2, 0.6), (0.5, 0.9))
    window.nSlider.setValue(3)
    window.showOthers.setChecked(False)
    window.select(first_inefficient(window.results))
    assert_shares(view_shares(window), [(0.2, 0.6), (0.5, 0.9)])


# ---- county-split measure -------------------------------------------------
@pytest.fixture
def mock_metrics():
    return make_mock_metrics()


def mock_rescore(df):
    def rescore(metrics):
        return run_dea(df, metrics=metrics)
    return rescore


@pytest.fixture
def county_window(qapp, mock_metrics):
    w = FrontierWindow(run_dea(mock_metrics), county_methods=MOCK_COUNTY_METHODS,
                       rescore=mock_rescore(mock_metrics))
    yield w
    w.close()
    w.deleteLater()
    qapp.processEvents()


def choose_county(w, col):
    w.countyCombo.setCurrentIndex(w.countyCombo.findData(col))


def test_mock_data_has_all_county_measures(mock_metrics):
    for col in MOCK_COUNTY_METHODS:
        assert col in mock_metrics.columns
        assert (mock_metrics[col] >= 0).all()
    # every split county is in at least 2 pieces
    assert (mock_metrics["County_Split_Pieces"] >= 2 * mock_metrics["County_Splits"]).all()
    assert mock_metrics["County_HHI"].between(0, 1).all()


def test_county_combo_hidden_without_choices(window):
    assert not window.countyCombo.isVisibleTo(window)
    assert not window.countyLabel.isVisibleTo(window)


def test_county_combo_lists_measures(county_window):
    combo = county_window.countyCombo
    assert combo.isVisibleTo(county_window)
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Split Counties", "County Split Pieces", "Spill Ratio", "Herfindahl Index"]
    assert combo.currentData() == "County_Splits"


@pytest.mark.parametrize("col", ["County_Split_Pieces", "Spill_Ratio", "County_HHI"])
def test_choosing_county_measure_rescores(county_window, mock_metrics, col):
    choose_county(county_window, col)
    expected_metrics = {(col if m == "County_Splits" else m):
                        (MOCK_COUNTY_METHODS[col] if m == "County_Splits" else hb)
                        for m, hb in DEFAULT_METRICS.items()}
    assert county_window.metrics == expected_metrics
    expected = run_dea(mock_metrics, metrics=expected_metrics)
    assert county_window.results["DEA_Score"].tolist() == expected["DEA_Score"].tolist()
    n_eff = int(expected["DEA_Efficient"].sum())
    assert county_window.summaryLabel.text().startswith(f"{n_eff} of 60 plans")


def test_county_swap_replaces_axis(county_window):
    # y starts on County_Splits, the second metric
    assert county_window.yCombo.currentData() == "County_Splits"
    choose_county(county_window, "County_HHI")
    assert county_window.xCombo.currentData() == "Compactness"
    assert county_window.yCombo.currentData() == "County_HHI"
    names = [county_window.yCombo.itemText(i) for i in range(county_window.yCombo.count())]
    assert "County splits" in names
    assert "Herfindahl Index" not in names and "Split Counties" not in names


@pytest.mark.parametrize("col, measure", [
    ("County_Splits", "Split Counties"), ("Spill_Ratio", "Spill Ratio"),
    ("County_HHI", "Herfindahl Index")])
def test_county_axis_keeps_its_name_and_titles_the_measure(
        county_window, col, measure):
    choose_county(county_window, col)
    assert county_window.yCombo.currentText() == "County splits"
    title = county_window.plot.getAxis("left").labelText
    assert title == f"County splits: {measure}  (better ↑)"


def test_county_axis_uses_the_measure_name_without_a_choice(line_window):
    # No county-split choice: every metric keeps its own name
    assert line_window.yCombo.currentText() == "Badness"


def test_county_swap_flips_axis_for_hhi(county_window):
    vb = county_window.plot.getViewBox()
    assert vb.state["yInverted"]            # split counties: lower is better
    choose_county(county_window, "County_HHI")
    assert not vb.state["yInverted"]        # Herfindahl index: higher is better


def test_county_swap_keeps_selection_and_zoom(county_window):
    zoom_to(county_window, (0.2, 0.6), (0.5, 0.9))
    county_window.select("Plan_005")
    choose_county(county_window, "Spill_Ratio")
    assert county_window.selected == "Plan_005"
    assert "Spill Ratio ↓" in panel_texts(county_window)
    assert_shares(view_shares(county_window), [(0.2, 0.6), (0.5, 0.9)])


def test_county_swap_updates_slider_range(county_window):
    choose_county(county_window, "Spill_Ratio")
    n_off = int(off_frontier(county_window.results).sum())
    assert county_window.nSlider.maximum() == n_off
    assert county_window.nSlider.value() <= n_off


def test_failed_rescore_keeps_old_measure(qapp, mock_metrics, monkeypatch):
    warnings = []
    monkeypatch.setattr(app_module.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))

    def broken(metrics):
        raise RuntimeError("solver missing")

    w = FrontierWindow(run_dea(mock_metrics), county_methods=MOCK_COUNTY_METHODS,
                       rescore=broken)
    before = w.results.copy()
    choose_county(w, "Spill_Ratio")
    assert warnings == ["solver missing"]
    assert w.countyCombo.currentData() == "County_Splits"
    assert "County_Splits" in w.metrics
    assert w.results.equals(before)
    w.close()


# --------------------------------------------------------------------------
# Real plans: measured by plan_metrics, scored with SBM
# --------------------------------------------------------------------------
# These use the four hand-made geounits and five plans in conftest.py in
# place of the PA download. In that data, p4 is on the frontier when the
# county measure is the Herfindahl index (higher is better), and off it
# with split counties, or if the index were read as lower is better.
COUNTY_COLUMNS = list(plan_metrics.DIRECTION) + [
    "county_split_intersections", "spill_ratio", "county_hhi"]


@pytest.fixture
def plan_table(geounits, plans):
    """What PlanLoader measures: DIRECTION plus every county measure."""
    return plan_metrics.measure(
        plans, geounits, list(plan_metrics.COUNTY_SPLIT_DIRECTION))


def efficient_of(results, plan_id):
    return int(row_of(results, plan_id)["DEA_Efficient"])


def test_score_sbm_scores_only_the_given_metrics(plan_table):
    # dea.score rejects columns with no direction, so the extra county
    # measures in the table must be left out
    direction = plan_metrics.DIRECTION
    results = score_sbm(plan_table, direction)
    assert "spill_ratio" not in results.columns
    expected = dea.score(plan_table[list(direction)], direction, "sbm")
    assert results["DEA_Score"].to_numpy() == pytest.approx(expected.to_numpy())


def test_sbm_rescorer_swaps_county_measure(plan_table):
    rescore = sbm_rescorer(plan_table)
    with_splits = app_module._higher_is_better(plan_metrics.DIRECTION)
    with_hhi = {("county_hhi" if m == "split_counties" else m): hb
                for m, hb in with_splits.items()}
    with_hhi["county_hhi"] = True

    assert efficient_of(rescore(with_splits), "p4") == 0
    assert efficient_of(rescore(with_hhi), "p4") == 1
    assert efficient_of(rescore({**with_hhi, "county_hhi": False}), "p4") == 0


def ready_base(geounits, blocks=None):
    """Base data that is already read, so PlanLoader reads no files."""
    return BaseData("shapes.zip", "table.csv", dict(EXAMPLE_COLUMNS),
                    geounits=geounits, blocks=blocks)


def loading(geounits, remember=False):
    """What PlanLoading._start_loading records, for calling _loaded."""
    plans = PlanFiles(["p1.csv"], "42", blocks=False)
    return plans, ready_base(geounits), remember


def test_plan_loader_measures_every_county_measure(
        geounits, plans, tmp_path, monkeypatch):
    # One "GEOID20,District" file per plan, as Dave's Redistricting App
    # exports them
    paths = []
    for name in plans.columns:
        path = tmp_path / f"{name}.csv"
        plans[name].rename("District").rename_axis("GEOID20").to_csv(path)
        paths.append(str(path))
    loader = PlanLoader(paths, ready_base(geounits))
    done, failed = [], []
    loader.done.connect(done.append)
    loader.failed.connect(failed.append)
    loader.run()   # in this thread, in place of start()

    assert failed == []
    table, results = done[0]
    assert list(table.columns) == COUNTY_COLUMNS
    assert sorted(results["Plan_ID"]) == ["p1", "p2", "p3", "p4", "p5"]
    assert efficient_of(results, "p4") == 0


def test_loaded_window_rescores_real_plans(qapp, window, plan_table,
                                           geounits, monkeypatch):
    monkeypatch.setattr(window, "_progress", QLabel(), raising=False)
    monkeypatch.setattr(window, "_loading", loading(geounits),
                        raising=False)
    # A failed rescore opens a modal warning, which would hang the test
    # with no screen. Record it instead.
    warnings = []
    monkeypatch.setattr(app_module.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    results = score_sbm(plan_table, plan_metrics.DIRECTION)

    window._loaded((plan_table, results))
    w = qapp.frontier_window
    try:
        assert not w.countyCombo.isHidden()
        assert [w.countyCombo.itemData(i) for i in range(w.countyCombo.count())] \
            == list(plan_metrics.COUNTY_SPLIT_DIRECTION)

        choose_county(w, "county_hhi")
        assert warnings == []
        assert w.metrics["county_hhi"] is True
        assert "split_counties" not in w.metrics
        assert efficient_of(w.results, "p4") == 1
    finally:
        w.close()
        del qapp.frontier_window


def test_plan_loader_notes_split_vtds_in_block_plans(
        geounits, tmp_path, monkeypatch):
    # Two blocks per geounit, each with half its people. In plan
    # "blocks", g3's blocks are in districts 2 and 1, so g3 is split.
    blocks = [f"4200100000000{i:02d}" for i in range(8)]
    table = plan_metrics.blocks_from_table(pd.DataFrame({
        "block": blocks,
        "vtd": [g for g in geounits.index for _ in range(2)],
        "population": [p / 2 for p in geounits["population"] for _ in range(2)],
    }))
    path = tmp_path / "blocks.csv"
    pd.DataFrame({"GEOID20": blocks,
                  "District": ["1", "1", "2", "2", "2", "1", "2", "2"]}
                 ).to_csv(path, index=False)
    loader = PlanLoader([str(path)], ready_base(geounits, table))
    done, failed, reported = [], [], []
    loader.done.connect(done.append)
    loader.failed.connect(failed.append)
    loader.reported.connect(reported.append)
    loader.run()

    assert failed == []
    assert reported == [LoadReport(files=1, split_vtds={"blocks": 1})]
    # Counted by block: district 1 has 100 + 75 = 175 of 400 people, not
    # the 200 of whole voting districts.
    table, _results = done[0]
    assert table.loc["blocks", "max_pop_deviation"] == pytest.approx(12.5)


def test_plan_loader_reports_repeated_plans(
        geounits, plans, tmp_path, monkeypatch):
    paths = []
    copies = plans.assign(p1_copy=plans["p1"].map({1: 2, 2: 1}))
    for name in copies.columns:
        path = tmp_path / f"{name}.csv"
        copies[name].rename("District").rename_axis("GEOID20").to_csv(path)
        paths.append(str(path))
    loader = PlanLoader(paths, ready_base(geounits))
    done, reported = [], []
    loader.done.connect(done.append)
    loader.reported.connect(reported.append)
    loader.run()

    (report,) = reported
    assert report == LoadReport(files=6, repeats={"p1": ["p1_copy"]})
    assert "p1_copy" not in set(done[0][1]["Plan_ID"])


def test_load_message_explains_copies_and_splits():
    message = load_message(LoadReport(
        files=4, split_vtds={"blocks": 14}, repeats={"a": ["b", "c"]}))
    assert "Same map in more than one file" in message
    assert "2 file(s) draw exactly the same districts" in message
    assert "Kept a. Left out: b, c" in message
    assert "blocks: 14 voting district(s)" in message


def test_load_message_is_empty_when_nothing_changed():
    assert load_message(LoadReport(files=3)) == ""


def test_load_message_escapes_plan_names():
    message = load_message(LoadReport(files=2, repeats={"a<b": ["c&d"]}))
    assert "a&lt;b" in message and "c&amp;d" in message


# ---- start window --------------------------------------------------------
def test_start_window_explains_and_offers_the_examples(qapp, monkeypatch):
    started = []
    w = StartWindow()
    monkeypatch.setattr(w, "_start_loading",
                        lambda *args, **kwargs: started.append((args, kwargs)))
    try:
        text = " ".join(label.text() for label in w.findChildren(QLabel))
        assert "Precinct Assignment" in text
        assert w.examplesButton.isEnabled()
        assert not w.baseAction.isEnabled()   # no plans yet
        w.examplesButton.click()

        ((plans, base), kwargs), = started
        assert len(plans.paths) == 50
        assert all(p.endswith(".csv") for p in plans.paths)
        assert base == example_base_data()
        assert kwargs == {"remember": False}
    finally:
        w.close()


def test_start_window_opens_a_frontier_window_when_loaded(
        qapp, plan_table, geounits, monkeypatch):
    w = StartWindow()
    monkeypatch.setattr(w, "_progress", QLabel(), raising=False)
    w._loading = loading(geounits)
    shown = []
    monkeypatch.setattr(app_module.QMessageBox, "information",
                        lambda *args: shown.append(args[2]))
    w._set_report(LoadReport(files=5, repeats={"p1": ["p1_copy"]}))

    w._loaded((plan_table, score_sbm(plan_table, plan_metrics.DIRECTION)))
    new = qapp.frontier_window
    try:
        assert isinstance(new, FrontierWindow)
        assert new.report.left_out == 1
        assert new.plans.state == "42"
        assert new.baseAction.isEnabled()
        assert "Same map in more than one file" in shown[0]
    finally:
        new.close()
        del qapp.frontier_window


# ---- opening plans -------------------------------------------------------
PA_PLAN = "GEOID20,District\n42001000010,1\n42001000020,2\n"
PA_BLOCK_PLAN = "GEOID20,District\n420010301011000,1\n"


def write_plan(folder, name, text=PA_PLAN):
    path = folder / f"{name}.csv"
    path.write_text(text)
    return str(path)


def test_plan_files_reads_state_and_geounit(tmp_path):
    vtd = write_plan(tmp_path, "a")
    block = write_plan(tmp_path, "b", PA_BLOCK_PLAN)
    assert plan_files([vtd]) == PlanFiles([vtd], "42", blocks=False)
    plans = plan_files([block, vtd])
    assert plans.blocks
    assert plans.paths == [vtd, block]
    assert plans.state_name == "Pennsylvania"


def test_csv_paths_takes_csv_files_and_folders(tmp_path):
    folder = tmp_path / "plans"
    folder.mkdir()
    b, a = write_plan(folder, "b"), write_plan(folder, "a")
    (folder / "notes.txt").write_text("not a plan")
    c = write_plan(tmp_path, "c")
    assert csv_paths([str(folder), c, str(folder / "notes.txt")]) == [a, b, c]


@pytest.fixture
def opener(qapp, monkeypatch):
    """A start window that records what opening plans does: the dialogs it
    shows, the loads it starts and its warnings. ``answer`` sets what the
    base data dialog does when shown."""
    w = StartWindow()
    record = SimpleNamespace(window=w, dialogs=[], started=[], warnings=[],
                             answer=lambda dialog: False)

    def exec_(dialog):
        record.dialogs.append(dialog)
        accepted = record.answer(dialog)
        return app_module.QDialog.Accepted if accepted \
            else app_module.QDialog.Rejected
    monkeypatch.setattr(BaseDataDialog, "exec_", exec_)
    monkeypatch.setattr(w, "_start_loading",
                        lambda plans, base, **_: record.started.append(
                            (plans, base)))
    monkeypatch.setattr(app_module.QMessageBox, "warning",
                        lambda *args: record.warnings.append(args[2]))
    yield record
    w.close()


def dialog_text(dialog):
    return " ".join(label.text() for label in dialog.findChildren(QLabel))


def test_open_asks_for_base_data_then_loads(opener, geounits, tmp_path):
    plan = write_plan(tmp_path, "a")
    shapes, table = write_base_files(geounits, tmp_path)

    def choose(dialog):
        dialog.set_shapes(shapes)
        dialog.set_table(table)
        return dialog.okButton.isEnabled()
    opener.answer = choose
    opener.window.open_paths([plan])

    (dialog,) = opener.dialogs
    assert "1 plan file(s) for Pennsylvania" in dialog_text(dialog)
    assert dialog.okButton.text() == "Measure plans"
    ((plans, base),) = opener.started
    assert plans.paths == [plan]
    assert (base.state, base.shapes_path, base.table_path) == \
        ("42", shapes, table)
    # Saved only once the load works, in _loaded
    assert saved_base_data("42") is None


def test_open_uses_saved_base_data_without_asking(opener, geounits, tmp_path):
    shapes, table = write_base_files(geounits, tmp_path)
    saved = BaseData(shapes, table, dict(EXAMPLE_COLUMNS), state="42")
    save_base_data(saved)
    folder = tmp_path / "plans"
    folder.mkdir()
    plan = write_plan(folder, "a")
    opener.window.open_paths([str(folder)])
    assert opener.dialogs == []
    ((plans, base),) = opener.started
    assert plans.paths == [plan]
    assert base == saved


def test_folder_buttons_open_a_folder(opener, tmp_path, monkeypatch):
    folder = tmp_path / "plans"
    folder.mkdir()
    plan = write_plan(folder, "a")
    save_base_data(BaseData(plan, plan, dict(EXAMPLE_COLUMNS), state="42"))
    monkeypatch.setattr(app_module.QFileDialog, "getExistingDirectory",
                        lambda *args: str(folder))

    opener.window.folderButton.click()
    ((plans, _base),) = opener.started
    assert plans.paths == [plan]

    frontier = FrontierWindow(run_dea(make_mock_metrics()))
    try:
        toolbar = frontier.findChildren(QToolBar)[0]
        assert frontier.folderAction in toolbar.actions()
    finally:
        frontier.close()


def test_open_folder_with_no_plans_warns(opener, tmp_path):
    opener.window.open_paths([str(tmp_path)])
    assert opener.warnings == ["There are no CSV files in what you opened."]
    assert opener.started == []


def test_open_non_plan_file_warns(opener, tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text("0.3,5\n0.4,6\n")
    opener.window.open_paths([str(path)])
    assert "looks like a metrics table" in opener.warnings[0]
    assert opener.dialogs == [] and opener.started == []


def test_block_plans_ask_for_the_block_file(opener, geounits, tmp_path):
    shapes, table = write_base_files(geounits, tmp_path)
    save_base_data(BaseData(shapes, table, dict(EXAMPLE_COLUMNS), state="42"))
    blocks = write_pl_zip(tmp_path / "pa2020.pl.zip")

    def choose(dialog):
        assert dialog.blockPath.isVisibleTo(dialog)
        assert not dialog.okButton.isEnabled()   # files filled, no blocks
        dialog.set_block_table(str(blocks))
        return dialog.okButton.isEnabled()
    opener.answer = choose
    opener.window.open_paths([write_plan(tmp_path, "b", PA_BLOCK_PLAN)])

    assert len(opener.dialogs) == 1
    ((_plans, base),) = opener.started
    assert base.block_table_path == str(blocks)
    assert base.shapes_path == shapes   # kept from the saved choice


def test_saved_base_data_with_a_moved_file_asks_again(opener, tmp_path):
    save_base_data(BaseData(str(tmp_path / "gone.zip"), str(tmp_path / "gone.csv"),
                            dict(EXAMPLE_COLUMNS), state="42"))
    opener.window.open_paths([write_plan(tmp_path, "a")])
    assert len(opener.dialogs) == 1
    assert opener.started == []   # the dialog was cancelled


def test_saved_base_data_is_per_state(tmp_path):
    base = BaseData("s.zip", "t.csv", dict(EXAMPLE_COLUMNS), "b.zip", "42")
    save_base_data(base)
    assert saved_base_data("42") == base
    assert saved_base_data("39") is None


@pytest.mark.parametrize("remember", [True, False])
def test_load_saves_base_data_unless_told_not_to(
        qapp, plan_table, geounits, monkeypatch, remember):
    w = StartWindow()
    monkeypatch.setattr(w, "_progress", QLabel(), raising=False)
    plans, base, _ = loading(geounits)
    base.state = "42"
    w._loading = (plans, base, remember)
    w._loaded((plan_table, score_sbm(plan_table, plan_metrics.DIRECTION)))
    try:
        assert (saved_base_data("42") == base) is remember
    finally:
        qapp.frontier_window.close()
        del qapp.frontier_window


def test_failed_load_offers_other_base_data(opener, geounits, monkeypatch):
    plans, base, _ = loading(geounits)
    w = opener.window
    w._loading = (plans, base, True)
    w._progress = QLabel()
    monkeypatch.setattr(app_module.QMessageBox, "exec_", lambda box: 0)
    monkeypatch.setattr(
        app_module.QMessageBox, "clickedButton",
        lambda box: next(b for b in box.buttons()
                         if b.text().startswith("Choose other")))
    other = ready_base(geounits)
    other.table_path = "other.csv"
    monkeypatch.setattr(BaseDataDialog, "base_data", lambda dialog: other)
    opener.answer = lambda dialog: True

    w._load_failed("The plans are for Pennsylvania, but ...")
    assert opener.started == [(plans, other)]


# ---- base data -------------------------------------------------------------
@pytest.mark.parametrize("columns, role, expected", [
    (["GEOID20", "pop", "ndv", "nrv"], "population", "pop"),
    (["geoid", "POPULATION"], "population", "POPULATION"),
    (["GEOID", "GEOID20"], "geoid", "GEOID20"),
    (["NAME", "AREA"], "dem", None),
])
def test_guess_column(columns, role, expected):
    assert guess_column(columns, role) == expected


def pl_line(values: dict[int, str], width: int) -> str:
    """One pipe-separated PL 94-171 line with ``values`` at their fields."""
    return "|".join(values.get(i, "") for i in range(width))


def write_pl_zip(path):
    """A tiny Census PL 94-171 zip: one block of VTD 42001000310 with 7
    people."""
    geo = plan_metrics.PL_GEO_FIELDS
    counts = plan_metrics.PL_COUNT_FIELDS
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("pageo2020.pl", pl_line(
            {geo["sumlev"]: "750", geo["logrecno"]: "0000002",
             geo["geocode"]: "420010301011000", geo["state"]: "42",
             geo["county"]: "001", geo["vtd"]: "000310"}, 95) + "\n")
        z.writestr("pa000012020.pl", pl_line(
            {counts["logrecno"]: "0000002", counts["population"]: "7"}, 76)
            + "\n")
    return path


def test_read_blocks_reads_census_pl_zip_and_csv(tmp_path):
    expected = {"420010301011000": {"vtd": "42001000310", "population": 7}}
    pl = write_pl_zip(tmp_path / "pa2020.pl.zip")
    assert read_blocks(str(pl)).to_dict("index") == expected

    csv = tmp_path / "blocks.csv"
    csv.write_text("block,vtd,pop\n420010301011000,42001000310,7\n")
    assert read_blocks(str(csv)).to_dict("index") == expected


def test_read_blocks_rejects_another_zip(tmp_path):
    other = tmp_path / "BlockAssign_ST42_PA.zip"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("BlockAssign_ST42_PA_VTD.txt", "BLOCKID|COUNTYFP|DISTRICT\n")
    with pytest.raises(ValueError, match="not the Census redistricting data"):
        read_blocks(str(other))


def write_base_files(geounits, folder):
    """The conftest geounits as a user would have them: shapes + table."""
    shapes = folder / "shapes.geojson"
    geounits[["geometry"]].rename_axis("GEOID20").reset_index().to_file(shapes)
    table = folder / "table.csv"
    geounits.drop(columns="geometry").rename(
        columns={"population": "pop", "dem": "ndv", "rep": "nrv"}
    ).rename_axis("GEOID20").to_csv(table)
    return str(shapes), str(table)


def test_base_data_dialog_guesses_columns(qapp, geounits, tmp_path):
    shapes, table = write_base_files(geounits, tmp_path)
    dialog = BaseDataDialog()
    try:
        assert not dialog.okButton.isEnabled()
        dialog.set_shapes(shapes)
        dialog.set_table(table)
        assert dialog.okButton.isEnabled()

        base = dialog.base_data()
        assert base.columns == {"shapes_geoid": "GEOID20", "geoid": "GEOID20",
                                "population": "pop", "county": "county",
                                "dem": "ndv", "rep": "nrv"}
        assert base.block_table_path is None
    finally:
        dialog.close()


def test_base_data_dialog_county_can_come_from_geoid(qapp, geounits, tmp_path):
    shapes, table = write_base_files(geounits, tmp_path)
    dialog = BaseDataDialog()
    try:
        dialog.set_shapes(shapes)
        dialog.set_table(table)
        county = dialog.combos["county"]
        county.setCurrentIndex(county.findText(app_module.COUNTY_FROM_GEOID))
        assert dialog.base_data().columns["county"] is None
        assert dialog.okButton.isEnabled()
    finally:
        dialog.close()


def test_base_data_reads_user_files(geounits, tmp_path):
    shapes, table = write_base_files(geounits, tmp_path)
    base = BaseData(shapes, table, dict(EXAMPLE_COLUMNS))
    base.read()
    assert sorted(base.geounits.index) == sorted(geounits.index)
    assert base.geounits["population"].tolist() == [100, 100, 150, 50]
    assert base.blocks is None


def test_example_plans_load_offline(monkeypatch):
    """The examples ship with their base data: no network is needed."""
    def no_network(*args, **kwargs):
        raise AssertionError("the app tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", no_network)

    paths = sorted(str(p) for p in app_module.EXAMPLE_PLANS.glob("*.csv"))
    loader = PlanLoader(paths, example_base_data())
    done, failed, reported = [], [], []
    loader.done.connect(done.append)
    loader.failed.connect(failed.append)
    loader.reported.connect(reported.append)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # precincts with no population
        loader.run()

    assert failed == []
    _table, results = done[0]
    assert len(results) == 39
    assert int(results["DEA_Efficient"].sum()) == 10
    assert reported[0].left_out == 11


def test_base_data_dialog_names_the_files_for_the_state(qapp):
    dialog = BaseDataDialog(plans=PlanFiles(["a.csv"], "42", blocks=True))
    try:
        text = dialog_text(dialog)
        for name in ("tl_2020_42_vtd20.zip", "pa_2020_vtd.csv",
                     "pa2020.pl.zip"):
            assert name in text
        assert "Base data for Pennsylvania" == dialog.windowTitle()
    finally:
        dialog.close()


def test_base_data_dialog_hides_the_block_file_for_vtd_plans(qapp):
    dialog = BaseDataDialog(plans=PlanFiles(["a.csv"], "39", blocks=False))
    try:
        assert not dialog.blockPath.isVisibleTo(dialog)
        assert "tl_2020_39_vtd20.zip" in dialog_text(dialog)
    finally:
        dialog.close()


def test_base_data_dialog_offers_the_example_files_for_pa(qapp):
    def buttons(state):
        dialog = BaseDataDialog(plans=PlanFiles(["a.csv"], state, False))
        texts = [b.text() for b in dialog.findChildren(QPushButton)]
        dialog.close()
        return texts
    assert "Use the example Pennsylvania files" in buttons("42")
    assert not any("example" in t for t in buttons("39"))


def test_base_data_dialog_folds_columns_away_when_guessed(
        qapp, geounits, tmp_path):
    shapes, table = write_base_files(geounits, tmp_path)
    dialog = BaseDataDialog()
    try:
        dialog.set_shapes(shapes)
        dialog.set_table(table)
        assert not dialog.columnsBox.isVisibleTo(dialog)
        assert dialog.columnsNote.text() == "Found from the column names."
    finally:
        dialog.close()


def test_base_data_dialog_opens_columns_when_a_guess_fails(
        qapp, geounits, tmp_path):
    shapes, _ = write_base_files(geounits, tmp_path)
    odd = tmp_path / "odd.csv"
    pd.DataFrame({"GEOID20": ["g1"], "people": [1], "D": [1], "R": [1]}
                 ).to_csv(odd, index=False)
    dialog = BaseDataDialog()
    try:
        dialog.set_shapes(shapes)
        dialog.set_table(str(odd))
        assert dialog.columnsBox.isVisibleTo(dialog)
        assert not dialog.okButton.isEnabled()
    finally:
        dialog.close()


def test_base_data_rejects_another_states_files(geounits, tmp_path):
    shapes, table = write_base_files(geounits, tmp_path)
    base = BaseData(shapes, table, dict(EXAMPLE_COLUMNS), state="42")
    with pytest.raises(ValueError, match="plans are for Pennsylvania"):
        base.read()
