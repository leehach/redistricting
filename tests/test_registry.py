"""
Tests for redistricting/metrics_gui/registry.py.

Run from the folder that holds ``redistricting/``:

    python -m pytest tests/test_registry.py

The GUI modules import each other by bare name (``from registry import ...``) because the app is
run from inside metrics_gui, so that folder goes on the path here too.
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "redistricting" / "metrics_gui"))
import registry  # noqa: E402
from registry import (PlanContext, auto_match, needed_fields, run_metrics,  # noqa: E402
                      table_columns)


@pytest.fixture
def fields(monkeypatch):
    """a clean FIELDS with district + two vote fields, so tests don't depend on metrics.py"""
    monkeypatch.setattr(registry, "FIELDS", {})
    registry.field("district", "District", ["district", "dist", "cd"])
    registry.field("dem_votes", "Democratic votes", ["dem_votes", "dem"], numeric=True)
    registry.field("rep_votes", "Republican votes", ["rep_votes", "rep"], numeric=True)
    return registry.FIELDS


@pytest.fixture
def empty_registry(monkeypatch):
    monkeypatch.setattr(registry, "REGISTRY", {})
    return registry.REGISTRY


@pytest.fixture
def precincts():
    # 5 precincts in 3 districts. district sums: 1 = 60/40, 2 = 30/70, 3 = 70/30
    return pd.DataFrame({"District": [1, 1, 2, 2, 3],
                         "Dem Votes": [30, 30, 20, 10, 70],
                         "Rep Votes": [20, 20, 40, 30, 30]})


@pytest.fixture
def ctx(fields, precincts):
    return PlanContext(precincts, {"district": "District", "dem_votes": "Dem Votes",
                                   "rep_votes": "Rep Votes"})


# --- field / metric registration ---

def test_field_adds_in_order(fields):
    assert list(fields) == ["district", "dem_votes", "rep_votes"]
    assert fields["dem_votes"].numeric and not fields["district"].numeric


def test_metric_decorator_registers_and_returns_the_function(empty_registry):
    @registry.metric("Group", "Thing", needs=["dem_votes"])
    def thing(ctx):
        return {}

    assert thing.__name__ == "thing"  # still usable as a normal function
    (m,) = empty_registry["Group"]
    assert m.name == "Thing" and m.func is thing
    assert m.needs == ["district", "dem_votes"]  # district always added first


def test_needed_fields_dedupes_and_follows_field_order(fields, empty_registry):
    registry.metric("G", "a", needs=["rep_votes"])(lambda c: {})
    registry.metric("G", "b", needs=["rep_votes", "dem_votes"])(lambda c: {})
    assert needed_fields(empty_registry["G"]) == ["district", "dem_votes", "rep_votes"]


# --- table_columns / has_shapes ---

def test_table_columns_drops_geometry_only():
    gdf = gpd.GeoDataFrame({"a": [1], "b": [2]}, geometry=[Point(0, 0)])
    assert registry.has_shapes(gdf)
    assert table_columns(gdf) == ["a", "b"]


def test_plain_dataframe_has_no_shapes():
    df = pd.DataFrame({"a": [1], "geometry": ["not a shape"]})
    assert not registry.has_shapes(df)
    assert table_columns(df) == ["a", "geometry"]


# --- auto_match ---

def test_auto_match_ignores_case_and_spaces(fields, precincts):
    found = auto_match(precincts, ["district", "dem_votes", "rep_votes"])
    assert found == {"district": "District", "dem_votes": "Dem Votes", "rep_votes": "Rep Votes"}


def test_exact_match_beats_partial(fields):
    # "dist" exact-matches DIST, and is also inside "district_name"
    df = pd.DataFrame({"district_name": ["x"], "DIST": [1]})
    assert auto_match(df, ["district"]) == {"district": "DIST"}


def test_numeric_field_skips_text_columns(fields):
    df = pd.DataFrame({"dem": ["lots"], "dem_total": [5]})
    assert auto_match(df, ["dem_votes"]) == {"dem_votes": "dem_total"}


def test_one_column_is_never_matched_twice(fields):
    df = pd.DataFrame({"dem_rep": [1]})  # partial-matches both vote fields
    found = auto_match(df, ["dem_votes", "rep_votes"])
    assert found == {"dem_votes": "dem_rep"}


def test_already_matched_fields_are_kept(fields, precincts):
    found = auto_match(precincts, ["district", "dem_votes"], already={"dem_votes": "Rep Votes"})
    assert found["dem_votes"] == "Rep Votes"
    assert found["district"] == "District"


def test_no_match_leaves_the_field_out(fields):
    assert auto_match(pd.DataFrame({"zzz": [1]}), ["district"]) == {}


# --- PlanContext ---

def test_numeric_column_coerces_text_and_fills_blanks(fields):
    df = pd.DataFrame({"d": [1, 2], "v": ["10", None]})
    ctx = PlanContext(df, {"district": "d", "dem_votes": "v"})
    assert ctx.column("dem_votes").tolist() == [10, 0]


def test_numeric_column_with_no_numbers_raises(fields):
    df = pd.DataFrame({"d": [1], "v": ["abc"]})
    ctx = PlanContext(df, {"district": "d", "dem_votes": "v"})
    with pytest.raises(ValueError, match="no numbers"):
        ctx.column("dem_votes")


def test_sum_by_district(ctx):
    sums = ctx.sum_by_district("dem_votes", "rep_votes")
    assert sums["dem_votes"].tolist() == [60, 30, 70]
    assert sums["rep_votes"].tolist() == [40, 70, 30]


def test_partisan_scores_and_winners(ctx):
    scores, districts = ctx.partisan
    assert districts["winner"].tolist() == ["D", "R", "D"]
    assert districts["dem_share"].tolist() == [0.6, 0.3, 0.7]
    assert scores["dem_seats"] == 2 and scores["rep_seats"] == 1
    # wasted: D = 10 + 30 + 20, R = 40 + 20 + 30, over 300 votes
    assert scores["efficiency_gap"] == pytest.approx(-0.1)


def test_partisan_is_only_computed_once(ctx):
    assert ctx.partisan is ctx.partisan


def test_district_shapes_reprojects_lat_long():
    df = gpd.GeoDataFrame({"d": [1, 1, 2]},
                          geometry=[Point(-75, 40).buffer(.01), Point(-75.01, 40).buffer(.01),
                                    Point(-76, 40).buffer(.01)], crs="EPSG:4326")
    shapes = PlanContext(df, {"district": "d"}).district_shapes
    assert len(shapes) == 2
    assert not shapes.crs.is_geographic


# --- run_metrics ---

def test_run_metrics_builds_one_row_per_district(ctx, empty_registry):
    registry.metric("G", "per district")(lambda c: c.sum_by_district("dem_votes")["dem_votes"])
    registry.metric("G", "plan wide")(lambda c: {"total": 160})

    table = run_metrics(ctx, empty_registry["G"], plan_name="plan_a")
    assert list(table.columns) == ["plan", "district", "dem_votes", "total"]
    assert table["district"].tolist() == [1, 2, 3]
    assert table["dem_votes"].tolist() == [60, 30, 70]
    assert (table["total"] == 160).all() and (table["plan"] == "plan_a").all()


def test_run_metrics_drops_blank_districts(fields):
    df = pd.DataFrame({"d": [2, None, 1]})
    table = run_metrics(PlanContext(df, {"district": "d"}), [])
    assert table["district"].tolist() == [1, 2]
