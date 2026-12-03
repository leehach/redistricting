"""
Tests for redistricting/metrics_gui/metrics.py: the partisan, compactness and original county
split metrics. the sprint metrics from #59 are covered in test_metrics_registry.py on dev

Run from the folder that holds ``redistricting/``:

    python -m pytest tests/test_metrics.py
"""

import math
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "redistricting" / "metrics_gui"))
import metrics  # noqa: E402,F401 (registers the metrics)
from registry import FIELDS, REGISTRY, PlanContext, run_metrics  # noqa: E402

# population is here for dev's county split metrics (#59), which need it
COLUMNS = {"district": "district", "dem_votes": "dem", "rep_votes": "rep", "county": "county",
           "population": "pop"}


def get_metric(group, name):
    return next(m for m in REGISTRY[group] if m.name == name)


@pytest.fixture
def plan():
    """5 square precincts, 1000 m on a side, in 3 districts:

        district 1 = precincts 0+1 (a 2x1 rectangle), 2 = precincts 2+3 (2x1),
        3 = precinct 4 (square)
        votes by district: 1 = 60/40, 2 = 30/70, 3 = 70/30
        county A = precincts 0-1, county B = 2-4 (so B is split between districts 2 and 3)
    """
    squares = [box(x * 1000, 0, (x + 1) * 1000, 1000) for x in range(5)]
    return gpd.GeoDataFrame({"district": [1, 1, 2, 2, 3],
                             "dem": [30, 30, 20, 10, 70],
                             "rep": [20, 20, 40, 30, 30],
                             "county": ["A", "A", "B", "B", "B"],
                             "pop": [100, 100, 100, 100, 100]},
                            geometry=squares, crs="EPSG:3857")


@pytest.fixture
def ctx(plan):
    return PlanContext(plan, COLUMNS)


def test_fields_are_registered():
    assert {"district", "dem_votes", "rep_votes", "county"} <= set(FIELDS)
    assert FIELDS["dem_votes"].numeric and not FIELDS["county"].numeric


def test_partisan_favor(ctx):
    result = get_metric("Partisan", "Partisan favor").func(ctx)
    assert result["winner"].tolist() == ["D", "R", "D"]
    assert (result["dem_seats"] == 2).all() and (result["rep_seats"] == 1).all()
    assert result["dem_vote_share"].iloc[0] == pytest.approx(160 / 300, abs=1e-4)


@pytest.mark.parametrize("label, key, expected", [
    ("Efficiency gap", "efficiency_gap", -0.1),           # (60 - 90) wasted / 300
    ("Mean-median", "mean_median", (1.6 / 3) - 0.6),      # shares .6 .3 .7
    ("Partisan bias", "partisan_bias", 0.5 - 2 / 3),
])
def test_plan_wide_partisan_scores(ctx, label, key, expected):
    result = get_metric("Partisan", label).func(ctx)
    assert result[key] == pytest.approx(expected, abs=1e-4)
    assert result[f"{key}_favors"] == "Democrats"


def test_declination_is_na_when_one_party_wins_everything():
    df = pd.DataFrame({"district": [1, 2], "dem": [60, 70], "rep": [40, 30]})
    result = get_metric("Partisan", "Declination").func(PlanContext(df, COLUMNS))
    assert math.isnan(result["declination"]) and result["declination_favors"] == "n/a"


def test_county_splits(ctx):
    result = get_metric("County splits", "County splits").func(ctx)
    assert result["n_counties"].tolist() == [1, 1, 1]
    assert (result["counties_split_in_plan"] == 1).all()


def test_county_splits_counts_a_district_with_two_counties():
    df = pd.DataFrame({"district": [1, 1, 2], "county": ["A", "B", "B"]})
    result = get_metric("County splits", "County splits").func(PlanContext(df, COLUMNS))
    assert result.loc[1, "n_counties"] == 2 and result.loc[2, "n_counties"] == 1


@pytest.mark.skipif(metrics.compactness is None, reason="no compactness.py on this branch")
def test_polsby_popper(ctx):
    result = get_metric("Compactness", "Polsby-Popper").func(ctx)
    # 4 pi A / P^2: 2x1 rectangle = 8 pi / 36, square = pi / 4
    assert result.tolist() == pytest.approx([8 * math.pi / 36, 8 * math.pi / 36, math.pi / 4],
                                            abs=1e-4)


@pytest.mark.skipif(metrics.compactness is None, reason="no compactness.py on this branch")
def test_every_compactness_score_is_between_0_and_1(ctx):
    for m in REGISTRY["Compactness"]:
        scores = m.func(ctx)
        assert ((scores > 0) & (scores <= 1)).all(), m.name


def test_all_metrics_together(ctx):
    """what the Calculate button does: every checked metric glued into one table"""
    chosen = [m for group in REGISTRY.values() for m in group]
    table = run_metrics(ctx, chosen, plan_name="toy")
    assert len(table) == 3 and table["plan"].eq("toy").all()
    assert {"winner", "efficiency_gap", "n_counties"} <= set(table.columns)
