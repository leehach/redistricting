"""
Tests for the county-split options in plan_metrics.py.

Run from the top folder of the project:

    python -m pytest tests/test_plan_metrics.py -v

These use the four hand-made geounits in conftest.py, so they need no
download.
"""

import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from redistricting import plan_metrics
from redistricting.plan_metrics import COUNTY_SPLIT_DIRECTION, DIRECTION


@pytest.fixture
def plan(plans):
    """District 2 takes 50 people from county B."""
    return plans["p1"]


def test_county_split_direction_matches_county_split_module():
    from redistricting import county_split
    assert list(COUNTY_SPLIT_DIRECTION) == list(county_split.METRICS)
    assert COUNTY_SPLIT_DIRECTION["county_hhi"] == "higher"
    assert DIRECTION["split_counties"] == COUNTY_SPLIT_DIRECTION["split_counties"]


def test_measure_plan_returns_requested_county_metrics(geounits, plan):
    row = plan_metrics._measure_plan(plan, geounits, list(COUNTY_SPLIT_DIRECTION))
    # county B (200 people) is split 150 / 50; county A is whole
    assert row["split_counties"] == 1
    assert row["county_split_intersections"] == 2
    # 50 of 400 people live outside their county's largest piece
    assert row["spill_ratio"] == pytest.approx(50 / 400)
    # A scores 1, B scores 0.75^2 + 0.25^2 = 0.625; weighted by 200 each
    assert row["county_hhi"] == pytest.approx((1 + 0.625) / 2)


def test_measure_plan_default_is_split_counties_only(geounits, plan):
    row = plan_metrics._measure_plan(plan, geounits, ["split_counties"])
    assert set(row) == {"max_pop_deviation", "efficiency_gap", "split_counties"}


def test_measure_rejects_unknown_county_metric():
    with pytest.raises(ValueError, match="Unknown county-split metric"):
        plan_metrics.measure(pd.DataFrame(), gpd.GeoDataFrame(), ["bogus"])


def test_measure_default_columns_are_direction(geounits, plans):
    table = plan_metrics.measure(plans, geounits)
    assert list(table.columns) == list(DIRECTION)
    assert list(table.index) == list(plans.columns)


def test_measure_adds_county_metrics_after_direction(geounits, plans):
    table = plan_metrics.measure(plans, geounits, list(COUNTY_SPLIT_DIRECTION))
    # split_counties is in DIRECTION already, so it is not added twice
    assert list(table.columns) == list(DIRECTION) + [
        "county_split_intersections", "spill_ratio", "county_hhi"]


def test_measure_county_values_per_plan(geounits, plans):
    table = plan_metrics.measure(plans, geounits, list(COUNTY_SPLIT_DIRECTION))
    # p1: only county B is split, 150 / 50
    assert table.loc["p1", "split_counties"] == 1
    assert table.loc["p1", "spill_ratio"] == pytest.approx(50 / 400)
    # p3: A is split 100 / 100 and B 150 / 50, so 100 + 50 people spill.
    # HHI: A scores 0.5^2 + 0.5^2 = 0.5, B scores 0.625.
    assert table.loc["p3", "split_counties"] == 2
    assert table.loc["p3", "county_split_intersections"] == 4
    assert table.loc["p3", "spill_ratio"] == pytest.approx(150 / 400)
    assert table.loc["p3", "county_hhi"] == pytest.approx((0.5 + 0.625) / 2)


def test_combine_plans_names_the_file_to_export():
    table = pd.DataFrame({"VTD": ["42001000001"], "District": ["1"]})
    with pytest.raises(ValueError, match="Precinct Assignment") as error:
        plan_metrics.combine_plans({"plan_a": table})
    assert "Columns found: ['VTD', 'District']" in str(error.value)


def test_combine_plans_spots_a_metrics_table():
    # A headerless metrics file, read as the app reads it: the first row
    # of numbers becomes the header.
    table = pd.DataFrame([["0.16", "0.72"]], columns=["0.17", "529924.1"])
    with pytest.raises(ValueError, match="looks like a metrics table"):
        plan_metrics.combine_plans({"Plans1_g": table})


# Three 15-digit census blocks in each of the conftest geounits g1 to g4,
# each with a third of its geounit's people (100, 100, 150, 50).
BLOCKS = [f"4200100000000{i:02d}" for i in range(12)]
BLOCK_TABLE = plan_metrics.blocks_from_table(pd.DataFrame({
    "block": BLOCKS,
    "vtd": [g for g in ["g1", "g2", "g3", "g4"] for _ in range(3)],
    "population": [n for n in [100, 100, 150, 50] for _ in range(3)],
}))

# Block plan p1: the same as the conftest p1 (1, 1, 2, 1), except one
# block of g3 is in district 1, so g3 is split 2 / 1.
BLOCK_P1 = pd.DataFrame({
    "GEOID20": BLOCKS,
    "District": ["1"] * 6 + ["2", "2", "1"] + ["1"] * 3,
})


def test_combine_plans_turns_blocks_into_vtds_by_majority():
    with pytest.warns(plan_metrics.SplitVTDWarning, match="p1: 1 voting"):
        plans = plan_metrics.combine_plans(
            {"p1": BLOCK_P1}, blocks=BLOCK_TABLE)

    assert plans["p1"].to_dict() == {
        "g1": "1", "g2": "1", "g3": "2", "g4": "1"}


def test_combine_plans_mixes_block_and_vtd_tables(plans):
    vtd_p2 = plans["p2"].astype(str).rename("District").rename_axis(
        "GEOID20").reset_index()
    with pytest.warns(plan_metrics.SplitVTDWarning):
        combined = plan_metrics.combine_plans(
            {"p1": BLOCK_P1, "p2": vtd_p2}, blocks=BLOCK_TABLE)

    assert list(combined.columns) == ["p1", "p2"]
    assert combined.loc["g2"].tolist() == ["1", "2"]


def test_combine_plans_needs_blocks_for_block_plans():
    with pytest.raises(ValueError, match="assigns census blocks"):
        plan_metrics.combine_plans({"p1": BLOCK_P1})


def test_combine_plans_rejects_unknown_blocks():
    other = BLOCK_P1.assign(GEOID20="4209900000000" + BLOCK_P1.index.astype(
        str).str.zfill(2))
    with pytest.raises(ValueError, match="12 geoids are not in the census block data"):
        plan_metrics.combine_plans({"p1": other}, blocks=BLOCK_TABLE)


def test_combine_plans_reads_a_long_table(plans):
    long = (plans[["p1", "p2"]].astype(str)
            .rename_axis("GEOID20").reset_index()
            .melt(id_vars="GEOID20", var_name="Plan", value_name="District"))

    combined = plan_metrics.combine_plans({"many_plans": long})

    assert list(combined.columns) == ["p1", "p2"]
    assert combined.loc[plans.index].equals(plans[["p1", "p2"]].astype(str))


def test_combine_plans_long_table_with_a_repeated_geoid_raises():
    long = pd.DataFrame({"GEOID20": ["g1", "g1"], "plan": ["p1", "p1"],
                         "district": ["1", "2"]})
    with pytest.raises(ValueError, match="list a geoid more than once"):
        plan_metrics.combine_plans({"many_plans": long})


def test_drop_repeated_plans_keeps_the_first_of_each_map(plans):
    # p1 again with the district numbers swapped, and p3 exactly again
    copies = plans.assign(p1_renumbered=plans["p1"].map({1: 2, 2: 1}),
                          p3_again=plans["p3"])

    with pytest.warns(plan_metrics.RepeatedPlanWarning) as caught:
        kept = plan_metrics.drop_repeated_plans(copies)

    assert list(kept.columns) == ["p1", "p2", "p3", "p4", "p5"]
    assert sorted(str(w.message) for w in caught) == [
        "1 plan(s) draw the same districts as p1 and are left out: "
        "p1_renumbered",
        "1 plan(s) draw the same districts as p3 and are left out: p3_again",
    ]


def test_drop_repeated_plans_without_copies_changes_nothing(plans):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kept = plan_metrics.drop_repeated_plans(plans)
    assert kept.equals(plans)


def test_example_plans_load_as_39_distinct_maps():
    # examples/plans/pa_senate/README.md promises this; no download needed
    folder = Path(__file__).parents[1] / "examples" / "plans" / "pa_senate"
    tables = {path.stem: pd.read_csv(path, dtype=str)
              for path in sorted(folder.glob("*.csv"))}

    plans = plan_metrics.combine_plans(tables)
    with pytest.warns(plan_metrics.RepeatedPlanWarning) as caught:
        kept = plan_metrics.drop_repeated_plans(plans)

    assert plans.shape == (9178, 50)
    assert kept.shape == (9178, 39)
    assert sorted(len(w.message.left_out) for w in caught) == [1, 1, 9]


# ---- base data from the user's files ---------------------------------------
COLUMNS = {"shapes_geoid": "GEOID20", "geoid": "GEOID20", "population": "pop",
           "county": "county", "dem": "ndv", "rep": "nrv"}


def user_files(geounits):
    """The conftest geounits split the way users have them: shapes in
    degrees, and a table of text, as read from a CSV."""
    shapes = geounits[["geometry"]].to_crs("EPSG:4269").rename_axis(
        "GEOID20").reset_index()
    table = (geounits.drop(columns="geometry")
             .rename(columns={"population": "pop", "dem": "ndv", "rep": "nrv"})
             .rename_axis("GEOID20").reset_index().astype(str))
    return shapes, table


def test_build_geounits_joins_shapes_and_table(geounits):
    shapes, table = user_files(geounits)
    built = plan_metrics.build_geounits(shapes, table.iloc[::-1], COLUMNS)

    assert list(built.index) == list(geounits.index)
    assert built["population"].tolist() == [100, 100, 150, 50]
    assert built["county"].tolist() == ["A", "A", "B", "B"]
    # Projected again from degrees: the four squares keep equal areas
    assert built.crs.is_projected
    assert built.area.tolist() == pytest.approx([built.area.iloc[0]] * 4)


def test_build_geounits_county_from_geoid(geounits):
    shapes, table = user_files(geounits)
    shapes["GEOID20"] = table["GEOID20"] = [
        "42001000010", "42001000020", "42003000010", "42003000020"]
    built = plan_metrics.build_geounits(shapes, table,
                                        {**COLUMNS, "county": None})
    assert built["county"].tolist() == ["42001", "42001", "42003", "42003"]


def test_build_geounits_names_shapes_with_no_attributes(geounits):
    shapes, table = user_files(geounits)
    with pytest.raises(ValueError, match="1 geounits in the shapes file"):
        plan_metrics.build_geounits(shapes, table.iloc[1:], COLUMNS)


def test_build_geounits_rejects_text_votes(geounits):
    shapes, table = user_files(geounits)
    table.loc[0, "ndv"] = "n/a"
    with pytest.raises(ValueError, match="ndv column"):
        plan_metrics.build_geounits(shapes, table, COLUMNS)


def test_build_geounits_needs_a_crs(geounits):
    shapes, table = user_files(geounits)
    with pytest.raises(ValueError, match="no coordinate system"):
        plan_metrics.build_geounits(shapes.set_crs(None, allow_override=True),
                                    table, COLUMNS)


def test_combine_plans_gives_a_split_vtd_to_the_district_with_most_people():
    # g3's blocks: 2 blocks in district 2, 1 block in district 1, but the
    # one block has most of the people.
    blocks = BLOCK_TABLE.copy()
    blocks.loc[BLOCKS[6:9], "population"] = [10, 10, 130]
    with pytest.warns(plan_metrics.SplitVTDWarning):
        plans = plan_metrics.combine_plans({"p1": BLOCK_P1}, blocks=blocks)
    assert plans.loc["g3", "p1"] == "1"


def test_measure_counts_split_vtds_block_by_block(geounits):
    # BLOCK_P1 puts one block of g3 (50 of its 150 people) in district 1:
    # district 1 has 100 + 100 + 50 + 50 = 300, district 2 has 100.
    with pytest.warns(plan_metrics.SplitVTDWarning):
        plans = plan_metrics.combine_plans({"p1": BLOCK_P1}, blocks=BLOCK_TABLE)
    by_block = plan_metrics.block_plans({"p1": BLOCK_P1})

    whole = plan_metrics.measure(plans, geounits)
    exact = plan_metrics.measure(plans, geounits, blocks=BLOCK_TABLE,
                                 block_plans=by_block)

    # Whole VTDs: all of g3 in district 2, so 250 / 150
    assert whole.loc["p1", "max_pop_deviation"] == pytest.approx(25)
    assert exact.loc["p1", "max_pop_deviation"] == pytest.approx(50)
    # County B (g3, g4) is split either way; county A is not.
    assert exact.loc["p1", "split_counties"] == 1
    # Compactness still uses whole VTDs
    assert exact.loc["p1", "polsby_popper"] == whole.loc["p1", "polsby_popper"]


def test_measure_shares_votes_by_population(geounits):
    with pytest.warns(plan_metrics.SplitVTDWarning):
        plans = plan_metrics.combine_plans({"p1": BLOCK_P1}, blocks=BLOCK_TABLE)
    by_block = plan_metrics.block_plans({"p1": BLOCK_P1})
    exact = plan_metrics.measure(plans, geounits, blocks=BLOCK_TABLE,
                                 block_plans=by_block)

    # District 1: g1 + g2 + g4 + a third of g3; district 2: two thirds of g3
    dem = {"1": 60 + 40 + 20 + 70 / 3, "2": 70 * 2 / 3}
    rep = {"1": 40 + 60 + 30 + 80 / 3, "2": 80 * 2 / 3}
    votes = pd.DataFrame({"dem": dem, "rep": rep})
    expected = abs(plan_metrics.score_districts(votes)["efficiency_gap"])
    assert exact.loc["p1", "efficiency_gap"] == pytest.approx(expected)


def test_measure_counts_whole_vtds_of_vtd_plans_unchanged(geounits, plans):
    vtd_p2 = plans["p2"].astype(str).rename("District").rename_axis(
        "GEOID20").reset_index()
    tables = {"p1": BLOCK_P1, "p2": vtd_p2}
    with pytest.warns(plan_metrics.SplitVTDWarning):
        combined = plan_metrics.combine_plans(tables, blocks=BLOCK_TABLE)
    exact = plan_metrics.measure(combined, geounits, blocks=BLOCK_TABLE,
                                 block_plans=plan_metrics.block_plans(tables))
    alone = plan_metrics.measure(combined[["p2"]], geounits)
    pd.testing.assert_series_equal(exact.loc["p2"], alone.loc["p2"])


def test_repeated_plans_compare_split_vtds_by_block(plans):
    # Same districts as BLOCK_P1 by whole VTD, but not block by block
    vtd_p1 = pd.DataFrame({"GEOID20": ["g1", "g2", "g3", "g4"],
                           "District": ["1", "1", "2", "1"]})
    tables = {"blocks": BLOCK_P1, "vtds": vtd_p1}
    with pytest.warns(plan_metrics.SplitVTDWarning):
        combined = plan_metrics.combine_plans(tables, blocks=BLOCK_TABLE)
    by_block = plan_metrics.block_plans(tables)

    with pytest.warns(plan_metrics.RepeatedPlanWarning):
        assert list(plan_metrics.drop_repeated_plans(combined).columns) \
            == ["blocks"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kept = plan_metrics.drop_repeated_plans(combined, BLOCK_TABLE, by_block)
    assert list(kept.columns) == ["blocks", "vtds"]


def test_block_plans_keeps_only_block_tables():
    vtd = pd.DataFrame({"GEOID20": ["g1"], "District": ["1"]})
    by_block = plan_metrics.block_plans({"b": BLOCK_P1, "v": vtd})
    assert list(by_block.columns) == ["b"]
    assert plan_metrics.block_plans({"v": vtd}) is None


# A tiny PL 94-171 file pair, as read with PL_GEO_FIELDS and
# PL_COUNT_FIELDS: a state row and two blocks of VTD 000310.
PL_GEO = pd.DataFrame({
    "sumlev": ["040", "750", "750"], "logrecno": ["1", "2", "3"],
    "geocode": ["42", "420010301011000", "420010301011001"],
    "state": ["42", "42", "42"], "county": ["", "001", "001"],
    "vtd": ["", "000310", "000310"]})
PL_COUNTS = pd.DataFrame({"logrecno": ["1", "2", "3"],
                          "population": ["30", "10", "20"]})


def test_blocks_from_pl():
    blocks = plan_metrics.blocks_from_pl(PL_GEO, PL_COUNTS)
    assert blocks.to_dict("index") == {
        "420010301011000": {"vtd": "42001000310", "population": 10},
        "420010301011001": {"vtd": "42001000310", "population": 20}}


def test_blocks_from_pl_without_blocks_raises():
    with pytest.raises(ValueError, match="no census blocks"):
        plan_metrics.blocks_from_pl(PL_GEO.iloc[:1], PL_COUNTS)


def test_blocks_from_table_needs_three_columns():
    with pytest.raises(ValueError, match="three columns"):
        plan_metrics.blocks_from_table(pd.DataFrame({"a": [1], "b": [2]}))


def test_blocks_from_table_rejects_bad_population():
    with pytest.raises(ValueError, match="not a number"):
        plan_metrics.blocks_from_table(pd.DataFrame(
            {"b": ["420010301011000"], "v": ["42001000310"], "p": ["x"]}))


def test_plan_geography_reads_state_and_blocks():
    vtds = pd.DataFrame({"GEOID20": ["42001000010"], "District": ["1"]})
    blocks = pd.DataFrame({"GEOID20": ["420010301011000"], "District": ["1"]})
    assert plan_metrics.plan_geography({"a": vtds}) == \
        plan_metrics.PlanGeography("42", blocks=False)
    assert plan_metrics.plan_geography({"a": vtds, "b": blocks}).blocks


def test_plan_geography_rejects_plans_from_two_states():
    pa = pd.DataFrame({"GEOID20": ["42001000010"], "District": ["1"]})
    oh = pd.DataFrame({"GEOID20": ["39001000010"], "District": ["1"]})
    with pytest.raises(ValueError, match="more than one state"):
        plan_metrics.plan_geography({"pa": pa, "oh": oh})
