"""One row of metrics per plan, ready for DEA.

    from redistricting import plan_metrics
    from redistricting.DEA import dea

    geounits = plan_metrics.build_geounits(shapes, attributes, columns)
    plans = plan_metrics.combine_plans({"plan_a": table_a, "wide": table_b})
    plans = plan_metrics.drop_repeated_plans(plans)
    metrics = plan_metrics.measure(plans, geounits)
    scores = dea.score(metrics, plan_metrics.DIRECTION, "sbm")

The tables follow compactness.py:

- ``plans``: one row per geounit, indexed by geoid, and one column per
  plan that maps each geounit to its district.
- ``geounits``: one row per geounit, indexed by geoid, with a projected
  shape and the ``population``, ``county``, ``dem`` and ``rep`` columns.

The user supplies every input; this module downloads nothing, and works
for any state. ``build_geounits`` joins a shapes file (such as the Census
TIGER/Line voting districts, or VTDs) to a table of population, county
and votes per geounit (such as ALARM's census-2020 data).

Dave's Redistricting App exports a plan two ways: by VTD ("Precinct
Assignment") or by census block (its default). Block plans need each
block's VTD and population, such as from the Census 2020 redistricting
data (PL 94-171) of the state:

    blocks = plan_metrics.blocks_from_pl(pl_geo, pl_counts)
    plans = plan_metrics.combine_plans(tables, blocks=blocks)
    by_block = plan_metrics.block_plans(tables)
    plans = plan_metrics.drop_repeated_plans(plans, blocks, by_block)
    metrics = plan_metrics.measure(plans, geounits, blocks=blocks,
                                   block_plans=by_block)

A block plan can split a VTD between districts. ``measure`` then counts
population, counties and votes block by block: each block of a split VTD
gets its share of the VTD's population and votes, in proportion to its
census population. Compactness still uses whole VTDs, each in the district
with most of its people.
"""

import warnings
from dataclasses import dataclass

import geopandas as gpd
import pandas as pd

from redistricting import compactness, county_split
# full package path: plain "pa_redistricting" only worked if something else had fixed sys.path
from redistricting.pa_redistricting_partisan_metrics.pa_redistricting.partisan_metrics import (
    score_districts)

# Metric name -> "higher" or "lower" is better, in the form dea.score takes.
DIRECTION = {
    "polsby_popper": "higher",
    "max_pop_deviation": "lower",
    "split_counties": "lower",
    "efficiency_gap": "lower",
}

# The county-split metrics in county_split.py, in the same form. Any of them
# can stand in for split_counties; measure() adds the ones asked for.
COUNTY_SPLIT_DIRECTION = {
    "split_counties": "lower",
    "county_split_intersections": "lower",
    "spill_ratio": "lower",
    "county_hhi": "higher",
}

GEOID_COLUMNS = ["GEOID20", "GEOID"]
BLOCK_GEOID_LENGTH = 15

# What build_geounits needs to know about the user's base data files
ATTRIBUTE_ROLES = ["shapes_geoid", "geoid", "population", "county", "dem", "rep"]

# Fields of the Census 2020 redistricting data (PL 94-171), by position:
# the files have no header row. The layout is the same for every state.
# Checked for every block of NM and PA against the Census block assignment
# files: same blocks, same VTDs, and populations that sum to the state's.
PL_GEO_FIELDS = {"sumlev": 2, "logrecno": 7, "geocode": 9, "state": 12,
                 "county": 14, "vtd": 77}
PL_COUNT_FIELDS = {"logrecno": 4, "population": 5}   # P0010001
PL_BLOCK_LEVEL = "750"

# Lower-case names of the columns, besides the geoid, of a long plan table
LONG_COLUMNS = {"plan", "district"}


class SplitVTDWarning(UserWarning):
    """A block plan puts parts of one voting district in different
    districts. ``plan`` names the plan and ``count`` is how many VTDs."""

    def __init__(self, plan: str, count: int):
        super().__init__(
            f"{plan}: {count} voting district(s) are split between "
            f"districts. Population, counties and votes are counted by "
            f"block; compactness gives each to the district with most of "
            f"its people.")
        self.plan = plan
        self.count = count


class RepeatedPlanWarning(UserWarning):
    """Plans draw the same districts. ``kept`` names the plan that stays
    and ``left_out`` the copies."""

    def __init__(self, kept: str, left_out: list[str]):
        super().__init__(
            f"{len(left_out)} plan(s) draw the same districts as {kept} "
            f"and are left out: {', '.join(left_out)}")
        self.kept = kept
        self.left_out = left_out


def build_geounits(shapes: gpd.GeoDataFrame, attributes: pd.DataFrame,
                   columns: dict[str, str | None]) -> gpd.GeoDataFrame:
    """Join geounit shapes to their attributes: the geounits for measure().

    Works for any state. ``shapes`` has one shape per geounit and a CRS.
    ``attributes`` has one row per geounit. ``columns`` says which column
    holds what, by the names in ATTRIBUTE_ROLES:

    - ``shapes_geoid``: the geoid column of ``shapes``
    - ``geoid``, ``population``, ``dem``, ``rep``: columns of ``attributes``
    - ``county``: a column of ``attributes``, or None to take the county
      from the geoid (its first 5 digits: state and county codes)

    Every shape needs a row in ``attributes``; rows with no shape are left
    out. The result is projected to a UTM zone, because compactness needs
    areas and lengths in meters, not degrees.
    """
    missing = [role for role in ATTRIBUTE_ROLES if role not in columns
               or (columns[role] is None and role != "county")]
    if missing:
        raise ValueError(f"Choose a column for: {', '.join(missing)}")
    if shapes.crs is None:
        raise ValueError("The shapes file has no coordinate system, so the "
                         "app cannot measure areas and lengths")

    shapes = _geoid_index(shapes[[columns["shapes_geoid"], shapes.geometry.name]],
                          columns["shapes_geoid"], "shapes file")
    table = _geoid_index(attributes, columns["geoid"], "attribute table")

    no_attributes = shapes.index.difference(table.index)
    if len(no_attributes):
        raise ValueError(
            f"{len(no_attributes)} geounits in the shapes file have no row "
            f"in the attribute table, for example {list(no_attributes[:3])}. "
            f"Check that both files use the same geoids.")

    values = {}
    for role in ["population", "dem", "rep"]:
        numbers = pd.to_numeric(table[columns[role]], errors="coerce")
        if numbers.isna().any():
            raise ValueError(
                f"The {columns[role]} column ({role}) has values that are "
                f"not numbers or are blank")
        values[role] = numbers
    county = (table[columns["county"]] if columns["county"] is not None
              else table.index.to_series().str[:5])

    geounits = gpd.GeoDataFrame(
        {"population": values["population"], "county": county,
         "dem": values["dem"], "rep": values["rep"]}).reindex(shapes.index)
    geounits = geounits.set_geometry(shapes.geometry)
    return geounits.to_crs(geounits.estimate_utm_crs())


def blocks_from_pl(geo: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Each census block's VTD and population, for any state, from the
    Census 2020 redistricting data (PL 94-171).

    ``geo`` is the geographic header file (``xxgeo2020.pl``) and ``counts``
    the first data file (``xx000012020.pl``). Read each as text with only
    the fields this needs, named by PL_GEO_FIELDS and PL_COUNT_FIELDS:

        pd.read_csv(path, sep="|", header=None, dtype=str,
                    encoding="latin-1", usecols=list(PL_GEO_FIELDS.values())
                    ).set_axis(list(PL_GEO_FIELDS), axis=1)

    Returns a blocks table for combine_plans, drop_repeated_plans and
    measure: indexed by block geoid, with ``vtd`` and ``population``.
    """
    blocks = geo[geo["sumlev"] == PL_BLOCK_LEVEL].merge(counts, on="logrecno")
    if blocks.empty:
        raise ValueError("The redistricting data has no census blocks")
    vtd = blocks["state"] + blocks["county"] + blocks["vtd"]
    return _blocks_table(blocks["geocode"], vtd, blocks["population"])


def blocks_from_table(table: pd.DataFrame) -> pd.DataFrame:
    """A blocks table from any table with three columns: the block geoid,
    its VTD geoid and its population, in that order."""
    if table.shape[1] != 3:
        raise ValueError(
            "A blocks table needs three columns: block geoid, VTD geoid and "
            f"population. Found {list(table.columns)}")
    return _blocks_table(*(table[c] for c in table.columns))


def combine_plans(tables: dict[str, pd.DataFrame],
                  blocks: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join plan tables into one plans table, by VTD.

    Each key names its table. A table needs a geoid column (``GEOID20`` or
    ``GEOID``) and comes in one of three shapes:

    - One other column: one plan, named by its key. This is the
      "GEOID20,District" export of Dave's Redistricting App.
    - Many other columns: one plan per column, named by its column.
    - ``Plan`` and ``District`` columns (any case): one row per plan and
      geounit, so one file can hold many plans.

    A table with 15-digit block geoids needs ``blocks``, from
    ``blocks_from_pl`` or ``blocks_from_table``. Each VTD goes to the
    district with most of its people; with no people, most of its blocks;
    then the district that sorts first. A ``SplitVTDWarning`` names each
    plan that puts one VTD in two districts. Pass ``block_plans(tables)``
    to measure to count those plans' people block by block.
    """
    plans = []
    for name, table in tables.items():
        table = _by_geoid(table, name)
        if _assigns_blocks(table):
            if blocks is None:
                raise ValueError(
                    f"{name} assigns census blocks. To read block plans, "
                    f"add the state's census block data to the base data.")
            table = _blocks_to_vtds(table, blocks, name)
        plans.append(table)

    combined = pd.concat(plans, axis=1)
    repeated = combined.columns[combined.columns.duplicated()]
    if len(repeated):
        raise ValueError(f"Plan names used twice: {sorted(set(repeated))}")
    return combined


@dataclass(frozen=True)
class PlanGeography:
    """What plan tables are drawn on, which says what base data they need."""

    state: str     # FIPS code: the first 2 digits of every geoid
    blocks: bool   # True if any table assigns census blocks, not VTDs


def plan_geography(tables: dict[str, pd.DataFrame]) -> PlanGeography:
    """The state and the kind of geounit of plan tables.

    The first rows of each table are enough, so a caller can read only
    those, before it has any base data. Raises ValueError for a table
    that is not a plan, or for plans from more than one state.
    """
    states, blocks = set(), False
    for name, table in tables.items():
        geoids = table[_geoid_column(table, name)].astype(str).str.strip()
        states.update(geoids.str[:2])
        blocks |= bool((geoids.str.len() == BLOCK_GEOID_LENGTH).any())
    if len(states) != 1:
        raise ValueError(
            f"The plans are from more than one state (geoids start with "
            f"{', '.join(sorted(states))}). Open one state's plans at a time.")
    return PlanGeography(states.pop(), blocks)


def block_plans(tables: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """The block plans among ``tables``: one row per census block and one
    column per plan. None if no table assigns blocks."""
    found = [table for table in (_by_geoid(t, name) for name, t in tables.items())
             if _assigns_blocks(table)]
    return pd.concat(found, axis=1) if found else None


def drop_repeated_plans(plans: pd.DataFrame,
                        blocks: pd.DataFrame | None = None,
                        block_plans: pd.DataFrame | None = None
                        ) -> pd.DataFrame:
    """Keep one plan of each set of plans that draw the same districts.

    Plans match when they group the same geounits, whatever numbers they
    give the districts. With ``blocks`` and ``block_plans``, VTDs that a
    block plan splits are compared block by block. The first plan of each set stays, and a
    ``RepeatedPlanWarning`` names the ones left out. Copies would count
    more than once in DEA results, such as how many plans are on the
    frontier.
    """
    # factorize numbers the districts in the order they first appear, so
    # the same districts get the same numbers in every copy.
    units = (plans if block_plans is None
             else _units(plans, blocks, block_plans)[0])
    renumbered = units.sort_index().apply(lambda plan: pd.factorize(plan)[0])
    same = pd.util.hash_pandas_object(renumbered.T, index=False)

    for _, copies in same.groupby(same, sort=False):
        if len(copies) > 1:
            kept, *left_out = copies.index
            warnings.warn(RepeatedPlanWarning(kept, list(left_out)),
                          stacklevel=2)
    return plans.loc[:, ~same.duplicated().to_numpy()]


def measure(plans: pd.DataFrame, geounits: gpd.GeoDataFrame,
            county_metrics: list[str] | None = None,
            blocks: pd.DataFrame | None = None,
            block_plans: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row per plan and one column per metric in DIRECTION.

    Every metric is 0 or more, as DEA needs:

    - ``polsby_popper``: mean over the districts. 1 is a circle.
    - ``max_pop_deviation``: the largest district's distance from the ideal
      population, in percent.
    - ``split_counties``: how many counties have more than one district.
    - ``efficiency_gap``: its absolute value, so it does not say which
      party the plan favors.

    ``county_metrics`` adds more county-split columns from
    COUNTY_SPLIT_DIRECTION, for example ``["spill_ratio", "county_hhi"]``,
    so a caller can choose which one to score with.

    ``blocks`` and ``block_plans`` (from block_plans()) count the people of
    block plans block by block, so a split VTD's people go to the districts
    they are in. Each block of a split VTD gets its share of the VTD's
    population and votes, in proportion to its census population.
    Compactness uses ``plans``: whole VTDs.
    """
    county_metrics = list(county_metrics or [])
    unknown = [m for m in county_metrics if m not in COUNTY_SPLIT_DIRECTION]
    if unknown:
        raise ValueError(f"Unknown county-split metric(s) {unknown}. "
                         f"Choose from {list(COUNTY_SPLIT_DIRECTION)}")
    columns = list(DIRECTION) + [m for m in county_metrics if m not in DIRECTION]

    _check_geoids(plans, geounits)
    plans = plans.reindex(geounits.index)
    unit_plans, units = plans, pd.DataFrame(geounits.drop(columns="geometry"))
    if block_plans is not None:
        if blocks is None:
            raise ValueError("block_plans needs blocks")
        unit_plans, vtd, share = _units(plans, blocks, block_plans)
        counts = geounits.loc[vtd, ["population", "dem", "rep"]].to_numpy()
        units = pd.DataFrame(counts * share.to_numpy()[:, None],
                             index=unit_plans.index,
                             columns=["population", "dem", "rep"])
        units["county"] = geounits.loc[vtd, "county"].to_numpy()

    county = [m for m in columns if m in COUNTY_SPLIT_DIRECTION]
    rows = {
        name: _measure_plan(unit_plans[name], units, county)
        for name in plans.columns
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["polsby_popper"] = compactness.measure_plans(
        plans, geounits, "polsby_popper")
    return table[columns]


def _measure_plan(plan: pd.Series, geounits: pd.DataFrame,
                  county_metrics: list[str]) -> dict:
    population = geounits["population"].groupby(plan).sum()
    ideal = population.sum() / len(population)

    votes = geounits[["dem", "rep"]].groupby(plan).sum()
    partisan = score_districts(votes)

    splits = county_split.score_plan(
        geounits["county"], geounits["population"], plan,
        metrics=county_metrics)

    return {
        "max_pop_deviation": float(
            (population - ideal).abs().max() / ideal * 100),
        "efficiency_gap": abs(partisan["efficiency_gap"]),
        **splits,
    }


def _by_geoid(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per geoid, indexed by geoid, and one column per plan."""
    geoid = _geoid_column(table, name)
    table = table.assign(**{geoid: table[geoid].astype(str).str.strip()})

    others = {c.lower(): c for c in table.columns if c != geoid}
    if set(others) == LONG_COLUMNS:
        plan, district = others["plan"], others["district"]
        if table.duplicated([geoid, plan]).any():
            raise ValueError(
                f"{name}: some plans list a geoid more than once")
        return (table.pivot(index=geoid, columns=plan, values=district)
                .rename_axis(columns=None))

    table = table.set_index(geoid)
    if table.index.duplicated().any():
        raise ValueError(f"{name}: some geoids appear more than once")
    if len(table.columns) == 1:
        table.columns = [name]
    return table


def _blocks_to_vtds(table: pd.DataFrame, blocks: pd.DataFrame,
                    name: str) -> pd.DataFrame:
    """Turn block plans into VTD plans: each VTD gets the district with
    most of its people."""
    unknown = table.index.difference(blocks.index)
    if len(unknown):
        raise ValueError(
            f"{name}: {len(unknown)} geoids are not in the census block "
            f"data, for example {list(unknown[:3])}")
    vtd = blocks["vtd"].reindex(table.index)
    people = blocks["population"].reindex(table.index)

    plans = {}
    for plan in table.columns:
        tally = (pd.DataFrame({"vtd": vtd, "district": table[plan],
                               "people": people})
                 .groupby(["vtd", "district"])["people"]
                 .agg(["sum", "size"]).reset_index())
        split = (tally.groupby("vtd").size() > 1).sum()
        if split:
            warnings.warn(SplitVTDWarning(plan, int(split)), stacklevel=3)
        # Most people, then most blocks, then the district that sorts first
        tally = tally.sort_values(["vtd", "sum", "size", "district"],
                                  ascending=[True, False, False, True])
        plans[plan] = tally.drop_duplicates("vtd").set_index("vtd")["district"]
    return pd.DataFrame(plans)


def _units(plans: pd.DataFrame, blocks: pd.DataFrame,
           block_plans: pd.DataFrame
           ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Plans by counting unit: whole VTDs, except that each VTD a block
    plan splits becomes its blocks.

    Returns the plans by unit, each unit's VTD, and each unit's share of
    its VTD's people: 1 for a whole VTD; for a block, its census
    population over the VTD's (by block count if the VTD has no people).
    """
    blocks = blocks[blocks["vtd"].isin(plans.index)]
    in_vtd = blocks["vtd"]
    names = [p for p in block_plans.columns if p in plans.columns]

    # Each block plan by block. A block the plan leaves out takes its
    # VTD's district.
    by_vtd = pd.DataFrame(plans.loc[in_vtd, names].to_numpy(),
                          index=blocks.index, columns=names)
    by_block = block_plans[names].reindex(blocks.index).fillna(by_vtd)

    split = by_block.groupby(in_vtd).nunique().gt(1).any(axis=1)
    split_vtds = split.index[split]
    in_split = in_vtd[in_vtd.isin(split_vtds)]

    block_rows = pd.DataFrame(plans.loc[in_split].to_numpy(),
                              index=in_split.index, columns=plans.columns)
    block_rows[names] = by_block.loc[in_split.index, names]
    whole = plans.drop(index=split_vtds)
    unit_plans = pd.concat([whole, block_rows])
    unit_vtd = pd.concat([whole.index.to_series(), in_split])

    people = blocks.loc[in_split.index, "population"].astype(float)
    total = people.groupby(in_split).transform("sum")
    count = people.groupby(in_split).transform("size")
    share = (people / total).where(total > 0, 1 / count)
    unit_share = pd.concat([pd.Series(1.0, index=whole.index), share])
    return unit_plans, unit_vtd, unit_share


def _blocks_table(block: pd.Series, vtd: pd.Series,
                  population: pd.Series) -> pd.DataFrame:
    people = pd.to_numeric(population, errors="coerce")
    if people.isna().any():
        raise ValueError("Some census blocks have a population that is not "
                         "a number or is blank")
    table = pd.DataFrame(
        {"vtd": vtd.astype(str).str.strip().to_numpy(),
         "population": people.to_numpy()},
        index=pd.Index(block.astype(str).str.strip(), name="block"))
    if table.index.duplicated().any():
        raise ValueError("Some census blocks appear more than once")
    return table


def _assigns_blocks(table: pd.DataFrame) -> bool:
    return bool((table.index.str.len() == BLOCK_GEOID_LENGTH).all())


def _geoid_index(table: pd.DataFrame, column: str, name: str) -> pd.DataFrame:
    """``table`` indexed by its geoid column, as text with no spaces."""
    if column not in table.columns:
        raise ValueError(f"The {name} has no column {column!r}")
    geoids = table[column].astype(str).str.strip()
    if geoids.duplicated().any():
        raise ValueError(f"Some geoids appear more than once in the {name}, "
                         f"for example {geoids[geoids.duplicated()].iloc[0]!r}")
    return table.set_index(geoids.rename("GEOID")).drop(columns=column)


def _geoid_column(table: pd.DataFrame, name: str) -> str:
    for column in GEOID_COLUMNS:
        if column in table.columns:
            return column
    message = (
        f"{name} is not a plan file. Load a CSV export from Dave's "
        f"Redistricting App, by block or by \"Precinct Assignment\", "
        f"with a {' or '.join(GEOID_COLUMNS)} column and a District column.")

    # pandas reads the first row as the header, so numbers there mean the
    # file has no header: most likely a table of metrics, one row per plan.
    if pd.to_numeric(table.columns, errors="coerce").notna().all():
        message += (" This file has numbers in its first row, so it looks "
                    "like a metrics table. The app measures plans itself "
                    "and cannot read metrics tables.")
    else:
        message += f" Columns found: {list(table.columns)}."
    raise ValueError(message)


def _check_geoids(plans: pd.DataFrame, geounits: gpd.GeoDataFrame) -> None:
    if (plans.index.str.len() == BLOCK_GEOID_LENGTH).any():
        raise ValueError(
            "These plans assign census blocks, but measure() needs voting "
            "districts. Pass blocks to combine_plans to convert them.")

    unknown = plans.index.difference(geounits.index)
    if len(unknown):
        raise ValueError(
            f"{len(unknown)} geoids are not in the base data, "
            f"for example {list(unknown[:3])}")

    unassigned = plans.reindex(geounits.index).isna().sum()
    unassigned = unassigned[unassigned > 0]
    if len(unassigned):
        raise ValueError(
            "Some plans leave voting districts with no district: "
            + ", ".join(f"{name} ({n})" for name, n in unassigned.items()))
