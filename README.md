# redistricting

Tools for generating and analyzing electoral redistricting plans.

This repository contains a desktop application and package that helps researchers **evaluate and compare redistricting plans**. Load one or many plans for any U.S. state, pull in that state's 2020 election and demographic data, and the app calculates:

- **Partisan fairness metrics**, many of the same ones reported by [PlanScore](https://planscore.org): efficiency gap, mean-median difference, declination, partisan bias, seats won, competitiveness, responsiveness, and the seats-votes curve
- **Compactness**: Polsby-Popper, Schwartzberg, Reock and convex hull ratio
- **County splits**: split counties, county split pieces, spill ratio and county Herfindahl index (HHI)
- **Population deviation** across districts

It then ranks plans against each other with **Data Envelopment Analysis (DEA)** and shows the **Pareto frontier**: the plans that no other plan (or blend of plans) beats on every metric at once.

---

## Contents

1. [Quick start](#quick-start)
2. [Preparing your plan files](#preparing-your-plan-files)
3. [Getting state voting data (VEST)](#getting-state-voting-data-vest)
4. [Using the app](#using-the-app)
5. [Metrics reference](#metrics-reference)
6. [DEA and the Pareto frontier](#dea-and-the-pareto-frontier)
7. [Example data](#example-data)
8. [Repository layout](#repository-layout)
9. [Using the code without the GUI](#using-the-code-without-the-gui)
10. [Extending the app](#extending-the-app)
11. [Testing](#testing)
12. [Troubleshooting](#troubleshooting)
13. [Data sources and references](#data-sources-and-references)
14. [Authors and license](#authors-and-license)

---

## Quick start

The app is written in Python with a PyQt5 interface. All dependencies are listed in `environment.yml`.

```powershell
# once, from the repo root
conda env create -f environment.yml
conda activate redistricting

# every time
cd redistricting\metrics_gui
python app.py
```

If you created the environment before PyQt was added to it, update it with:

```powershell
conda env update -n redistricting -f environment.yml
```

Requires Python 3.10 or newer. HiGHS (`highspy`, installed by `environment.yml`) is the solver used for the DEA calculations.

---

## Preparing your plan files

A **plan** assigns every precinct (or census block) in a state to a district. The app reads plans as plain text files (`.csv`, `.txt` or `.tsv`), **one file per plan**. The plan is named after its file name.

The minimum each file needs:

| Column | Contents | Notes |
|---|---|---|
| 1 | **GEOID** of the precinct or block | Header name doesn't matter. 11 characters = 2020 voting district/precinct (a *Precinct Assignment File*, PAF); 15 characters = census block (a *Block Assignment File*, BAF) |
| 2 | **District** number | A whole number |

Example (`examples/plans/pa_senate/38th_pa_senate_plan_by_rh.csv`):

```csv
GEOID20,District
42001000010,33
42001000100,33
42001000090,33
```

This is the "Precinct Assignment" export from [Dave's Redistricting App](https://davesredistricting.org), so DRA exports work as they are.

The reader is forgiving:

- Any columns after the district are ignored.
- A file with no header row works.
- A pandas index column in front of the GEOIDs (what `DataFrame.to_csv` writes by default) is detected and skipped.
- Comma, tab, semicolon and pipe separators are all detected.
- GEOIDs that lost their leading zero in Excel (states with FIPS codes 01-09) are repaired.
- Rows with a blank district are treated as unassigned and left out.

A file is rejected (and listed in a message, while the rest still import) if column 1 isn't GEOIDs, it mixes precinct and block GEOIDs, a GEOID appears twice, or a district isn't a whole number. All plans scored together in the DEA frontier must be from the same state.

> **Tip:** To score many plans at once, put one file per plan in a folder and use **Import Folder...**. Files whose names end in `_metrics` are skipped, so the app's own output files can sit in the same folder.

---

## Getting state voting data (VEST)

Plans only say which precinct belongs to which district. To score them, the app joins each plan (by GEOID) to precinct-level votes, population and shapes. You don't need to find these yourself: **Download State Data...** (Ctrl+D) fetches them for any state or DC.

| Source | What you get | Needed for | Key needed? |
|---|---|---|---|
| **VEST** (via the ALARM Project's `census-vest-2020`) | 2020 election results and demographics per voting district | Partisan metrics, competitiveness, responsiveness, seats-votes, population, county splits | No |
| **Shapes** (2020 Census TIGER/Line) | Voting district boundaries | Compactness, DEA frontier | No |
| **Census** (2020 PL 94-171, Census API) | Demographic counts | Optional extra demographics | Yes: set the `CENSUS_API_KEY` environment variable ([free key](https://api.census.gov/data/key_signup.html)) |

Notes:

- Everything is by **2020 voting district**, except **California, Hawaii, Maine and Oregon**, where ALARM only publishes **census block** data. Plans for those four states must be block assignment files (BAFs).
- VEST's `ndv` and `nrv` columns are ALARM's averages of Democratic and Republican votes across the 2016-2020 statewide races. Individual races (for example `pre_20_dem_bid` / `pre_20_rep_tru`) are also available.
- VEST race columns such as `pop_white` are **non-Hispanic**. The Census columns include Hispanics, so the app names them `pop_white_incl_hisp` etc. to keep them apart.
- Downloads are cached in `~/.redistricting_cache` (change it with the `REDISTRICTING_CACHE` environment variable), so each one downloads only once.
- You can also add your own tables with **Add Files...**: any CSV, shapefile, GeoPackage or GeoJSON works as long as it has a findable GEOID column (`GEOID20`, `GEOID`, `precinct_id`, ...).

---

## Using the app

`python app.py` opens the **Redistricting Plans** main window. It has two areas.

### Plans

- **Import Plans...** (Ctrl+O): read one or more plan files.
- **Import Folder...** (Ctrl+Shift+O): read every plan file in a folder.
- Or **drag** files or folders onto the window.

The table lists each plan with its type (PAF/BAF), unit count, number of districts and file. Importing a name that's already loaded asks whether to replace, keep both or skip. Plans stay in memory until the window is closed.

### Precinct data

- **Download State Data...** (Ctrl+D): pick a state and any of Shapes / VEST / Census.
- **Add Files...**: add your own data tables.

### Analyses

Select a plan (or several) and choose:

| Button | What it does |
|---|---|
| **Metrics...** (Ctrl+M, or double-click a plan) | Opens the metrics window for the selected plan, already joined to its state's precinct data. The status bar reports how the join went, e.g. *"PA VEST data: 9,178 of 9,178 precincts matched."* |
| **DEA Frontier** | Measures **every loaded plan**, scores them with DEA, and opens the interactive frontier explorer. Needs shapes. |
| **Seats-Votes Curve** | Plots the seats-votes curves of the selected plans side by side. |

### The Metrics window

1. **Input file**: filled in for you when opened from the main window. You can also open any CSV, shapefile, GeoPackage or GeoJSON (one row per precinct with a district column, or one row per district).
2. **Metrics**: tick what you want. "Compactness (All)" etc. selects a whole group; the arrow expands it so you can pick individual metrics.
3. **Match fields**: shows only the fields your chosen metrics need, guessed from the column names. If a guess is wrong, pick the right column from the dropdown.
4. **Output CSV**: defaults to `<plan>_metrics.csv` next to the input file.
5. **Calculate**: greyed out until everything is filled in; the bottom of the window says what's missing.

**Output** is one row per district. Plan-wide values (efficiency gap, seats, etc.) repeat on every row. Example: `redistricting/metrics_gui/38th_pa_senate_plan_by_rh_metrics.csv`:

```csv
plan,district,dem,rep,dem_share,winner,dem_vote_share,dem_seats,rep_seats,efficiency_gap,efficiency_gap_favors,mean_median,mean_median_favors,declination,declination_favors,partisan_bias,partisan_bias_favors
38th_pa_senate_plan_by_rh,1,89826.4,13919.6,0.8658,D,0.5867,32,18,0.0176,Republicans,0.0051,Republicans,0.065,Republicans,0.02,Republicans
```

The Metrics window can also run on its own: `python main.py`.

---

## Metrics reference

**Sign convention:** for partisan metrics, **positive values favor Republicans and negative values favor Democrats**. Each comes with a `_favors` column that says so in words.

### Partisan (PlanScore-style)

Needs Democratic and Republican **vote counts** (raw counts, not shares).

| Metric | What it measures |
|---|---|
| Partisan favor | Votes, Democratic share and winner per district; Democratic statewide vote share; seats won by each party |
| Efficiency gap | Difference between the parties' "wasted" votes (votes for losing candidates, plus winning votes beyond 50%), as a share of all votes |
| Mean-median | Difference between a party's mean and median district vote share; a skew suggests packing or cracking |
| Declination | Angle-based measure of the asymmetry between the districts each party wins |
| Partisan bias | Share of seats above 50% a party would win if the statewide vote were tied 50-50 |
| Competitive districts | Number of districts where the two-party margin is within 5 percentage points |
| Responsiveness | How much the seat share changes per change in vote share, near a 50-50 vote. 0 = all safe seats |
| Seats-votes | Seats won at statewide Democratic vote shares of 45%, 50% and 55%, by uniform swing; also available as a full curve chart |

### Compactness

Needs shapes. For every measure, **1 is most compact** and values closer to 0 are less compact. A plan's score is the mean over its districts.

| Metric | Compares a district with... |
|---|---|
| Polsby-Popper | A circle with the same perimeter (4π · area / perimeter²) |
| Schwartzberg | A circle with the same area, by perimeter |
| Reock | The smallest circle that encloses it |
| Convex hull ratio | Its convex hull (area / hull area) |

`compactness.py` also provides a **population polygon** measure (share of the population in the district's convex hull that actually lives in the district), used from code.

### County splits

Needs a county column (taken from VEST, or from the first five digits of the GEOID) and, for the last three, population.

| Metric | What it counts |
|---|---|
| County splits | Counties per district, and counties split between 2+ districts |
| Split counties | Number of counties split between 2+ districts |
| County split intersections | Number of district pieces inside split counties |
| Spill ratio | Share of people living outside their county's largest district piece |
| County HHI | How concentrated each county's population is in one district (1 = not split) |

### Population deviation

How far each district's population is from the ideal (equal) district size, in percent. The DEA frontier uses the maximum deviation.

---

## DEA and the Pareto frontier

No single metric says which plan is "best", and metrics trade off: a more compact plan may split more counties. **Data Envelopment Analysis (DEA)** compares plans on all metrics at once without choosing weights in advance.

### How it's applied

- Each plan is a "decision-making unit".
- Metrics where **lower is better** (population deviation, county splits, |efficiency gap|) are DEA *inputs*; metrics where **higher is better** (Polsby-Popper compactness) are *outputs*.
- Each plan is scored against the best possible blend of the other plans. A score of **1 means the plan is on the frontier**: no plan, or mix of plans, beats it on every metric. Scores below 1 show how far a plan is from the frontier.
- Real plans are scored with the **slacks-based measure (SBM)** (Tone, 2001), solved per plan with Pyomo and HiGHS. A radial (BCC) model is also available.

The default metrics used for the frontier (`plan_metrics.DIRECTION`):

| Metric | Better when |
|---|---|
| Polsby-Popper (mean) | higher |
| Max population deviation (%) | lower |
| Split counties | lower |
| Efficiency gap (absolute value) | lower |

### The frontier explorer

Clicking **DEA Frontier** opens an interactive scatter plot:

- Pick any two metrics for the axes. Axes are oriented so that **up and right are always better**.
- **Frontier plans are crimson.** The *n* plans closest to the frontier are blue, with a slider for *n*. Other plans can be shown in light gray.
- A dashed **staircase line** shows the two-metric **Pareto frontier** for the current axes.
- Hover over a plan to see its values. Click it to see its status, its DEA score, its percentile on each metric, the values it would need to reach the frontier, and its **frontier peers** (click a peer to jump to it).
- Choose the county-split measure (split counties, split pieces, spill ratio or HHI); changing it rescores every plan.
- Zoom is kept when you switch metrics.

> **Why is a crimson plan inside the dashed line?** The DEA frontier uses *all* metrics, while the dashed line uses only the two on screen. A plan can earn its place on the frontier with a metric that isn't on the current axes.

Identical plans (files that draw the same districts) are detected and scored once.

The explorer also runs on its own, from the repo root:

```powershell
python -m redistricting.dea_frontier_app_qt               # open plan files
python -m redistricting.dea_frontier_app_qt --csv metrics.csv   # a ready-made metrics table
```

Its **Example plans** button loads the Pennsylvania examples below. For a static view, `redistricting/dea_pcp.py` draws a **parallel coordinates plot** of the DEA results.

---

## Example data

| Path | What it is |
|---|---|
| `examples/plans/pa_senate/` | 50 citizen plans for the 50 Pennsylvania Senate districts, submitted in the 2021 redistricting round (from the CCFD PA citizen plan collection). One `GEOID20,District` file per plan |
| `examples/base_data/pa/` | Base data for those plans: `tl_2020_42_vtd20.zip` (the 9,178 PA voting district shapes) and `pa_2020_vtd.csv` (ALARM/VEST population and votes per VTD) |
| `examples/compactness_score_plans.py` | Scores three made-up plans on a 4 x 4 grid for compactness, showing how the measures differ |
| `redistricting/metrics_gui/38th_pa_senate_plan_by_rh_metrics.csv` | Sample output of the Metrics window for one of the example plans |

To try the whole app: open it, **Import Folder...** → `examples/plans/pa_senate`, **Download State Data...** → Pennsylvania with VEST and Shapes, then click **Metrics...** or **DEA Frontier**.

---

## Repository layout

```
redistricting/                     (repo root)
├── environment.yml                conda environment
├── pyproject.toml                 package metadata
├── examples/                      example plans and base data (see above)
├── docs/plans/                    design notes
├── tests/                         pytest suite
└── redistricting/                 the Python package
    ├── metrics_gui/               the desktop app
    │   ├── app.py                 main window: plan imports, precinct data, analysis buttons
    │   ├── main.py                the Metrics window
    │   ├── metrics.py             every metric and field the Metrics window offers
    │   ├── registry.py            plug-in machinery for metrics and fields
    │   ├── plan_files.py          reads PAFs/BAFs
    │   ├── session.py             in-memory plans
    │   ├── state_data.py          shapes, VEST and Census downloads, cached
    │   ├── reconcile.py           joins a plan to precinct data on GEOID
    │   ├── theme.py               light/dark themes (View > Theme)
    │   └── *.ui / *_ui.py         Qt Designer layouts and their generated code
    ├── compactness.py             compactness measures
    ├── competitiveness.py         competitive districts
    ├── responsiveness.py          responsiveness
    ├── seats_votes.py             seats-votes curve and its chart window
    ├── county_split.py            county-split measures
    ├── pop_deviation.py           population deviation
    ├── plan_metrics.py            one row of metrics per plan, ready for DEA
    ├── dea_frontier_app_qt.py     interactive DEA / Pareto frontier explorer (+ .ui)
    ├── dea_pcp.py                 DEA with a parallel coordinates plot
    ├── DEA/                       DEA models: SBM, radial (bisection), Pyomo helpers
    ├── us_states.py               state names and FIPS codes
    ├── step1-5_*.py               original PA Senate pipeline (fetch, join, map, summarize)
    └── pa_redistricting_partisan_metrics/   PA package: partisan metrics, maps, summaries
```

The `metrics_gui` modules other than the windows (`plan_files`, `session`, `state_data`, `reconcile`) contain no Qt code, so they can be used and tested without the interface.

---

## Using the code without the GUI

Read plans and join data:

```python
from plan_files import read_plan_files
from state_data import load_vest, load_shapes
from reconcile import reconcile

plans, problems = read_plan_files(["examples/plans/pa_senate/"])
vest = load_vest("PA")          # votes + demographics by GEOID
shapes = load_shapes("PA")      # GeoDataFrame of voting districts
table = reconcile(plans[0].assignment, extras={"VEST": vest}).data
```

Score many plans with DEA:

```python
from redistricting import plan_metrics
from redistricting.DEA import dea

geounits = plan_metrics.build_geounits(shapes, attributes, columns)
plans = plan_metrics.combine_plans({"plan_a": table_a, "plan_b": table_b})
plans = plan_metrics.drop_repeated_plans(plans)
metrics = plan_metrics.measure(plans, geounits)
scores = dea.score(metrics, plan_metrics.DIRECTION, "sbm")
```

Each metric module (`competitiveness`, `responsiveness`, `seats_votes`, `county_split`, `compactness`) documents its input table at the top of the file and has a `score_plan(...)` function for a single plan.

---

## Extending the app

### Add a metric to the Metrics window

Everything goes in `redistricting/metrics_gui/metrics.py`; new metrics appear in the window automatically, in file order.

```python
field("population", "Population", ["population", "pop", "totpop", "p0010001"], numeric=True)

@metric("Population", "Population deviation", needs=["population"])
def population_deviation(ctx):
    pop = ctx.sum_by_district("population")["population"]
    return ((pop - pop.mean()) / pop.mean() * 100).round(2).rename("pct_deviation")
```

- The list in `field(...)` is the column names the auto-matcher looks for (case-insensitive).
- `needs` lists the fields the metric uses; add `"geometry"` if it needs shapes. The district is always included.
- `ctx.column("x")` gets the user's column, `ctx.sum_by_district(...)` totals by district, `ctx.district_shapes` has one shape per district.
- Return something indexed by district (one value per district) or a dict (one value for the whole plan).

### Add an analysis button to the main window

Add a button next to **Metrics...** in `main_window.ui`, regenerate the Python layout, and connect it in `app.py` like `open_metrics`. `self.current_plan()` gives the selected plan and `self.analysis_table(plan)` the joined table.

### Edit a layout in Qt Designer

1. Open the `.ui` file in Qt Designer.
2. Change what you like, but **don't rename widgets** (`inputLineEdit`, `metricTree`, `fieldForm`, `runButton`, ...); the code finds them by name.
3. Leave the metric tree and field form empty; the code fills them in.
4. Regenerate: `pyuic5 metrics_dialog.ui -o metrics_dialog_ui.py` (or `main_window.ui -o main_window_ui.py`). Don't edit the generated `_ui.py` files by hand.

### Coding conventions

Don't use `from __future__ import annotations` (deprecated by [PEP 749](https://peps.python.org/pep-0749/)).

---

## Testing

From the repo root, with the environment active:

```powershell
pytest
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "column 1 should be GEOIDs" | The GEOID must be the first column (after an optional index column). Move it, or remove extra leading columns |
| Few or no precincts matched | Make sure the plan and the data are for the same state and the same geography (2020 VTDs vs. blocks) |
| Compactness / DEA Frontier greyed out or asking for shapes | Download **Shapes** for the state, or add a shapefile / GeoPackage / GeoJSON |
| Census download fails | Set `CENSUS_API_KEY`, then restart the terminal and the app. VEST needs no key |
| Plans for CA, HI, ME or OR don't match | These states' data are by census block, so plans must be block assignment files |
| "Can't Score These Plans" | The DEA frontier compares plans from one state at a time |
| Need fresh downloads | Delete `~/.redistricting_cache`, or pass `refresh=True` in code |

---

## Data sources and references

**Data**

- VEST 2020 precinct election results, as compiled by the ALARM Project: <https://github.com/alarm-redist/census-2020>
- U.S. Census Bureau, 2020 TIGER/Line Shapefiles (PL 94-171): <https://www2.census.gov/geo/tiger/TIGER2020PL/>
- U.S. Census Bureau, 2020 Decennial PL 94-171 API: <https://api.census.gov/data/2020/dec/pl>
- Pennsylvania citizen redistricting plans: <https://github.com/ccfdpa/pa-citizen-redistricting-plans-2020>
- PlanScore: <https://planscore.org>

**Methods**

- Gopalan, R., Hachadoorian, L., Kimbrough, S., Murphy, F., and Villere, J. (2026). Finding Pareto Dominant Redistricting Plans Using DEA: A Comparison With Ranking by Human Judges. *American Politics Research*, 54(6), 686-703.
- Tone, K. (2001). A slacks-based measure of efficiency in data envelopment analysis. *European Journal of Operational Research*, 130(3), 498-509.
- Tufte, E. R. (1973). The Relationship between Seats and Votes in Two-Party Systems. *American Political Science Review*, 67(2), 540-554.
- Gelman, A. and King, G. (1994). A Unified Method of Evaluating Electoral Systems and Redistricting Plans. *American Journal of Political Science*, 38(2), 514-554.
- Wachspress, J. and Adler, W. T. (2021). *Split Decisions: Guidance for Measuring Locality Preservation in District Maps*. Center for Democracy & Technology.

---

## Authors and license

Lee Hachadoorian, Jason Bandjough, Katherine Chu, Harrison Dandridge, Charlie Dawson, Leith Kusmider, Ben Polinsky and Maximilian Waechter.

Released under the MIT License (see `LICENSE`). Project home: <https://github.com/leehach/redistricting>
