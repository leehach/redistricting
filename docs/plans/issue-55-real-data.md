# Plan: real plans in the Qt DEA explorer (issue #55)

Started 2026-11-12. Owner: Ben. POC branch: `bdp/qt-real-data-poc`, made
from `qt-frontier-explorer` (Charlie's Qt app).

## Goal

In the Qt app, a user loads real plans: one file per plan, a folder of
files, or one file with many plans. The app measures each plan, scores
the plans with SBM DEA, and shows the frontier.

## Shape

We follow R `redist`, which keeps the map apart from the plans. We use
the tables that `compactness.py` already uses:

- `geounits`: one row per voting district (VTD), indexed by geoid, with
  a projected shape, `population`, `county`, `dem` and `rep`.
- `plans`: one row per geounit, indexed by geoid, and one column per
  plan. Each cell is a district.

Every kind of upload becomes one `plans` table, so the rest of the code
has one input shape.

## Decisions (2026-11-12)

- **Geounits are VTDs.** Dave's Redistricting App (DRA) has two CSV
  exports, both `GEOID20,District`. The default one assigns census blocks
  (15-digit geoids). "Precinct Assignment" assigns VTDs (11 digits). The
  app reads both. ~~It maps blocks to VTDs with the Census block assignment
  file (BAF).~~ Replaced on 2026-12-03: it uses the Census PL 94-171 data,
  which also has each block's population (see below).
- ~~**Base data comes from TIGER/Line (shapes) and ALARM (population,
  county, votes).**~~ Replaced on 2026-12-03, see below.
- **Metrics for the POC:** mean Polsby-Popper (higher), max population
  deviation in percent (lower), split counties (lower), and the absolute
  efficiency gap (lower). All are above 0 on the 50 citizen plans, as SBM
  needs.
- **DEA is SBM through `dea.score`.** The app no longer uses its own
  radial engine for real plans.

## Open

- **Peers and targets panel.** Charlie's side panel shows "frontier
  peers" and "frontier targets" from his own radial DEA. `dea.score` gives
  only scores, so the POC hides them for real plans. Choose: drop them, or
  add peers and targets to our SBM code as a later phase.
- **A value of 0.** SBM needs every value above 0. A plan with 0 split
  counties or a 0 efficiency gap would fail. We need a rule (for example,
  a small offset).
- **Speed.** Measuring 50 plans took about 74 s, and 99% of that was
  merging shapes for Polsby-Popper. Polsby-Popper now uses shared
  boundary lengths instead (see `compactness.py`), so the whole load of
  51 plans takes about 3.4 s.

## Decisions (2026-12-03, PR #58)

- **The app downloads nothing, and works for any state.** The user
  provides the base data: a shapes file with each VTD's GEOID, and a CSV
  with population, county and votes per VTD. A dialog asks which column is
  which and guesses from common names. Block plans also need the state's
  Census block data (see below). `plan_metrics.build_geounits` and
  `blocks_from_pl` replace the PA downloads.
- **Example base data ships in the repo** (`examples/base_data/pa`): the
  Census TIGER/Line PA VTD file and ALARM's PA census-2020 file, both
  unchanged. They give the same metrics as the old downloads, to the bit.

- **The app loads plans only, not metrics tables.** A metrics table has
  no names or directions for its columns.
- **Block plans are counted block by block.** Block plans need each
  block's VTD and population: the state's Census 2020 redistricting data
  (PL 94-171) zip, or a CSV of block, VTD and population. Where a block
  plan splits a VTD, population, county splits and votes are counted by
  block; each block gets its share of the VTD's population and votes in
  proportion to its census population. Repeated-map checks compare split
  VTDs by block too. On the NM 118th Congress plan, the old whole-VTD rule
  gave a 0.7539% deviation; block counting gives 0.0012%, the same as a
  count straight from the PL file. NM and PA match that count exactly.
- **Votes in split VTDs are an estimate**, because votes exist only per
  VTD. The exact range of the efficiency gap over every possible split of
  those votes (linear programs, checked with 5,000 random splits):

  | Plan | Split VTDs | Possible \|gap\| | App |
  |---|---|---|---|
  | NM 118th Congress | 13 | 0.342798 exactly: Democrats win all 3 districts whatever the split, and the gap then depends only on statewide totals | 0.342798 |
  | NM BAF 2020 CD | 19 | 0.048732 to 0.054469 | 0.051572 |
  | PA BAF 2020 SLDU | 14 | 0.021537 to 0.021713 | 0.021544 |

- **Compactness of block plans still uses whole VTDs**, each in the
  district with most of its people. On the NM 118th Congress plan this
  gives 0.2821, against 0.2894 from block shapes; plans without split
  VTDs match to 4 decimals.
- **Long tables.** One file with `GEOID20`, `Plan` and `District`
  columns can hold many plans.
- **Repeated maps are left out.** 14 of the 50 citizen plans repeat
  another plan's districts (one map 10 times, two maps twice), sometimes
  under other district numbers. The app keeps the first of each and
  tells the user, so frontier counts are counts of distinct maps.
- **The chart legend sits below the chart.** Inside it, it hid the worst
  plans, which land in the lower-left corner.
- **Plans first, then only the base data they need.** See "User story
  and flow" below. This replaces a start window that asked for base data
  before any plans.
- **Selected plan under the chart, overview in the side panel.** A strip
  under the legend names the clicked plan, its status and score. The side
  panel shows counts and each metric's range until a plan is clicked.

## User story and flow (2026-12-03, PR #58)

> As an analyst with a folder of plans exported from Dave's
> Redistricting App, I open my plans, and the app tells me exactly which
> other files it needs for my state and why. I choose those files once.
> After that, opening plans goes straight to the frontier.

```mermaid
flowchart TD
    A[Start: Open plans… / drop files or a folder / Example plans] --> B[Read the first rows of each plan]
    B --> C[State from the geoids; block or VTD plans]
    C --> D{Saved base data for this state, files still there?}
    D -- yes --> F[Read, measure, score → frontier window]
    D -- no --> E[Base data dialog: only the files these plans need]
    E --> F
    F -- load works --> G[Save the base data for the state]
    F -- load fails --> H[Error, with Choose other base data…]
    H --> E
```

- **The plans say what they need.** The first 2 digits of a geoid are
  the state, and 15-digit geoids are blocks. `plan_metrics.plan_geography`
  reads this from the first rows, so the app asks before the slow load.
- **The dialog names each file for the state**, such as
  `tl_2020_42_vtd20.zip`, and says what it is for. The block file shows
  only for block plans. For Pennsylvania it offers the example files.
- **Columns fold away** when the app can guess them from their names. If
  a guess fails, the list opens and that column starts blank, so the app
  never quietly uses the wrong column.
- **Base data is saved per state** (QSettings), only after a load works.
  The example plans do not save theirs, so they never replace a user's
  own Pennsylvania choice.
- **Wrong state is caught early.** `BaseData.read` checks that the base
  data geoids are for the plans' state, and says which state they are for.
- **Buttons, menu and toolbar:** the start window has Open plans…, Open
  plan folder… and Example plans buttons; the frontier window's toolbar has
  the same three. File has these plus Change base data…, which measures
  the shown plans again. Open plans… is Cmd+O.
- **Later:** each file in the dialog gets a Download button. The app still
  downloads nothing today.

## Phases (one PR each)

0. Charlie's Qt PR merges into `dev`.
1. `plan_metrics.combine_plans` and checks, with tests (no downloads).
2. `plan_metrics.measure` and `load_pa_geounits`, with tests and an
   `examples/` script.
3. The Qt app uses `dea.score(..., "sbm")`. Remove `run_dea` and its
   scipy code, and settle the peers and targets panel.
4. The Qt load screen: files or a folder, a progress display, clear
   errors, and later a choice of metrics and directions.
5. Done in PR #58: DRA block files, long tables, and fast
   Polsby-Popper. Later: more metrics.
