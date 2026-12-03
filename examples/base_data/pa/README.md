# Example base data: Pennsylvania voting districts

The base data for the example plans in `examples/plans/pa_senate`. The DEA
frontier app reads it when you click **Example plans**. For your own plans,
pick files like these with **Base data…**: the app downloads nothing.

| File | What it is | Columns the app uses |
|---|---|---|
| `tl_2020_42_vtd20.zip` | Shapes: the 9,178 Pennsylvania voting districts (VTDs) of the 2020 Census | `GEOID20` |
| `pa_2020_vtd.csv` | Attribute table: population and votes per VTD | `GEOID20`, `pop`, `county`, `ndv` (Democratic votes), `nrv` (Republican votes) |

`ndv` and `nrv` are ALARM's average over the statewide races of 2016–2020.

Both files are copied without changes.

## Sources and licenses

**`tl_2020_42_vtd20.zip`**: U.S. Census Bureau, 2020 TIGER/Line Shapefiles
(PL 94-171 redistricting data),
<https://www2.census.gov/geo/tiger/TIGER2020PL/STATE/42_PENNSYLVANIA/42/>.
A work of the U.S. government, in the public domain.

**`pa_2020_vtd.csv`**: ALARM Project,
[alarm-redist/census-2020](https://github.com/alarm-redist/census-2020),
file `census-vest-2020/pa_2020_vtd.csv`, commit
`243c8a8134ecf8151777a9388c48323e274767e2`. Built from 2020 Census data
and election results from the
[Voting and Election Science Team](https://dataverse.harvard.edu/dataverse/electionscience)
(CC BY 4.0). ALARM licenses this data under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): share it
with credit, and share changed copies under the same license. That license
covers this file only, not the code in this repository.
