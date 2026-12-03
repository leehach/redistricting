# Example plans: Pennsylvania Senate

All 50 citizen plans for the 50 Pennsylvania Senate districts that were
submitted in the 2021 redistricting round. Each file is one plan in the
"Precinct Assignment" form that Dave's Redistricting App exports: a
`GEOID20,District` CSV with one row per 2020 voting district (VTD).

## Try them in the DEA frontier app

Run the app from the repo root:

    micromamba run -n redistricting python -m redistricting.dea_frontier_app_qt

Click **Example plans** at the top. The app reads these plans and their
base data from `examples/base_data/pa`, measures each plan, scores the
plans with DEA, and shows the frontier. It downloads nothing.

What to expect:

- **39 plans, 10 on the DEA frontier.** 11 files draw the same districts
  as another file (one map is in 10 files), so the app scores each map
  once and lists the copies it left out.
- **An outlier:** `bucks_co._senate_districts_communities_of_interest_…`
  has a 16% population deviation.

## Source and license

Copied without changes from
[ccfdpa/pa-citizen-redistricting-plans-2020](https://github.com/ccfdpa/pa-citizen-redistricting-plans-2020),
folder `pa-senate`, commit `61782e13d7c80ab28ee6702a0002335d8b1dca6a`.
That repository's README gives the source of each plan. It is under the
MIT License:

```
MIT License

Copyright (c) 2024 anyadougherty

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
