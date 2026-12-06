# Energy Dispatch and Unit-Commitment Optimization

A 24-hour economic dispatch (LP) and unit-commitment (MILP) model for a **stylized, invented** 8-unit power system, built in Python with Pyomo and the HiGHS solver. It answers the questions a power operator asks each day: which plants should run, how much should each produce, and what does one more megawatt cost?

> **Everything about the fleet is an assumption.** The units, heat rates, costs, load shape and wind profile are illustrative numbers I chose, not data from real plants. See the assumptions table below.

## What it does

1. **Economic dispatch (Phase 1):** minimize fuel and variable cost so that generation equals demand each hour. Checks that the result follows merit order and computes the system marginal price by re-solving with +1 MW of demand.
2. **Unit commitment (Phase 2):** adds on/off decisions with minimum output, start-up and no-load costs, minimum up/down times, ramp limits and a 10% reserve requirement. Every constraint is re-verified in code on the solved schedule.
3. **Sensitivity analysis (Phase 3):** gas price sweep from $2 to $10/MMBtu, a break-even check, a 2x wind scenario and a 15% reserve scenario.
4. **Real forecast errors:** commits the units on the hold-out forecasts from my load forecasting project and measures what each forecaster's misses cost.
5. **Network:** a two-bus version of economic dispatch with a transmission limit, showing congestion and locational prices.
6. **Rolling horizon:** a week of scheduling with carry-over between windows, compared with perfect foresight and with solving one day at a time.

## Repo layout

| Path | Contents |
|---|---|
| `data/` | `fleet.csv`, `load_24h.csv`, `wind_24h.csv`, `bus_map.csv`, plus `forecast_errors.csv` and `load_7day.csv` built from my load forecasting project |
| `src/data.py` | Reads the CSVs, computes marginal costs and break-even gas prices |
| `src/model.py` | Pyomo models for dispatch and unit commitment, solver wrapper |
| `src/analysis.py` | Constraint verification, marginal prices, sensitivity analysis, charts |
| `src/network.py` | Two-bus economic dispatch, locational prices, congestion sweep |
| `src/rolling.py` | Multi-day unit commitment with carry-over between windows |
| `src/forecast_errors.py` | Cost of real forecast errors in the unit-commitment schedule |
| `src/hello_world.py` | Two-generator solver check |
| `tests/test_model.py` | pytest suite |
| `tests/test_extensions.py` | Tests for the network, rolling horizon and forecast-error code |
| `run_all.py` | One command that reproduces every result and chart |
| `prepare_data.py` | Builds the two derived data files from my load forecasting project |
| `notebooks/demo.ipynb` | Walkthrough |
| `docs/` | Charts and tables written by `run_all.py` |

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.hello_world      # solver check: expect cheap=80 MW, expensive=20 MW, cost $2,600
pytest                         # tests
python run_all.py              # reproduces all results and charts into docs/
python prepare_data.py --forecasting <path to forecasting folder>   # only to rebuild forecast_errors.csv and load_7day.csv
```

## Problem and formulation

**Sets:** units `g` (CCGT1, CCGT2, ST1, GT1, GT2, OIL1) and hours `t = 0..23`. Nuclear is a constant 500 MW at $8/MWh and sits outside the decision variables. Wind is a variable with availability `A[t]`, zero marginal cost, and may be curtailed.

**Marginal cost.** Gas units: `mc[g] = heat_rate[g] * gas_price + VOM[g]`. Oil peaker: fixed $190/MWh.

**Economic dispatch (LP).** Variables `p[g,t]` in `[0, Pmax[g]]` and `pw[t]` in `[0, A[t]]`.

```
minimize   sum over g,t of mc[g] * p[g,t]                 (+ constant nuclear cost)
subject to sum over g of p[g,t] + pw[t] + 500 = D[t]       for each hour t
```

**Unit commitment (MILP).** Adds binaries `u[g,t]` (on), `v[g,t]` (start-up), `w[g,t]` (shut-down).

```
minimize   sum over g,t of ( mc[g]*p[g,t] + noload[g]*u[g,t] + startup[g]*v[g,t] )

balance    sum_g p[g,t] + pw[t] + 500 = D[t]
limits     Pmin[g]*u[g,t] <= p[g,t] <= Pmax[g]*u[g,t]
state      u[g,t] - u[g,t-1] = v[g,t] - w[g,t]
min up     sum of v[g,tau] for tau in (t-UT[g]+1 .. t)  <=  u[g,t]
min down   sum of w[g,tau] for tau in (t-DT[g]+1 .. t)  <=  1 - u[g,t]
ramp up    p[g,t] - p[g,t-1] <= Ramp[g] + Pmax[g]*v[g,t]
ramp down  p[g,t-1] - p[g,t] <= Ramp[g] + Pmax[g]*w[g,t]
reserve    sum_g ( Pmax[g]*u[g,t] - p[g,t] ) >= 0.10 * D[t]
```

## Assumptions

| Unit | Type | Pmax MW | Pmin MW | Heat rate | VOM $/MWh | No-load $/h | Start-up $ | Min up/down h | Ramp MW/h |
|---|---|---|---|---|---|---|---|---|---|
| NUC1 | Nuclear, must-run | 500 | 500 | fixed $8/MWh | | | | | |
| CCGT1 | Combined cycle | 450 | 180 | 6.8 | 2.5 | 1,500 | 30,000 | 6 / 4 | 180 |
| CCGT2 | Combined cycle | 350 | 140 | 7.2 | 2.5 | 1,200 | 24,000 | 6 / 4 | 140 |
| ST1 | Older steam | 250 | 100 | 10.0 | **8.2** | 800 | 15,000 | 6 / 6 | 60 |
| GT1 | Gas peaker | 100 | 40 | 10.5 | 6.0 | 300 | 3,000 | 1 / 1 | 100 |
| GT2 | Gas peaker | 100 | 40 | 11.5 | 6.0 | 300 | 3,000 | 1 / 1 | 100 |
| OIL1 | Oil peaker | 80 | 30 | fixed $190/MWh | | 300 | 4,000 | 1 / 1 | 80 |
| WIND | Wind | up to 300 | 0 | $0/MWh | | | | | |

- **ST1 VOM is $8.20, not $4.** With a $4 VOM the merit order of the gas units never changes anywhere in the $2 to $10 sweep, so there would be no break-even to test. At $8.20, ST1 and GT1 have equal marginal cost at $4.40/MMBtu.
- Demand is a typical daily shape I wrote by hand, scaled to a 1,600 MW peak and 900 MW overnight low. Wind availability is a hand-written profile, windier overnight, between 50 and 290 MW.
- Base gas price is $2.90/MMBtu, the Henry Hub spot for the week ending Oct 2, 2026 from my [weekly market dashboard](https://github.com/anisharsingh/weekly-energy-market-dashboard).
- Starting state: nuclear and CCGT1 on (CCGT1 at 250 MW), everything else off. The starting state is assumed to satisfy min up/down times, so there is no carry-over from before hour 0.

## Results

Results from `python run_all.py` at a $2.90/MMBtu gas price and a 10% reserve requirement.

| Quantity | Value |
|---|---|
| Economic dispatch cost | $448,405 |
| Unit commitment cost | $570,701 |
| UC minus ED cost | $122,296 (27% higher) |
| Solve time / MIP gap / variables / constraints | 0.15 s / 0.0 / 600 / 1,056 |
| Start-ups in the UC schedule | 4 |
| Marginal unit at the peak hour | ST1 at $37.20/MWh (economic dispatch, hour 16) |
| Load-weighted marginal price at $2 gas / $10 gas | $17.90 / $76.25 per MWh |
| Break-even gas price, ST1 vs GT1 (by hand / model flips) | $4.40 / yes |
| 2x wind: curtailment and cost change | curtailment 210 to 2,075 MWh; cost $570,701 to $504,684 (-$66,017); starts 4 to 3 |
| 15% reserve: cost increase | +$23,690 (+4.2%); starts 4 to 5 |
| 3% under-forecast (commit on 97% of actual demand) | cannot meet the reserve requirement in 6 hours (worst shortfall 46 MW); energy balance still met |
| 3% over-forecast (commit on 103% of actual demand) | +$5,824 (+1.0%) vs perfect foresight; 4 planned start-ups |

**Economic dispatch: hourly output by unit, with the marginal price**

![Economic dispatch](docs/ed_dispatch.png)

**Unit commitment: hourly output by unit, with the fixed-commitment price**

![Unit commitment dispatch](docs/uc_dispatch.png)

**Commitment schedule (1 = unit on)**

![Commitment schedule heatmap](docs/commitment_heatmap.png)

**Gas price sweep: total cost, load-weighted marginal price and energy share by unit**

![Gas price sweep](docs/gas_sweep.png)

**Why UC cost is at least ED cost:** the unit-commitment problem has every ED constraint plus more (minimum output, ramps, min up/down, reserve) and adds no-load and start-up costs, so its feasible set is smaller and its objective has extra terms. It can never be cheaper.

**Interpretation**

1. Unit commitment costs $570,701 against $448,405 for plain economic dispatch, about 27% more, which I put down to the no-load and start-up costs, minimum outputs, ramp limits and reserve requirement that dispatch ignores (I haven't measured how much each one contributes).
2. When I moved gas from $2 to $10 per MMBtu, the load-weighted marginal price went from $17.90 to $76.25 per MWh, roughly $7.30 for every dollar of gas, because gas units set the price in most hours.
3. The four start-ups and the 210 MWh of overnight wind I curtail don't change anywhere in that sweep, which makes sense because every dispatchable unit except the oil peaker is gas-fired, so their costs rise together and the oil peaker is never cheap enough to run.
4. ST1 and GT1 swap places in the merit order at $4.40 per MMBtu, which the formula (VOM difference divided by heat-rate difference) gives directly, and the dispatch model flips right there: at $4.60 ST1 supplies 1,485 MWh and GT1 supplies none.
5. Doubling wind capacity saves $66,017 but curtails 2,075 MWh instead of 210, because the nuclear plant and the committed gas units' minimum outputs leave little room for it overnight, and raising reserve from 10% to 15% costs $23,690 (4.2%) more and adds a start-up.

These are results for an invented fleet, so they show how the model behaves, not what a real system would do.

## Extensions

### Real forecast errors instead of a stylized miss

My first forecast-miss test used a flat 3% error. This version uses the real errors from my [load forecasting project](https://github.com/anisharsingh/weekly-energy-market-dashboard/tree/main/forecasting): the 75 hold-out days from 2026-08-01 to 2026-10-18. For each day and each forecaster I apply that day's 24 hourly percentage errors to this model's demand shape, commit the units on the wrong forecast, then serve the actual demand with the commitment fixed. The extra cost is measured against the schedule that knew the actual demand.

| Forecaster | Mean absolute error | Mean extra cost per day | 90th percentile day | Worst day | Days short of reserve | Worst reserve shortfall |
|---|---|---|---|---|---|---|
| Gradient boosting | 4.83% | $20,456 | $33,050 | $36,191 | 24 of 75 | 147 MW |
| NYISO day-ahead forecast | 2.48% | $6,224 | $17,643 | $26,399 | 59 of 75 | 128 MW |
| Same hour last week | 10.12% | $23,948 | $39,509 | $40,042 | 12 of 75 | 155 MW |

![Cost of forecast error](docs/forecast_errors.png)

Extra cost is measured on the days when the committed units could still meet the 10% reserve on the actual demand. On the other days the schedule fell short of reserve, which is what under-forecasting costs and dollars do not show, so I count those days separately and report the worst shortfall. In the perfect-foresight schedule the reserve requirement has under 5 MW of slack in 2 of 24 hours (hours 11 and 19), so even a small under-forecast in those hours leaves reserve short. The day counts therefore say as much about how tight this schedule is as about the forecasters, and the comparison between forecasters is the part to read. NYISO's own forecast had the lowest average extra cost ($6,224 a day) and the same-hour-last-week baseline the highest ($23,948). The errors are percentages from NYISO load of roughly 15 to 30 GW applied to this 1,600 MW system, so the dollar figures describe this fleet only. My own models use the actual temperature at each hour instead of a weather forecast, so their real day-ahead errors would be larger.

### Two-bus network and congestion

I split the fleet across two buses joined by one line. Bus A, the generation pocket, holds NUC1, WIND, CCGT1 and CCGT2 and 35% of the load. Bus B, the load pocket, holds ST1, GT1, GT2 and OIL1 and the other 65%. The split, the load share and the 800 MW base-case limit are my assumptions. The line is lossless and there is only one of them, so no voltage angles are needed. This is economic dispatch only; unit commitment stays single bus. Prices come from the same +1 MW re-solve as everywhere else, taken at each bus.

| Line limit | Daily cost | Extra cost vs no limit | Hours at the limit | Average price gap, B minus A | Largest price gap |
|---|---|---|---|---|---|
| 550 MW | $542,653 | $94,249 | 24 | $46.73 | $166.62 |
| 600 MW | $506,058 | $57,653 | 21 | $13.23 | $15.97 |
| 700 MW | $479,730 | $31,325 | 16 | $9.25 | $14.23 |
| 800 MW (base case) | $458,611 | $10,206 | 14 | $7.97 | $13.82 |
| 900 MW | $449,032 | $627 | 2 | $1.09 | $13.07 |
| 1,000 MW | $448,405 | $0 | 0 | $0.00 | $0.00 |

![Locational prices, line flow and the cost of congestion](docs/network.png)

At the 800 MW base case the line is full in 14 of 24 hours and congestion adds $10,206 to the day's cost. At the peak-load hour (hour 16) the price is $23.38/MWh at bus A and $37.20/MWh at bus B. At 1,000 MW the line never binds, both buses share one price and the cost matches the single-bus result ($448,405). Bus B cannot be served at all below 510 MW, because its own units cannot cover its load at the peak-load hour.

### Rolling windows over a week

The 24-hour model starts each day from a clean state, so nothing carries over from the day before. For a longer horizon I added that carry-over: each window starts from the state the last one ended in, which means which units are on, their output, and how many hours each has been in its current state, so a unit that started at hour 22 is still held on at hour 27. I compare three ways of scheduling the same 7 days (2026-10-12 to 2026-10-18): one solve over the whole week with perfect foresight, one 24-hour solve per day, and a 48-hour window that keeps only the first day and rolls forward. Demand and wind are known inside each window, so only how far ahead the solver can see changes between methods.

Demand is real NYISO load for that week, scaled so the peak is the fleet's 1,600 MW. Wind repeats the 24-hour profile each day.

| Method | Cost for the week | Extra vs perfect foresight | Start-ups | Solves | Solve time |
|---|---|---|---|---|---|
| Perfect foresight | $3,599,652 | $0 (0.00%) | 15 | 1 | 3.0 s |
| Day by day | $3,599,652 | $0 (0.00%) | 15 | 7 | 1.8 s |
| Rolling 48h | $3,599,652 | $0 (0.00%) | 15 | 7 | 3.0 s |

![Commitment schedule by method](docs/rolling_schedules.png)

All three methods reached the same cost, $3,599,652, with 15 start-ups. Seeing 48 hours ahead instead of 24 changed no decision this week. Every schedule was re-checked against all the constraints on the full week, including minimum up and down times across the window boundaries, and all of them passed.

## Limitations

- The unit-commitment model is single bus. The two-bus extension covers economic dispatch only, with one lossless line and no voltage angles.
- No start-up or shut-down output trajectories; units jump to Pmin on start and leave from any level.
- Perfect foresight of demand and wind inside each window. The forecast-error study relaxes that for demand only; wind stays known.
- Stylized, invented fleet and hand-written demand and wind profiles. The week of demand is real NYISO load scaled to the fleet, with the 24-hour wind profile repeated each day.
- No terminal conditions: the model may shut units down at the end of the day because it does not value hour 24 onward.
- UC marginal prices are computed with the commitment fixed (an LP re-solve with +1 MW), so they exclude start-up and no-load effects. In hours where the reserve constraint has no slack, one more MW cannot be served by the committed units and the price is reported as missing.

## Reproducibility

Developed and run with Python 3.12.4, Pyomo 6.10.1, HiGHS (highspy) 1.15.1, pandas 2.2.2, numpy 1.26.4, matplotlib 3.8.4, pytest 7.4.4. The exact versions are pinned in `requirements.txt`.
