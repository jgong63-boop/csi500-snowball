# CSI 500 Snowball

**Jiarui Gong · December 7, 2026**

[Research report (PDF)](artifacts/snowball_research_report.pdf)

A reproducible study of a two-year CSI 500 autocall, its barrier exposure, and January 2024 hedge demand. The default run uses downloaded index returns and a fixed seed. A saved input can be reused offline.

| Finding | Default run |
| --- | ---: |
| PV per CNY 100, 160,000 GBM paths | 96.6645 |
| PV per CNY 100, two-state Crank–Nicolson | 96.6895 |
| PDE par coupon | 23.93% |
| PDE PV / par coupon under IC2402 front-basis stress | 94.9793 / 28.08% |
| Paired Heston correlation effect, rho -0.70 versus 0 | +7.2 bp |
| 2019–2023 month-end issues | 60 |
| Realized principal-loss frequency | 25% |
| Jan 22 modeled IC-equivalent sales per CNY 1bn initially live | 72.5 |

## Run

Python 3.10+ and a C++17 compiler are required for the full run. Set `CXX` to choose a compiler. Use `--skip-cpp` if needed. The full run uses roughly 650 MB of available memory. For a quick run use `--paths 16000 --out results_quick`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_data.py
python -m unittest discover -s tests -v
python run_study.py
python make_report.py
```

The run writes convergence, model comparisons, delta curves, cohort outcomes, daily January hedge positions and P&L, alternate barrier mix, and downsizing stress scenarios to `results/`. For original spot closes or full IC2402 data, pass `--closes` and/or `--futures` with CSV columns `date,close` and ISO dates. The futures input must cover every replay session from December 29 through January 31. The research report describes the reference run, which uses the spot proxy for January totals.

## Contract and engines

- The representative contract has 504 sessions, a 103% call threshold observed every 21 sessions from day 63, daily KI at 80%, and 15% simple annual coupon. Accrual, discounting and schedules use 252 trading sessions per year. After knock-in, a later call including at maturity still pays its accrued coupon. If the note matures without a call, a previously knocked-in note pays the lesser of the final spot ratio and 100% of principal, with zero coupon. This follows the [public Zhongtai CSI 500 example](https://www.investor.org.cn/xxzx/tjzl/tjnrgmjytx/bk/kj/202302/P020230228425336706756.pdf#page=31). On common GBM paths, the correction moves PV from 96.7516 to 96.6645 and the par coupon from 23.65% to 24.02%.
- GBM uses exact close-to-close transitions. Paired central differences use a half-percent issue spot bump and a half-vol-point volatility bump. Differences use fixed contractual levels, preserving original strikes and barriers. The uncertainty shown for finite-difference Greeks is sampling uncertainty at the selected bump.
- The PDE uses independent knocked-in and unknocked surfaces under one Black–Scholes operator. Backward at each observation, replace the unknocked continuation with the knocked-in value in eligible cells and overwrite both values in calling cells. Equal-spacing in log spot places both barriers on cell edges. Rannacher smoothing handles monitoring jumps. The maturity strike can still move relative to the spatial grid across resolutions.
- Fair coupon follows from the linear decomposition of discounted principal and coupon accrual. The modeled gap versus par depends on flat rates, carry and volatility. The illustrative 15%–20% comparison uses the same terms at both coupons.
- The stochastic volatility scenario uses full-truncation Euler for variance and log-Euler for spot with daily time steps. It matches the starting and long-run GBM volatility at 24% and compares rho = -0.70 with rho = 0. Relative to 24% GBM, both Heston scenarios lift paired PV (+68.6 bp and +61.4 bp). The direct rho comparison is +7.2 bp with a paired SE of 4.0 bp. At rho = 0, the arithmetic mean of simulated instantaneous vol is 21.79%. A GBM at that vol lifts paired PV by 71.7 bp, showing a sensitivity to the volatility level. This diagnostic does not uniquely attribute the Heston result because the distribution of integrated variance and path dependence also change. Inputs are illustrative and the study omits timestep extrapolation and option-surface calibration.
- The C++ kernel compares the same path cash flows against the NumPy implementation, including a per-path equality assertion. Timings exclude draws and compilation, take the median of five runs, and include implementation differences such as early exit and production of auxiliary arrays in Python.

## Futures basis sensitivity

On Jan 22 the inferred IC2402 close was 4,645.60 against CSI 500 spot of 4,780.97. The basis was -135.37 points (-2.83%). IC2402 expired on [Feb 19, 2024](https://news.cnstock.com/news%2Cbwkx-202402-5186663.htm). The ACT/365 log net carry is -37.44% annualized over 28 calendar days. The model uses a 252-session clock, matching the same cumulative carry over the first 14 sessions with an effective front yield of 54.20% while leaving the discount rate at 2.5%. With the original 2% tail effective yield the PDE value/par coupon shift from 96.6895/23.93% to 94.9793/28.08%. Illustrative 5% and 10% tail yields stress persistent discount. The effective yield absorbs both dividend and basis effects. January hedge replay uses baseline carry and observed spot paths.

## Historical data and replay

Use `python download_data.py` to extract date and CSI 500 price returns locally from a pinned [source repository](https://github.com/15002430024/index) blob, `69f4325bfa65eb00e6f2edf321a6712ad11602a1`. The downloader verifies the Git blob digest and supports `--source` for a local copy. The input covers 2017-01-09 to 2026-03-06. It is excluded by `.gitignore`. We did not find a redistribution license for the upstream CSV. The analysis compounds daily returns and anchors levels to the reported [January 22 close of 4,780.97](https://finance.sina.cn/2024-01-23/detail-inaephha3214465.d.html). Rounding can cause small differences from original closes.

The cohort backtest issues at each month-end close during 2019–2023 and follows the fixed trading-day schedule through payoff. A knock-in that later calls counts in both frequencies. All 60 issues resolve in the reference window. Returns are nominal holding-period returns for overlapping cohorts. GBM and Heston event frequencies are under the risk-neutral measure.

The January replay follows still-live 2022–2023 issue cohorts, with equal issuance each month and initial issuance weights 25% / 50% / 25% at 75% / 80% / 85% KI. It rescales the surviving book on December 29 to CNY 1bn. A separate run uses 20% / 30% / 30% / 20% at 70% / 75% / 80% / 85%, as in the [CITIC Futures estimate](https://www.cfachina.org/servicesupport/analygarden/jrl/fxszh6/202402/P020240227551191577451.pdf#page=10). Both runs assume fixed rates, dividend and vol, a unit futures beta, fractional contracts and close-only rebalancing.

Positive target contracts represent a long hedge for the issuer's short investor payoff. Futures P&L uses the previous close's contracts times CNY 200 times the change in futures points. The issuer's note P&L is the drop in modeled liability less same-day redemption cash flow. The stress compares the next observed close at -1% versus flat, applying the same aging and barrier rules, and scales by assumed CSI 500 snowball notional. Transaction costs, funding, liquidity, offsetting inventories and intraday execution are outside the replay.

`data/ic2402_partial.csv` documents six independently sourced or implied IC2402 marks. The Jan 22 mark is inferred as 4,780.97 minus 135.37, where the prior-day basis is reconstructed from the Jan 23 Galaxy Futures bulletin. `results/ic2402_quote_check.csv` computes observed-quote futures P&L only on adjacent sessions with both quotes, and the main study uses index changes to mark the complete January hedge. A complete fixed-contract input via `--futures` enables the same replay on futures closes. The trade estimates quantify a mechanism and its sensitivity to construction. Actual dealer trades, market share and causal impact remain unobserved.
