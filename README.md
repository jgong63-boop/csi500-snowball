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

## Neural PDE surrogate

The surrogate uses four 96-unit SiLU layers. It learns normalized price and spot delta from the two-state PDE with loss `MSE(PV) + 0.025 * MSE(delta)`. Delta comes from PyTorch autograd with respect to the **raw spot ratio**, including the chain rule through log spot and the input scaling. Features include remaining sessions, log sessions to the **next eligible call**, knock-in state, volatility, flat effective yield, and the KI threshold. Four diffusion-scaled distances help represent the narrow KI, KO and maturity regions. All 11 features are standardized using training data only.

The label generator solves each market/threshold grid once and samples its prices and centered PDE deltas. The domain is spot ratio 0.60–1.20, elapsed closes 0–503, both KI states, flat vol 15–35%, yield 0%, 2%, 5%, 7.5%, 10%, and KI at 75%, 80%, 85%. There are **860,160 training rows from 210 grids**, plus 61,440 validation and 61,440 test rows. Validation uses **18% and 30%** vol and selects the checkpoint. The test uses **22% and 27%** vol, excluded from both fitting and checkpoint selection. The 24% vol used in the January replay is a training market input. The replay therefore checks historical-path behavior and aggregation. Scope is the fixed two-year contract with flat market inputs. The separate dated carry curve and 70% KI variant are outside this surrogate's domain.

| Held-out region or portfolio check | Price MAE / max (bp) | Delta MAE / max | Result |
| --- | ---: | ---: | --- |
| All 61,440 requests | 6.30 / 73.25 | 0.0107 / 0.9252 | Price p95 16.77 bp, delta p95 0.0321 |
| Away from barriers and KO dates | 6.09 / 49.43 | 0.0095 / 0.2055 | Outside ±2.5 spot points of both barriers and ±1 close of KO |
| Within ±2.5 spot points of each KI | 5.19 / 54.67 | 0.0121 / 0.9252 | Unknocked delta MAE 0.0182 |
| Spot ratio 0.80–0.85 | 5.98 / 51.23 | 0.0108 / 0.2122 | Fixed band across all KI levels |
| Within ±2.5 spot points of KO | 7.60 / 49.27 | 0.0169 / 0.2519 | All elapsed closes |
| One close before KO | 10.81 / 73.25 | 0.0229 / 0.9252 | Includes the close before maturity |
| KO close and the following close | 5.86 / 36.51 | 0.0086 / 0.1785 | Post-observation continuation values |
| Batch of 61,440 requests, 30 distinct grids | — | — | 3.974 s cold PDE, 0.0108 s cached PDE, 0.0530 s MLP |
| Jan 22 hedge trade per CNY 1bn | — | — | 72.53 IC-equivalent contracts sold with PDE vs 70.01 with MLP |

On the reference ARM64 macOS CPU, the warmed neural model with autograd was **74.9× faster** than solving all 30 PDE grids and interpolating them. **Cached, vectorized PDE interpolation was 4.9× faster than the neural model**. Both methods returned price and delta for the same requests. Cold PDE is the median of three timings, including one solve per distinct tuple per timing. Cached PDE and the in-memory neural model report medians of five calls. The benchmark excludes training, model loading, and pre-grouping the known PDE requests. These ratios are workload- and hardware-specific.

The largest delta error occurs one close before maturity just above the 75% KI barrier in the unknocked state. The PDE delta is 16.88 there and autograd returns 17.81. Price MAE in the KI band is below the overall average, while delta error rises around unknocked KI and the day before KO. The heatmap includes both sides of the barrier on the unknocked PDE surface to show the numerical shape. Some points on that surface cannot occur in a live post-observation contract. The CSV includes a separate live-state row.

In January the same cohorts, initial notionals, payoff rules, and hedge position logic were run with the two pricers. All knock-ins and live notionals matched. The Jan 22 trade retained its sell direction and differed by **2.52 contracts** (3.5%). The mean absolute daily trade error was **1.06 contracts**. This is evidence for the modeled book and event. Local errors remain material in short-dated barrier regions.

![Held-out price and delta error heatmap](results/surrogate/heldout_error_heatmap.png)

```sh
python -m pip install -r requirements.txt -r requirements-surrogate.txt
python download_data.py
python train_surrogate.py
python evaluate_surrogate.py
python -m unittest discover -s tests -v
```

Training defaults to a fixed seed (24122), 16,000 AdamW steps, batches of 1,536 and four PyTorch CPU threads. The label cache stays local. The checked-in checkpoint supports evaluation without retraining. If the cache is absent, the evaluator regenerates the reference holdout from its fixed seed. Use a new `--cache` path if you change the dataset seed or density. The accuracy regression test regenerates a fresh set of PDE labels at the withheld volatilities with an independent seed and checks price MAE < 30 bp and delta MAE < 0.12. Detailed [regional metrics](results/surrogate/regional_errors.csv), [timings and worst cases](results/surrogate/summary.json), and [daily hedge trades](results/surrogate/january_comparison.csv) are included.
