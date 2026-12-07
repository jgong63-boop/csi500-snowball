"""Render the English research report and optional page previews."""
import argparse
import json
from pathlib import Path
from textwrap import wrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

NAVY, TEAL, INK, MUTED = "#142d43", "#087b78", "#233442", "#4d6373"
PAPER, RULE = "#fcfdfe", "#d5dfe5"


class Page:
    def __init__(self, number, title, strap):
        self.fig = plt.figure(figsize=(8.27, 11.69), facecolor=PAPER)
        self.number = number
        self.text(.085, .947, "STRUCTURED PRODUCTS  /  CSI 500", 10, TEAL, bold=True)
        self.text(.085, .906, title, 28, NAVY, bold=True)
        self.par(.085, .847, strap, size=11)
        self.line(.804)
        self.line(.058)
        self.text(.085, .034, "CSI 500 SNOWBALL STUDY", 8, MUTED)
        self.text(.875, .034, f"{number:02d} / 06", 8, MUTED)

    def text(self, x, y, value, size=11, color=INK, bold=False, url=None):
        self.fig.text(x, y, value, fontsize=size, color=color,
                      fontweight="bold" if bold else "normal", va="top", url=url)

    def par(self, x, y, value, width=91, size=11, step=.024, color=INK):
        for i, line in enumerate(wrap(value, width=width, break_long_words=False)):
            self.text(x, y - i * step, line, size, color)

    def line(self, y):
        self.fig.add_artist(plt.Line2D([.085, .915], [y, y], transform=self.fig.transFigure,
                                       color=RULE, lw=.8))

    def section(self, y, title, body):
        self.text(.085, y, title, 14, NAVY, bold=True)
        self.par(.085, y - .040, body)

    def table(self, y, cols, rows, x, step=.046):
        for pos, value in zip(x, cols):
            self.text(pos, y, str(value), 9, TEAL, bold=True)
        self.line(y - .021)
        for j, row in enumerate(rows, 1):
            yy = y - step * j
            for pos, value in zip(x, row):
                self.text(pos, yy, str(value), 10, INK)
            self.line(yy - .024)

    def figure(self, path, bounds):
        ax = self.fig.add_axes(bounds)
        ax.imshow(plt.imread(path))
        ax.axis("off")

    def save(self, pdf, preview):
        pdf.savefig(self.fig)
        if preview is not None:
            self.fig.savefig(preview / f"page-{self.number}.png", dpi=105)
        plt.close(self.fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("snowball_research_report.pdf"))
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    result = args.results
    s = json.loads((result / "summary.json").read_text())
    mc = pd.read_csv(result / "mc_convergence.csv")
    pde = pd.read_csv(result / "pde_convergence.csv")
    alt = pd.read_csv(result / "model_comparison.csv")
    carry = pd.read_csv(result / "carry_sensitivity.csv")
    basis = s["basis"]
    rho = s["heston_rho_effect"]
    legacy = s["legacy_payoff_mc"]
    e = s["january"]
    h = s["history"]
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)

    with PdfPages(args.output, metadata={"Title": "CSI 500 Snowball: Pricing, Risk and the January 2024 Selloff"}) as pdf:
        p = Page(1, "Inside a CSI 500 snowball", "Jiarui Gong  /  December 7, 2026   •   Valuation and January 2024 hedge replay.")
        for x, (value, label) in zip((.085, .37, .65), [
            (f"{100*s['gbm']['value']:.2f}", "MC value per CNY 100"),
            (f"{s['pde_fair_coupon']:.2%}", "Par coupon under GBM"),
            (f"{abs(e['event_trade']):.0f} sold", "Jan 22 per CNY 1bn modeled")
        ]):
            p.text(x, .753, value, 26, TEAL, bold=True)
            p.text(x, .702, label, 10, MUTED)
        p.line(.665)
        p.table(.630, ["TERM", "RESEARCH CONTRACT"], [
            ("Underlying and maturity", "CSI 500 price index, 504 trading sessions"),
            ("Knock-out (KO)", "103% of issue close, every 21 sessions from day 63"),
            ("Knock-in (KI)", "80% of issue close, tested at each daily close"),
            ("Coupon", "15% annual, simple accrual on an ACT/252 trading clock")
        ], [.085, .35], step=.042)
        p.section(.382, "What the investor receives",
                  "A call pays principal and accrued coupon, including a call on the final observation. At maturity without a call, an unknocked note pays principal plus full coupon. A knocked-in note pays the lesser of final spot divided by issue spot and 100% of principal, with zero coupon. [7]")
        p.section(.220, "Why the barrier matters",
                  "Knock-in changes future cash flows immediately. Principal loss is realized only if the deal survives and matures below the issue level. The issuer can still unwind part of its futures hedge when the state changes.")
        p.save(pdf, args.preview)

        p = Page(2, "Two ways to price the note", "The same discrete payoff is valued under risk-neutral simulation and a two-state PDE.")
        p.section(.766, "Baseline inputs",
                  "Flat risk-free rate 2.5%, dividend yield 2.0% and volatility 24.0%. GBM is sampled exactly at closes. Both PDE states use the same Black-Scholes operator in log spot, coupled at each knock-in observation and overwritten at each qualifying call.")
        rows = [(f"{int(a.paths):,}", f"{100*a.value:.4f}", f"{100*a.se:.4f}",
                 f"{int(b.barrier_intervals)}", f"{100*b.value:.4f}")
                for a, b in zip(mc.itertuples(), pde.itertuples())]
        p.table(.600, ["MC PATHS", "MC PV", "MC SE", "PDE CELLS*", "PDE PV"], rows,
                [.085, .277, .42, .585, .78], step=.040)
        p.par(.085, .439, "*Cells between barriers. Crank-Nicolson uses four or eight substeps per session, with two implicit half steps after each daily observation.", size=9, color=MUTED)
        b = s["gbm"]
        lo, hi = 100*(b["value"] - 1.96*b["se"]), 100*(b["value"] + 1.96*b["se"])
        p.par(.085, .377, f"Baseline MC 95% interval {lo:.3f} to {hi:.3f} per CNY 100. The fine-grid PDE differs by {1e4*abs(b['value']-s['pde']['value']):.1f} bp of notional. The last MC doubling moved the estimate by {1e4*abs(mc.value.iloc[-1]-mc.value.iloc[-2]):.1f} bp.")
        p.section(.282, "Fair coupon",
                  f"PV(c) = A + cB, where A is discounted principal recovery and B is the discounted coupon accrual on paying paths. The PDE par coupon is {s['pde_fair_coupon']:.2%}. Raising the offer from 15% to 20% moves modeled value from {100*s['pde']['value']:.2f} to {100*s['pde_pv_coupon_20']:.2f} per CNY 100.")
        p.par(.085, .155, f"The earlier payoff incorrectly paid coupon on {legacy['affected_path_fraction']:.3%} of GBM paths. Fixing it moves matched-path PV from {100*legacy['value']:.3f} to {100*b['value']:.3f}, and MC par coupon from {legacy['fair_coupon']:.2%} to {b['fair_coupon']:.2%}.", size=10)
        p.save(pdf, args.preview)

        p = Page(3, "What the IC basis changes", "A near-month futures discount sets a short forward segment for the valuation stress.")
        p.section(.755, "Translate the quoted basis to carry",
                  f"Jan 22 CSI 500 spot was {basis['spot']:,.2f}. The following day's brokerage bulletin implies an IC2402 close of {basis['futures']:,.2f}, a discount of {abs(basis['gap_points']):.2f} points ({abs(basis['spot_pct_basis']):.2%}). IC2402 expired on Feb 19, 28 calendar days and {basis['front_days']} trading sessions later. [2, 5, 8]")
        p.par(.085, .575, f"Using log(F/S)/T gives {basis['calendar_net_carry']:.2%} annualized net carry on ACT/365. In the 252-session pricing clock, the effective yield is {basis['front_effective_yield']:.2%} for the first {basis['front_days']} sessions so their cumulative model carry matches the quote. The short annualized yield is a forward input, with a separate tail assumption.")
        p.table(.445, ["CARRY SCENARIO", "MC PV", "PDE PV", "PDE PAR COUPON"],
                [(r.scenario, f"{100*r.value:.2f}", f"{100*r.pde_value:.2f}", f"{r.pde_par_coupon:.2%}")
                 for r in carry.itertuples()], [.085, .54, .66, .78], step=.043)
        front = carry.iloc[1]
        p.par(.085, .219, f"With the 2% baseline tail, the front shock reduces matched-path PV by {abs(1e4*front.paired_difference):.1f} bp (SE {1e4*front.paired_se:.1f} bp). The 5% and 10% tail effective yields are persistence stresses. The basis includes market dislocation, and the study has a single near-month input rather than a full tradable forward curve.", size=10)
        p.par(.085, .115, "The issue valuation stress holds discounting and volatility fixed. The separate January replay retains baseline carry and uses observed spot paths.", size=9, color=MUTED)
        p.save(pdf, args.preview)

        p = Page(4, "Risk at the barrier", "The hedge depends on whether the same spot level has already triggered a knock-in.")
        p.figure(result / "delta.png", [.075, .536, .85, .267])
        p.par(.085, .514, f"Issue delta is {s['delta']:.3f} per unit notional. A one-point volatility increase reduces issue PV by about {100*s['vega_per_vol_point']:.3f} per CNY 100. Greeks use paired +/-0.5% spot and +/-0.5 vol-point bumps. The curves show year-one post-close state deltas.", size=10)
        p.table(.416, ["MODEL", "PV / 100", "KNOCK-OUT", "EVER KI", "PRINCIPAL LOSS"],
                [(a.model, f"{100*a.value:.2f}", f"{a.ko:.1%}", f"{a.ever_ki:.1%}", f"{a.loss:.1%}")
                 for a in alt.itertuples()], [.085, .36, .49, .65, .78], step=.032)
        lo = 1e4 * (rho["paired_difference"] - 1.96 * rho["paired_se"])
        hi = 1e4 * (rho["paired_difference"] + 1.96 * rho["paired_se"])
        p.section(.251, "Separate stochastic volatility from correlation",
                  f"Against 24% GBM, Heston adds {1e4*alt.iloc[1].paired_difference:.1f} bp at rho = -0.70 and {1e4*alt.iloc[2].paired_difference:.1f} bp at rho = 0. The direct paired correlation effect is {1e4*rho['paired_difference']:+.1f} bp (95% MC interval {lo:+.1f} to {hi:+.1f} bp).")
        p.par(.085, .132, f"Mean simulated volatility is {alt.iloc[2].mean_path_vol:.2%} at rho = 0. A GBM matched to that mean adds {1e4*alt.iloc[3].paired_difference:.1f} bp versus 24% GBM. This is a diagnostic: one matched mean cannot isolate other changes in the variance distribution or path dependence.", size=9, color=MUTED)
        p.save(pdf, args.preview)

        p = Page(5, "From cohorts to January 22", "Historical paths determine which books survive, which barriers trigger, and when positions change.")
        p.figure(result / "historical.png", [.075, .580, .85, .209])
        p.par(.085, .575, f"{h['resolved']} month-end issues from 2019 to 2023. {h['ko']:.0%} called, {h['ever_ki']:.1%} ever knocked in, {h['loss']:.0%} lost principal and mean holding-period return was {h['mean_return']:.2%}. Cohorts overlap. Comparisons with the risk-neutral probabilities are descriptive. [1, 2]", size=10)
        p.figure(result / "january.png", [.075, .230, .85, .278])
        p.section(.221, "A real selloff, a modeled hedge",
                  f"CSI 500 fell {abs(e['event_return']):.2%} to {e['event_close']:,.2f} on January 22. The replay switches CNY {e['event_new_ki']/1e6:.0f}m of initially live exposure into the knocked-in state per CNY 1bn and sells {abs(e['event_trade']):.0f} IC-equivalent contracts. An alternate barrier mix sells {abs(e['alternate_mix_event_trade']):.0f}. [2, 3, 4]")
        p.par(.085, .102, "January futures demand is a model output. Public reporting documents clustered barriers and a widening basis, alongside a broad selloff. [2, 3, 5]", size=9, color=MUTED)
        p.save(pdf, args.preview)

        p = Page(6, "Hedge stress and evidence", "Trade sign, magnitude and hedge P&L depend on the book, the date and the futures basis.")
        p.section(.766, "What happens on another 1% drop",
                  f"At the January 22 close, a 1% down shock at the next observation implies {e['event_stress']:.1f} incremental sells per CNY 1bn versus a flat next close. At CNY 60bn, 115bn and 170bn, this is {e['event_stress']*60:,.0f}, {e['event_stress']*115:,.0f} and {e['event_stress']*170:,.0f} contracts. At the January 19 close the same shock implies {abs(e['pre_event_stress']):.1f} incremental buys per CNY 1bn. CNY 115bn is a published estimate used as a scaling scenario. [4]")
        p.section(.586, "Close-to-close hedge P&L",
                  f"Using index changes as futures marks, January futures P&L is {e['futures_pnl']/1e6:+.1f}m CNY and total hedged issuer P&L is {e['hedged_pnl']/1e6:+.1f}m CNY per CNY 1bn. On Jan 23 the model position marked on IC2402 quotes earns {e['jan23_real_quote_futures_pnl']/1e6:+.1f}m versus {e['jan23_proxy_futures_pnl']/1e6:+.1f}m with the proxy. Quote coverage is limited to {e['quote_coverage']} points. [5, 6]")
        p.par(.085, .438, "Issuer hedge = investor PV sensitivity per index point divided by CNY 200. P&L uses the previous close position, without transaction costs. The replay uses a unit basis beta, static inputs and assumed monthly issuance weights. Dealer books and actual trades are unobserved.", size=9)
        if s["cpp"] is not None:
            c = s["cpp"]
            p.par(.085, .334, f"C++ compared path by path on {c['paths']:,} shared draws. Max PV error {c['max_path_error']:.1e}. On the test machine, C++ took {c['cpp_ms']:.2f} ms versus {c['python_ms']:.2f} ms for NumPy, excluding compilation and RNG.", size=9)
        p.line(.273)
        p.text(.085, .257, "References and market data", 12, NAVY, bold=True)
        refs = [
            ("Daily CSI 500 returns, public repository; blob 69f4325b.", "https://github.com/15002430024/index"),
            ("Yicai, Jan 23, 2024. CSI 500 close and clustered knock-in estimates.", "https://finance.sina.cn/2024-01-23/detail-inaephha3214465.d.html"),
            ("Reuters, Jan 23, 2024. Market participants describe futures selling.", "https://www.investing.com/news/stock-market-news/snowball-derivatives-feed-chinas-stock-market-avalanche-3280375"),
            ("CITIC Futures (Jiantou), CFA China archive. Size and barrier-mix assumptions.", "https://www.cfachina.org/servicesupport/analygarden/jrl/fxszh6/202402/P020240227551191577451.pdf#page=10"),
            ("Galaxy Futures, Jan 23, 2024. IC2402 close and previous basis.", "https://www.yhqh.com.cn/upload/cn/file/2024-01/col17/1706059787600.pdf#page=5"),
            ("CFFEX contract rules. Additional broker quote links are in the source CSV.", "https://www.hicend.com.cn/h5/CommonArticleDetail/3509"),
            ("Zhongtai investor education. CSI 500 snowball maturity payoff example.", "https://www.investor.org.cn/xxzx/tjzl/tjnrgmjytx/bk/kj/202302/P020230228425336706756.pdf#page=31"),
            ("Shanghai Securities News, Feb 2, 2024. CFFEX February expiry notice.", "https://news.cnstock.com/news%2Cbwkx-202402-5186663.htm"),
        ]
        for i, (label, link) in enumerate(refs, 1):
            p.text(.085, .225 - (i - 1) * .020, f"[{i}]  {label}", 8.5, TEAL, url=link)
        p.save(pdf, args.preview)


if __name__ == "__main__":
    main()
