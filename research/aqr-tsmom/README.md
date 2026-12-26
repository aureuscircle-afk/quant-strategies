# Persistent Run 1 — AQR Time Series Momentum (`research/aqr-tsmom`)

**Date:** 2026-12-26  
**Source Paper:** Tobias J. Moskowitz, Yao Hua Ooi, & Lasse Heje Pedersen (2012), *"Time series momentum"*, *Journal of Financial Economics*, 104(2), 228–250.  
**Verdict:**  
`aqr-tsmom | DIES | 0.34 / LOCKED NOT OPENED | -30.47% | 1.46 | Pre-lock t-stat 1.46 < 2.0 & 1m lookback fails (-0.14 Sharpe) after 10 bps/side | Test 6m-12m multi-horizon trend blend & drop FX ETFs`

---

## 1. Exact Verbatim Quotes Behind Every Implemented Rule

All quotes below are taken verbatim from the published JFE PDF (Moskowitz, Ooi, & Pedersen 2012):

1. **Daily excess returns compounded into a cumulative return index (Section 2.1, p. 230):**
   > "Each day, we compute the daily excess return of the most liquid futures contract (typically the nearest or next nearest-to-delivery contract), and then compound the daily returns to a cumulative return index from which we can compute returns at any horizon. For the equity indexes, our return series are almost perfectly correlated with the corresponding returns of the underlying cash indexes in excess of the Treasury bill rate."

2. **Ex-ante volatility estimator — EWMA on daily returns, center of mass 60 days, annualized by 261, lagged to prevent look-ahead (Section 2.4, Eq. 1, p. 233):**
   > "Specifically, the ex ante annualized variance $\sigma_t^2$ for each instrument is calculated as follows: $\sigma_t^2 = 261 \sum_{i=0}^{\infty} (1-\delta)\delta^i (r_{t-1-i} - \bar{r}_t)^2$, (1) where the scalar 261 scales the variance to be annual, the weights $(1-\delta)\delta^i$ add up to one, and $\bar{r}_t$ is the exponentially weighted average return computed similarly. The parameter $\delta$ is chosen so that the center of mass of the weights is $\sum_{i=0}^{\infty} (1-\delta)\delta^i i = \delta/(1-\delta) = 60$ days."
   > "To ensure no look-ahead bias contaminates our results, we use the volatility estimates at time $t - 1$ applied to time-$t$ returns throughout the analysis."

3. **Lookback excess return sign & holding period (Section 3.2, p. 233):**
   > "For each instrument $s$ and month $t$, we consider whether the excess return over the past $k$ months is positive or negative and go long the contract if positive and short if negative, holding the position for $h$ months. We set the position size to be inversely proportional to the instrument's ex ante volatility, $1/\sigma^s_{t-1}$, each month."

4. **Canonical TSMOM specification: $k = 12$ months, $h = 1$ month (Section 4, p. 238):**
   > "Following the convention used in the cross-sectional momentum literature (and based on the results from Fig. 1 and Table 2), we focus on the properties of the 12-month time series momentum strategy with a 1-month holding period (e.g., $k=12$ and $h=1$), which we refer to simply as TSMOM."

5. **40% annualized volatility target per instrument & equal-weighted $1/S_t$ portfolio (Section 4.1, Eq. 5 & Eq. 6, pp. 238–239):**
   > "We size each position (long or short) so that it has an ex ante annualized volatility of 40%. That is, the position size is chosen to be $40\%/\sigma_{t-1}$, where $\sigma_{t-1}$ is the estimate of the ex ante volatility of the contract as described above."
   > "The overall return of the strategy that diversifies across all the $S_t$ securities that are available at time $t$ is $r^{\text{TSMOM}}_{t,t+1} = \frac{1}{S_t} \sum_{s=1}^{S_t} \text{sign}(r^s_{t-12,t}) \frac{40\%}{\sigma^s_t} r^s_{t,t+1}$."

6. **Sample start when all asset classes have breadth (Section 3.2, p. 238):**
   > "For the evaluation of time series momentum strategies, we rely on the sample starting in 1985 to ensure that a comprehensive set of instruments have data (see Table 1) and that the markets had significant liquidity."

---

## 2. Line-by-Line Audit: `strategies/aqr-tsmom/strategy.py` vs. MOP (2012) & `RESEARCH.md`

| # | Rule | Original `strategies/aqr-tsmom/strategy.py` | MOP (2012) / `RESEARCH.md` | Fix in `research/aqr-tsmom/strategy.py` |
|---|---|---|---|---|
| 1 | Excess returns vs. total returns | Used raw ETF total returns (`px.pct_change()`) for signal, vol, and P&L; ignored risk-free rate ($r_f$) and fed total returns into `r.mean()/r.std()` Sharpe. | MOP Sec. 2.1, 3.2, Eq. (5) use **excess returns** over $r_f$ for signal, vol, and portfolio returns. | Subtract daily $r_f$ (Ken French daily RF, with FRED `DTB3/100/252` tail fallback) to build daily excess returns `ex_rets` and cumulative excess return index `ex_idx`. |
| 2 | Ex-ante vol input | `bt.ewm_vol(rets)` computed EWMA vol on total returns. | MOP Eq. (1) computes EWMA vol ($	ext{com}=60$, annualized by 261) on daily excess returns. | Compute `ex_ante_vol(ex_rets, com=60, ppy=261)` strictly on daily excess returns. |
| 3 | Lookback date indexing | `bt.lookback_return` used `dates - DateOffset(months=k)` with `method="pad"`, which misses month-ends when calendar month-ends fall on weekends/holidays (e.g., Mar 28 − 1m = Feb 28 instead of Feb 29). | MOP Sec. 3.2 & Eq. (5) measure exact $k$-month cumulative excess return from month-end $t-k$ to month-end $t$. | Index `ex_idx` on actual month-end trading dates `me` and compute `ex_idx_me.pct_change(periods=k)`. |
| 4 | Un-papered leverage cap | `(target / vol).clip(upper=max_lev)` with `max_lev = 10.0`. | MOP Eq. (5) has **no leverage cap** (a rule the paper never wrote). | Removed `max_lev` cap (only guard `vol > 1e-8`). Observed max single-asset weight in pre-lock was 1.22x; max gross leverage 4.99x. |
| 5 | Transaction costs | Default `--cost-bps 5.0` per side. | `RESEARCH.md` mandates **5 bps fees + 5 bps slippage = 10 bps per side** on every trade (and 20 bps/side in doubled-cost attack). | Set default `cost_bps = 10.0` per side; charge on first holding day of each rebalance so costs align with holding months. |
| 6 | Start date & 2008 coverage | Hardcoded `start="2009-01-01"`, skipping the 2008 Global Financial Crisis. | MOP starts once all asset classes have breadth; brief requires full pre-lock history including 2008. | Start at `2007-01-01` (first rebalance `2006-12-29`, when all 4 asset classes have $\ge 1$ ETF with 12m lookback: 8 ETFs at 2006-12-29, 13 by 2007-12-31, all 16 by 2008-04-30). |
| 7 | Locked 24m & monthly t-stat | No locked window; no monthly return t-stat; no 2008/2020/2022 breakdown; no look-ahead unit test. | `RESEARCH.md` locks last 24 months (`2025-01-01..2026-12-24`), requires monthly t-stat > 2.0, zero look-ahead, and machine-written outputs. | Enforced `PRELOCK <= 2024-12-31`, `LOCKED = 2025-01-01..2026-12-24`, added causality unit test (`verify_zero_lookahead`), and saved all outputs to `research/aqr-tsmom/out/`. |
| 8 | Instrument universe (unavoidable proxy) | 16 US ETFs (`TREND_ETFS`). | MOP uses 58 futures; `RESEARCH.md` restricts `MARKETS` to US ETFs & large US stocks and `DATA` to free daily data. | Kept the 16 `TREND_ETFS` across 4 asset classes (Equities: SPY, EFA, EEM, IWM; Bonds: TLT, IEF; Commodities: GLD, SLV, USO, UNG, DBA; Currencies: FXE, FXY, FXB, FXA, FXC) and noted ETF roll/expense drag vs. futures transparently. |

---

## 3. Pre-Lock Results (`2007-01-03 .. 2024-12-31`, 216 Months, After 10 bps/side Costs)

All numbers below come directly from `research/aqr-tsmom/out/results.json` and `summary.txt`. Zero look-ahead verified programmatically (`verify_zero_lookahead = True`).

### Baseline (12m lookback, 40% target vol, 10 bps/side)

| Strategy | CAGR | Vol | Sharpe | MaxDD | Monthly t-stat | Turn/yr |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (12m, 40%, 10 bps/side) | 4.58% | 18.15% | 0.34 | -30.47% | **1.46** | 11.7x |

### Standalone Key Years (Pre-Lock)

| Year | Return | Vol | Sharpe | MaxDD | Days |
|---|---:|---:|---:|---:|---:|
| **2008** | **+26.54%** | 25.03% | 1.06 | -15.62% | 253 |
| **2020** | **+13.54%** | 19.77% | 0.74 | -20.27% | 253 |
| **2022** | **+24.68%** | 21.70% | 1.13 | -19.54% | 251 |

### Attack Results (Pre-Lock, After Costs)

| Attack | Variant | CAGR | Vol | Sharpe | MaxDD | t-stat | Turn/yr |
|---|---|---:|---:|---:|---:|---:|---:|
| **1. Lookbacks** | 1m | -4.06% | 18.00% | **-0.14** | -67.53% | -0.63 | 41.0x |
| | 3m | 2.06% | 18.50% | 0.20 | -44.47% | 0.85 | 22.6x |
| | 6m | 7.49% | 17.38% | 0.50 | -33.65% | 2.19 | 15.9x |
| | 9m | 5.22% | 17.59% | 0.38 | -37.32% | 1.64 | 14.1x |
| | 12m (baseline) | 4.58% | 18.15% | 0.34 | -30.47% | 1.46 | 11.7x |
| **2. Vol targets** | 20% | 2.66% | 9.08% | 0.33 | -16.22% | 1.47 | 5.7x |
| | 40% (baseline) | 4.58% | 18.15% | 0.34 | -30.47% | 1.46 | 11.7x |
| | 60% | 5.72% | 27.25% | 0.34 | -42.91% | 1.45 | 18.1x |
| **3. Costs doubled** | 20 bps/side | 3.36% | 18.15% | 0.27 | -31.54% | 1.18 | 11.7x |
| **4. Drop asset class** | Drop Equities | 3.59% | 18.48% | 0.28 | -43.18% | 1.18 | 13.5x |
| | Drop Bonds | 4.18% | 19.56% | 0.31 | -36.65% | 1.34 | 11.2x |
| | Drop Commodities | 4.23% | 21.34% | 0.30 | -41.99% | 1.30 | 13.4x |
| | Drop Currencies | 5.44% | 18.97% | 0.37 | -33.98% | 1.68 | 9.1x |
| **5. 1-day late** | +1 trading day | 3.35% | 18.16% | 0.27 | -32.47% | 1.17 | 11.8x |

### Locked 24 Months (`2025-01-01 .. 2026-12-24`)

**NOT OPENED.** Per `RESEARCH.md` and Persistent Run 1 rules (*"Only if every attack passes, run the locked months once"*), the locked 24 months remain sealed because the pre-lock baseline failed the t-stat pass bar (`1.46 <= 2.0`) and the 1-month lookback attack failed (`-0.14` Sharpe, `-4.06%` CAGR).

---

## 4. Verdict & Analysis

`aqr-tsmom | DIES | 0.34 / LOCKED NOT OPENED | -30.47% | 1.46 | Pre-lock t-stat 1.46 < 2.0 & 1m lookback fails (-0.14 Sharpe) after 10 bps/side | Test 6m-12m multi-horizon trend blend & drop FX ETFs`

Pure 12-month AQR TSMOM on 16 US ETFs still delivers strong crisis and macro-trend alpha during major regime shifts—returning +26.54% in 2008 (Sharpe 1.06), +13.54% in 2020 (Sharpe 0.74), and +24.68% in 2022 (Sharpe 1.13) after 10 bps/side costs. However, across the full 18-year pre-lock history (2007–2024, 216 months), its 4.58% CAGR on 18.15% volatility yields only a 0.34 Sharpe and a 1.46 monthly t-stat (failing the >2.0 pass bar), while 11.7x annual turnover and narrow 16-ETF breadth (especially currency ETFs, whose removal lifts Sharpe to 0.37) erode returns during non-trending years. Because the 12-month baseline fails the statistical significance bar and the 1-month lookback collapses to -4.06% CAGR (-0.14 Sharpe, -67.53% MaxDD), the strategy dies pre-lock without opening the 2025–2026 locked window, though the stronger 6-month lookback (0.50 Sharpe, 2.19 t-stat) suggests a multi-horizon trend ensemble on a cleaner ETF universe is worth testing next.

---

## 5. Reproduce

```bash
./astra/setup.sh
.venv/bin/python research/aqr-tsmom/strategy.py
```
