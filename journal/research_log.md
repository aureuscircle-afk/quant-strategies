# Research Journal

## 2026-12-26 — Persistent Run 1: AQR Time Series Momentum (`aqr-tsmom`)

- **Branch:** `research/aqr-tsmom-2026-12-26`
- **Source:** Moskowitz, Ooi, & Pedersen (2012), *"Time series momentum"*, *Journal of Financial Economics*, 104(2), 228–250.
- **Code & Artifacts:** `research/aqr-tsmom/strategy.py`, `research/aqr-tsmom/README.md`, `research/aqr-tsmom/out/results.json`, `research/aqr-tsmom/out/summary.txt`
- **Windows:** Pre-lock `2007-01-03 .. 2024-12-31` (4,530 trading days / 216 months); Locked 24 months `2025-01-01 .. 2026-12-24` (**NOT OPENED**).
- **Costs:** 5 bps fees + 5 bps slippage = 10 bps per side on every trade (doubled-cost attack = 20 bps/side).
- **Zero Look-Ahead Check:** Verified programmatically (`verify_zero_lookahead = True` at `2020-03-31` and `2024-12-31`).

### Paper-vs-Code Differences Fixed
1. **Excess returns over $r_f$ (MOP Sec. 2.1, 3.2, Eq. 5):** Replaced raw ETF total returns with daily excess returns over Ken French daily RF (FRED `DTB3/100/252` tail fallback) for signal, EWMA volatility, and portfolio returns.
2. **Ex-ante volatility (MOP Sec. 2.4, Eq. 1):** Computed EWMA vol ($\text{com}=60$, annualized by 261) on daily excess returns rather than total returns.
3. **Exact month-end lookback indexing:** Replaced `DateOffset(months=k)` padding with exact month-end trading-day indexing (`ex_idx_me.pct_change(k)`).
4. **Removed un-papered 10x leverage cap:** Dropped `--max-lev 10.0` to match MOP Eq. (5) ($40\% / \sigma^s_t$); observed max single weight = 1.22x, max gross leverage = 4.99x.
5. **Transaction costs:** Raised from 5 bps to `RESEARCH.md`'s 10 bps per side (5 bps fees + 5 bps slippage).
6. **Pre-lock start date:** Moved from `2009-01-01` to `2007-01-01` (first rebalance `2006-12-29`, all 4 asset classes active) so 2008 is genuinely covered (13 ETFs by Jan 2008, all 16 by May 2008).
7. **Locked boundary & metrics:** Added strict pre-lock/locked split, monthly return t-stat, standalone 2008/2020/2022 metrics, and machine-readable output files.

### Pre-Lock Baseline & Key Years (`2007-01-03 .. 2024-12-31`, 10 bps/side)
- **Baseline (12m, 40% vol):** CAGR `4.58%` | Vol `18.15%` | Sharpe `0.34` (monthly `0.34`) | MaxDD `-30.47%` | t-stat `1.46` | Turn `11.7x/yr`
- **2008:** Return `+26.54%` | Vol `25.03%` | Sharpe `1.06` | MaxDD `-15.62%` (253 days)
- **2020:** Return `+13.54%` | Vol `19.77%` | Sharpe `0.74` | MaxDD `-20.27%` (253 days)
- **2022:** Return `+24.68%` | Vol `21.70%` | Sharpe `1.13` | MaxDD `-19.54%` (251 days)

### Pre-Lock Attacks (After Costs)
- **Lookbacks (40% vol, 10 bps/side):**
  - `1m`: CAGR `-4.06%`, Vol `18.00%`, Sharpe `-0.14`, MaxDD `-67.53%`, t-stat `-0.63`, Turn `41.0x` (**FAIL**)
  - `3m`: CAGR `2.06%`, Vol `18.50%`, Sharpe `0.20`, MaxDD `-44.47%`, t-stat `0.85`, Turn `22.6x`
  - `6m`: CAGR `7.49%`, Vol `17.38%`, Sharpe `0.50`, MaxDD `-33.65%`, t-stat `2.19`, Turn `15.9x`
  - `9m`: CAGR `5.22%`, Vol `17.59%`, Sharpe `0.38`, MaxDD `-37.32%`, t-stat `1.64`, Turn `14.1x`
  - `12m`: CAGR `4.58%`, Vol `18.15%`, Sharpe `0.34`, MaxDD `-30.47%`, t-stat `1.46`, Turn `11.7x`
- **Vol targets (12m, 10 bps/side):**
  - `20%`: CAGR `2.66%`, Vol `9.08%`, Sharpe `0.33`, MaxDD `-16.22%`, t-stat `1.47`, Turn `5.7x`
  - `40%`: CAGR `4.58%`, Vol `18.15%`, Sharpe `0.34`, MaxDD `-30.47%`, t-stat `1.46`, Turn `11.7x`
  - `60%`: CAGR `5.72%`, Vol `27.25%`, Sharpe `0.34`, MaxDD `-42.91%`, t-stat `1.45`, Turn `18.1x`
- **Costs doubled (20 bps/side):** CAGR `3.36%`, Vol `18.15%`, Sharpe `0.27`, MaxDD `-31.54%`, t-stat `1.18`, Turn `11.7x` (**PASS**)
- **Drop asset class (12m, 40%, 10 bps/side):**
  - Drop Equities: CAGR `3.59%`, Vol `18.48%`, Sharpe `0.28`, MaxDD `-43.18%`, t-stat `1.18`, Turn `13.5x`
  - Drop Bonds: CAGR `4.18%`, Vol `19.56%`, Sharpe `0.31`, MaxDD `-36.65%`, t-stat `1.34`, Turn `11.2x`
  - Drop Commodities: CAGR `4.23%`, Vol `21.34%`, Sharpe `0.30`, MaxDD `-41.99%`, t-stat `1.30`, Turn `13.4x`
  - Drop Currencies: CAGR `5.44%`, Vol `18.97%`, Sharpe `0.37`, MaxDD `-33.98%`, t-stat `1.68`, Turn `9.1x`
- **Every signal traded 1 day late:** CAGR `3.35%`, Vol `18.16%`, Sharpe `0.27`, MaxDD `-32.47%`, t-stat `1.17`, Turn `11.8x` (**PASS**)
- **4 nearest settings keep >= 50% of baseline Sharpe (0.17):** 9m/40% (0.38), 6m/40% (0.50), 12m/20% (0.33), 12m/60% (0.34) — **PASS**

### Gate & Locked-Window Decision
- Pre-lock monthly t-stat (`1.46`) **failed** `> 2.0` pass bar; 1-month lookback attack **failed** (`-0.14` Sharpe).
- **Locked 24 months (`2025-01-01 .. 2026-12-24`): NOT OPENED.**

### Verdict
`aqr-tsmom | DIES | 0.34 / LOCKED NOT OPENED | -30.47% | 1.46 | Pre-lock t-stat 1.46 < 2.0 & 1m lookback fails (-0.14 Sharpe) after 10 bps/side | Test 6m-12m multi-horizon trend blend & drop FX ETFs`

Pure 12-month AQR TSMOM on 16 US ETFs still delivers strong crisis and macro-trend alpha during major regime shifts—returning +26.54% in 2008 (Sharpe 1.06), +13.54% in 2020 (Sharpe 0.74), and +24.68% in 2022 (Sharpe 1.13) after 10 bps/side costs. However, across the full 18-year pre-lock history (2007–2024, 216 months), its 4.58% CAGR on 18.15% volatility yields only a 0.34 Sharpe and a 1.46 monthly t-stat (failing the >2.0 pass bar), while 11.7x annual turnover and narrow 16-ETF breadth (especially currency ETFs, whose removal lifts Sharpe to 0.37) erode returns during non-trending years. Because the 12-month baseline fails the statistical significance bar and the 1-month lookback collapses to -4.06% CAGR (-0.14 Sharpe, -67.53% MaxDD), the strategy dies pre-lock without opening the 2025–2026 locked window, though the stronger 6-month lookback (0.50 Sharpe, 2.19 t-stat) suggests a multi-horizon trend ensemble on a cleaner ETF universe is worth testing next.
