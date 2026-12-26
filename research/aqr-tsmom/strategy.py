"""Rebuilt AQR Time Series Momentum (Moskowitz, Ooi, Pedersen 2012) for RESEARCH.md.

Implements Moskowitz, Ooi, & Pedersen (2012), Journal of Financial Economics 104(2), 228-250
on the 16 US ETF proxies for futures (Equities, Bonds, Commodities, Currencies) with:
  - Daily excess returns over the risk-free rate (Ken French daily RF, FRED DTB3 fallback)
  - Ex-ante EWMA volatility on daily excess returns, center of mass = 60 days, annualized by 261 (Eq. 1)
  - Exact month-end k-month cumulative excess return signal: sign(r^s_{t-k, t}) (Section 3.2 & Eq. 5)
  - Position sizing 40% / sigma^s_t with NO un-papered leverage cap (Eq. 5)
  - Equal-weighted 1/S_t across all available instruments at month-end t (Eq. 6)
  - Monthly rebalancing, zero look-ahead (verified by causality test)
  - RESEARCH.md transaction costs: 5 bps fees + 5 bps slippage = 10 bps per side on every trade
  - Strict locked 24-month out-of-sample boundary (PRELOCK <= 2024-12-31; LOCKED = 2025-01-01..2026-12-24)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "strategies"))

from _lib import data  # noqa: E402
from _lib.universes import TREND_ETFS  # noqa: E402

ASSET_CLASSES: dict[str, list[str]] = {
    "Equities": ["SPY", "EFA", "EEM", "IWM"],
    "Bonds": ["TLT", "IEF"],
    "Commodities": ["GLD", "SLV", "USO", "UNG", "DBA"],
    "Currencies": ["FXE", "FXY", "FXB", "FXA", "FXC"],
}

# Locked 24-month boundary (last available data date: 2026-12-24)
PRELOCK_START = "2007-01-01"   # First month where all 4 asset classes have >=1 ETF with 12m lookback
PRELOCK_END = "2024-12-31"     # Last pre-lock trading day (18 full years = 216 months)
LOCKED_START = "2025-01-01"    # First day of locked 24 months
LOCKED_END = "2026-12-24"      # Last day of locked 24 months

OUT_DIR = Path(__file__).resolve().parent / "out"


def load_data(tickers: list[str] | None = None, fetch_start: str = "1993-01-01") -> tuple[pd.DataFrame, pd.Series]:
    """Load daily adjusted ETF prices and daily risk-free rate (Ken French RF + FRED DTB3 tail)."""
    tick = list(TREND_ETFS if tickers is None else tickers)
    px = data.prices(tick, fetch_start)
    px = px.loc[:LOCKED_END]

    rf_kf = data.ken_french("F-F_Research_Data_Factors_daily_CSV.zip")["RF"]
    dtb3 = data.fred("DTB3") / 100.0 / 252.0

    idx = px.index
    rf = rf_kf.reindex(idx)
    missing = rf.isna()
    if missing.any():
        dtb3_aligned = dtb3.reindex(idx.union(dtb3.index)).ffill().reindex(idx)
        rf = rf.fillna(dtb3_aligned).ffill().fillna(0.0)
    rf.name = "RF"
    return px, rf


def compute_excess_returns(px: pd.DataFrame, rf: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily excess returns and cumulative excess return index for each instrument."""
    tot_rets = px.pct_change(fill_method=None)
    ex_rets = tot_rets.sub(rf, axis=0)
    # Build cumulative excess return index starting at 1.0 on each ticker's first valid price date
    ex_idx = pd.DataFrame(np.nan, index=px.index, columns=px.columns, dtype=float)
    for col in px.columns:
        valid = px[col].dropna()
        if valid.empty:
            continue
        first_dt = valid.index[0]
        r = ex_rets.loc[first_dt:, col].copy()
        r.iloc[0] = 0.0
        ex_idx.loc[first_dt:, col] = (1.0 + r.fillna(0.0)).cumprod()
        ex_idx.loc[px[col].isna(), col] = np.nan
    return ex_rets, ex_idx


def ex_ante_vol(ex_rets: pd.DataFrame, com: int = 60, ppy: int = 261) -> pd.DataFrame:
    """MOP (2012) Eq. (1): EWMA annualized volatility on daily excess returns, center of mass = 60d."""
    return np.sqrt(ex_rets.ewm(com=com, min_periods=com).var(bias=True) * ppy)


def compute_target_weights(
    ex_rets: pd.DataFrame,
    ex_idx: pd.DataFrame,
    lookback_months: int = 12,
    target_vol: float = 0.40,
    com: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute month-end target weights per MOP (2012) Eq. (5)-(6).

    Strictly uses data up to and including each month-end date m.
    Returns (weights_me, signal_me, vol_me) indexed by month-end trading dates.
    """
    me = data.month_ends(ex_idx.index)
    vol_daily = ex_ante_vol(ex_rets, com=com, ppy=261)

    ex_idx_me = ex_idx.reindex(me)
    vol_me = vol_daily.reindex(me)

    # Exact k-month cumulative excess return from month-end (m - k) to month-end m
    lb_ret = ex_idx_me.pct_change(periods=lookback_months, fill_method=None)
    sig = np.sign(lb_ret)
    sig = sig.where(lb_ret.notna())

    # MOP Eq. (5): 40% / sigma^s_t (no arbitrary leverage cap)
    safe_vol = vol_me.where(vol_me > 1e-8)
    size = target_vol / safe_vol
    raw_w = sig * size

    # MOP Eq. (6): equal-weighted 1 / S_t across instruments available at month-end t
    s_t = raw_w.notna().sum(axis=1).replace(0, np.nan)
    w_me = raw_w.div(s_t, axis=0)
    return w_me, sig, vol_me


def run_backtest(
    ex_rets: pd.DataFrame,
    w_me: pd.DataFrame,
    eval_start: str,
    eval_end: str,
    cost_bps: float = 10.0,
    delay_days: int = 0,
) -> dict:
    """Simulate monthly-rebalanced TSMOM excess-return portfolio with daily drift and costs.

    Conventions (zero look-ahead):
      - Target weights W[d] are computed strictly from data <= close of month-end d.
      - With delay_days=0: rebalance executes at close of d; new weights earn returns starting d+1.
      - With delay_days=1: rebalance executes at close of d+1; new weights earn returns starting d+2.
      - Transaction cost (cost_bps per side per dollar traded) is charged on the first day the new
        weights are held (exec_idx + 1), so costs align with the holding month and never create
        a spurious 1-day month before eval_start.
    """
    idx = ex_rets.index
    cols = list(ex_rets.columns)
    R = ex_rets[cols].fillna(0.0).values
    w_aligned = w_me.reindex(columns=cols).fillna(0.0)

    pos = {d: i for i, d in enumerate(idx)}
    start_ts = pd.Timestamp(eval_start)
    end_ts = pd.Timestamp(eval_end)

    # Map execution bar index -> target weights
    reb_map: dict[int, np.ndarray] = {}
    for d in w_aligned.index:
        if d not in pos:
            continue
        exec_i = pos[d] + delay_days
        if exec_i + 1 >= len(idx):
            continue
        first_hold_dt = idx[exec_i + 1]
        if first_hold_dt < start_ts or first_hold_dt > end_ts:
            # Allow the immediately preceding rebalance before start_ts if delay_days shifts into window
            continue
        reb_map[exec_i] = w_aligned.loc[d].values

    # Ensure we also pick up the rebalance whose holding period starts on the very first day >= start_ts
    # (already covered above because for eval_start=2007-01-01, d=2006-12-29 has first_hold_dt=2007-01-03)
    if not reb_map:
        raise ValueError(f"No rebalances found for window {eval_start}..{eval_end}")

    first_exec = min(reb_map)
    last_hold_pos = int(np.searchsorted(idx, end_ts, side="right") - 1)

    w = np.zeros(len(cols), dtype=float)
    out = np.full(len(idx), np.nan, dtype=float)
    traded_total = 0.0
    cost_rate = cost_bps / 1e4
    max_gross_lev = 0.0
    max_single_w = 0.0

    for i in range(first_exec, last_hold_pos):
        t_cost = 0.0
        if i in reb_map:
            new_w = reb_map[i]
            turnover_step = float(np.abs(new_w - w).sum())
            traded_total += turnover_step
            t_cost = turnover_step * cost_rate
            w = new_w.copy()
            gross_lev = float(np.abs(w).sum())
            if gross_lev > max_gross_lev:
                max_gross_lev = gross_lev
            sw = float(np.abs(w).max()) if len(w) else 0.0
            if sw > max_single_w:
                max_single_w = sw

        r_next = R[i + 1]
        pr = float(w @ r_next)
        net_r = pr - t_cost
        out[i + 1] = net_r
        # Drift weights by asset excess return relative to portfolio excess return
        denom = 1.0 + pr
        if denom > 1e-9:
            w = w * (1.0 + r_next) / denom

    daily = pd.Series(out, index=idx).dropna()
    daily = daily.loc[(daily.index >= start_ts) & (daily.index <= end_ts)]

    years = len(daily) / 252.0
    ann_turnover = traded_total / max(years, 1e-9)

    return {
        "daily": daily,
        "metrics": compute_metrics(daily, ann_turnover),
        "max_gross_lev": max_gross_lev,
        "max_single_w": max_single_w,
    }


def compute_metrics(daily: pd.Series, ann_turnover: float | None = None) -> dict:
    """Compute CAGR, annualized vol, Sharpe, MaxDD, and monthly return t-stat."""
    r = daily.dropna()
    if len(r) < 20:
        return {"error": "too_few_days", "days": int(len(r))}
    eq = (1.0 + r).cumprod()
    years = len(r) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(r.std(ddof=1) * np.sqrt(252.0))
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(252.0)) if r.std(ddof=1) > 0 else float("nan")
    maxdd = float((eq / eq.cummax() - 1.0).min())

    monthly = (1.0 + r).resample("ME").prod() - 1.0
    n_months = len(monthly)
    m_mean = float(monthly.mean())
    m_std = float(monthly.std(ddof=1))
    t_stat = float(m_mean / (m_std / np.sqrt(n_months))) if (n_months > 1 and m_std > 0) else float("nan")
    m_sharpe = float(m_mean / m_std * np.sqrt(12.0)) if m_std > 0 else float("nan")

    return {
        "start": str(r.index[0].date()),
        "end": str(r.index[-1].date()),
        "days": int(len(r)),
        "months": int(n_months),
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "monthly_sharpe": m_sharpe,
        "maxdd": maxdd,
        "t_stat": t_stat,
        "mean_monthly_ret": m_mean,
        "std_monthly_ret": m_std,
        "turnover_yr": float(ann_turnover) if ann_turnover is not None else None,
        "cum_return": float(eq.iloc[-1] - 1.0),
    }


def year_metrics(daily: pd.Series, year: int) -> dict:
    """Compute standalone calendar-year return, vol, Sharpe, and intra-year MaxDD."""
    r = daily.loc[daily.index.year == year].dropna()
    if r.empty:
        return {"year": year, "error": "no_data"}
    eq = (1.0 + r).cumprod()
    tot_ret = float(eq.iloc[-1] - 1.0)
    vol = float(r.std(ddof=1) * np.sqrt(252.0))
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(252.0)) if r.std(ddof=1) > 0 else float("nan")
    maxdd = float((eq / eq.cummax() - 1.0).min())
    return {
        "year": year,
        "days": int(len(r)),
        "return": tot_ret,
        "vol": vol,
        "sharpe": sharpe,
        "maxdd": maxdd,
    }


def verify_zero_lookahead(px: pd.DataFrame, rf: pd.Series, probe_date: str = "2020-03-31") -> bool:
    """Unit test: perturb all prices & RF strictly after probe_date; weights at probe_date must be identical."""
    ex1, idx1 = compute_excess_returns(px, rf)
    w1, _, _ = compute_target_weights(ex1, idx1, lookback_months=12, target_vol=0.40)

    px_mod = px.copy()
    rf_mod = rf.copy()
    rng = np.random.default_rng(42)
    after = px_mod.index > pd.Timestamp(probe_date)
    px_mod.loc[after] = px_mod.loc[after] * rng.uniform(0.5, 1.5, size=px_mod.loc[after].shape)
    rf_mod.loc[after] = rf_mod.loc[after] + 0.01

    ex2, idx2 = compute_excess_returns(px_mod, rf_mod)
    w2, _, _ = compute_target_weights(ex2, idx2, lookback_months=12, target_vol=0.40)

    d = pd.Timestamp(probe_date)
    diff = (w1.loc[:d].fillna(0.0) - w2.loc[:d].fillna(0.0)).abs().max().max()
    if diff > 1e-12:
        raise AssertionError(f"LOOK-AHEAD DETECTED at {probe_date}: max weight diff = {diff}")
    return True


def run_all_research(unlock: bool = False) -> dict:
    """Execute pre-lock TEST, all 5 ATTACKs, and conditionally LOCKED 24 months."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    px, rf = load_data()

    # 1. Verify zero look-ahead
    verify_zero_lookahead(px, rf, "2020-03-31")
    verify_zero_lookahead(px, rf, PRELOCK_END)

    ex_rets, ex_idx = compute_excess_returns(px, rf)

    # 2. Pre-lock baseline TEST (12m lookback, 40% target vol, 10 bps/side, delay=0)
    w_base, sig_base, vol_base = compute_target_weights(ex_rets, ex_idx, lookback_months=12, target_vol=0.40)
    base_res = run_backtest(ex_rets, w_base, PRELOCK_START, PRELOCK_END, cost_bps=10.0, delay_days=0)
    base_m = base_res["metrics"]

    # Standalone 2008, 2020, 2022 lines
    key_years = {str(y): year_metrics(base_res["daily"], y) for y in (2008, 2020, 2022)}

    # Active instrument counts at key dates
    active_counts = {
        "2006-12-29": int(w_base.loc["2006-12-29"].notna().sum()),
        "2007-12-31": int(w_base.loc["2007-12-31"].notna().sum()),
        "2008-04-30": int(w_base.loc["2008-04-30"].notna().sum()),
        "2024-11-29": int(w_base.loc["2024-11-29"].notna().sum()),
    }

    # 3. ATTACK 1: Lookbacks of 1, 3, 6, 9, 12 months
    attack_lookbacks = {}
    for lb in (1, 3, 6, 9, 12):
        w_lb, _, _ = compute_target_weights(ex_rets, ex_idx, lookback_months=lb, target_vol=0.40)
        res_lb = run_backtest(ex_rets, w_lb, PRELOCK_START, PRELOCK_END, cost_bps=10.0, delay_days=0)
        attack_lookbacks[f"{lb}m"] = res_lb["metrics"]

    # 4. ATTACK 2: Vol targets of 20%, 40%, 60%
    attack_vol_targets = {}
    for vt in (0.20, 0.40, 0.60):
        w_vt, _, _ = compute_target_weights(ex_rets, ex_idx, lookback_months=12, target_vol=vt)
        res_vt = run_backtest(ex_rets, w_vt, PRELOCK_START, PRELOCK_END, cost_bps=10.0, delay_days=0)
        attack_vol_targets[f"{int(vt*100)}%"] = res_vt["metrics"]

    # 5. ATTACK 3: Costs doubled (20 bps/side = 10 bps fees + 10 bps slippage)
    res_2x = run_backtest(ex_rets, w_base, PRELOCK_START, PRELOCK_END, cost_bps=20.0, delay_days=0)
    attack_costs_doubled = res_2x["metrics"]

    # 6. ATTACK 4: Each asset class removed one at a time
    attack_drop_class = {}
    for cls_name, cls_tickers in ASSET_CLASSES.items():
        keep = [t for t in TREND_ETFS if t not in cls_tickers]
        ex_sub = ex_rets[keep]
        idx_sub = ex_idx[keep]
        w_sub, _, _ = compute_target_weights(ex_sub, idx_sub, lookback_months=12, target_vol=0.40)
        res_sub = run_backtest(ex_sub, w_sub, PRELOCK_START, PRELOCK_END, cost_bps=10.0, delay_days=0)
        attack_drop_class[f"drop_{cls_name}"] = res_sub["metrics"]

    # 7. ATTACK 5: Every signal traded one day late (delay_days=1)
    res_late = run_backtest(ex_rets, w_base, PRELOCK_START, PRELOCK_END, cost_bps=10.0, delay_days=1)
    attack_one_day_late = res_late["metrics"]

    # 8. Evaluate PASS BAR & ATTACKS on pre-lock history
    base_sharpe = base_m["sharpe"]
    # 4 nearest settings around (12m, 40%): lookbacks 9m & 6m (at 40%), vol targets 20% & 60% (at 12m)
    nearest_4 = {
        "lb_9m_vol_40%": attack_lookbacks["9m"]["sharpe"],
        "lb_6m_vol_40%": attack_lookbacks["6m"]["sharpe"],
        "lb_12m_vol_20%": attack_vol_targets["20%"]["sharpe"],
        "lb_12m_vol_60%": attack_vol_targets["60%"]["sharpe"],
    }
    nearest_4_pass = all(s >= 0.5 * base_sharpe for s in nearest_4.values()) if base_sharpe > 0 else False
    t_stat_pass = base_m["t_stat"] > 2.0
    costs_2x_pass = attack_costs_doubled["cagr"] > 0 and attack_costs_doubled["sharpe"] > 0
    all_lookbacks_pos = all(m["sharpe"] > 0 for m in attack_lookbacks.values())
    drop_class_pos = all(m["sharpe"] > 0 for m in attack_drop_class.values())
    one_day_late_pass = attack_one_day_late["sharpe"] > 0 and attack_one_day_late["sharpe"] >= 0.5 * base_sharpe

    prelock_all_pass = bool(
        t_stat_pass
        and costs_2x_pass
        and nearest_4_pass
        and all_lookbacks_pos
        and drop_class_pos
        and one_day_late_pass
    )

    locked_res = None
    full_res = None
    if unlock and prelock_all_pass:
        locked_bt = run_backtest(ex_rets, w_base, LOCKED_START, LOCKED_END, cost_bps=10.0, delay_days=0)
        locked_res = locked_bt["metrics"]
        full_bt = run_backtest(ex_rets, w_base, PRELOCK_START, LOCKED_END, cost_bps=10.0, delay_days=0)
        full_res = full_bt["metrics"]

    results = {
        "config": {
            "tickers": TREND_ETFS,
            "prelock_start": PRELOCK_START,
            "prelock_end": PRELOCK_END,
            "locked_start": LOCKED_START,
            "locked_end": LOCKED_END,
            "cost_bps_per_side": 10.0,
            "lookback_months": 12,
            "target_vol": 0.40,
            "vol_com_days": 60,
            "vol_annualization": 261,
            "max_lev_cap": None,
            "zero_lookahead_verified": True,
        },
        "active_counts": active_counts,
        "prelock_baseline": base_m,
        "prelock_leverage": {
            "max_gross_lev": base_res["max_gross_lev"],
            "max_single_w": base_res["max_single_w"],
        },
        "key_years": key_years,
        "attacks": {
            "lookbacks": attack_lookbacks,
            "vol_targets": attack_vol_targets,
            "costs_doubled_20bps": attack_costs_doubled,
            "drop_asset_class": attack_drop_class,
            "one_day_late": attack_one_day_late,
        },
        "gate_checks": {
            "prelock_t_stat_gt_2": t_stat_pass,
            "costs_doubled_positive": costs_2x_pass,
            "nearest_4_sharpes": nearest_4,
            "nearest_4_keep_half_sharpe": nearest_4_pass,
            "all_lookbacks_positive": all_lookbacks_pos,
            "all_drop_class_positive": drop_class_pos,
            "one_day_late_holds": one_day_late_pass,
            "prelock_all_pass": prelock_all_pass,
        },
        "locked_24m": locked_res,
        "full_history": full_res,
    }

    # Save machine-readable JSON and human-readable summary
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    base_res["daily"].to_csv(OUT_DIR / "prelock_daily_returns.csv", header=["excess_return"])
    write_summary_txt(results, OUT_DIR / "summary.txt")
    return results


def _fmt_row(label: str, m: dict) -> str:
    return (
        f"{label:24s} | CAGR {m['cagr']*100:6.2f}% | Vol {m['vol']*100:5.2f}% | "
        f"Sharpe {m['sharpe']:5.2f} | MaxDD {m['maxdd']*100:7.2f}% | "
        f"t-stat {m['t_stat']:5.2f} | Turn {m['turnover_yr']:5.1f}x"
    )


def write_summary_txt(res: dict, path: Path) -> None:
    lines = []
    lines.append("PERSISTENT RUN 1: AQR TIME SERIES MOMENTUM (MOP 2012 REBUILD)")
    lines.append(f"Pre-lock window : {res['config']['prelock_start']} .. {res['config']['prelock_end']} (10 bps/side)")
    lines.append(f"Locked window   : {res['config']['locked_start']} .. {res['config']['locked_end']} (24 months)")
    lines.append(f"Zero look-ahead : {res['config']['zero_lookahead_verified']}")
    lines.append(f"Active ETFs     : {res['active_counts']}")
    lines.append(f"Max leverage    : gross={res['prelock_leverage']['max_gross_lev']:.2f}x, single={res['prelock_leverage']['max_single_w']:.2f}x")
    lines.append("")
    lines.append("=== PRE-LOCK BASELINE (12m, 40% vol, 10 bps/side) ===")
    lines.append(_fmt_row("Baseline (12m, 40%)", res["prelock_baseline"]))
    lines.append("")
    lines.append("=== KEY YEARS (PRE-LOCK) ===")
    for yr in ("2008", "2020", "2022"):
        y = res["key_years"][yr]
        lines.append(
            f"{yr:24s} | Return {y['return']*100:6.2f}% | Vol {y['vol']*100:5.2f}% | "
            f"Sharpe {y['sharpe']:5.2f} | MaxDD {y['maxdd']*100:7.2f}% | Days {y['days']}"
        )
    lines.append("")
    lines.append("=== ATTACK 1: LOOKBACKS (1, 3, 6, 9, 12m) ===")
    for k, m in res["attacks"]["lookbacks"].items():
        lines.append(_fmt_row(f"Lookback {k}", m))
    lines.append("")
    lines.append("=== ATTACK 2: VOL TARGETS (20%, 40%, 60%) ===")
    for k, m in res["attacks"]["vol_targets"].items():
        lines.append(_fmt_row(f"Vol target {k}", m))
    lines.append("")
    lines.append("=== ATTACK 3: COSTS DOUBLED (20 bps/side) ===")
    lines.append(_fmt_row("Costs 20 bps/side", res["attacks"]["costs_doubled_20bps"]))
    lines.append("")
    lines.append("=== ATTACK 4: DROP ASSET CLASS ===")
    for k, m in res["attacks"]["drop_asset_class"].items():
        lines.append(_fmt_row(k, m))
    lines.append("")
    lines.append("=== ATTACK 5: SIGNAL TRADED 1 DAY LATE ===")
    lines.append(_fmt_row("1-day late", res["attacks"]["one_day_late"]))
    lines.append("")
    lines.append("=== GATE CHECKS (PRE-LOCK) ===")
    for k, v in res["gate_checks"].items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    if res["locked_24m"] is not None:
        lines.append("=== LOCKED 24 MONTHS (OPENED ONCE) ===")
        lines.append(_fmt_row("Locked 2025-2026", res["locked_24m"]))
        lines.append(_fmt_row("Full 2007-2026", res["full_history"]))
    else:
        lines.append("=== LOCKED 24 MONTHS: NOT OPENED (FAILED PRE-LOCK GATE/ATTACKS) ===")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--unlock", action="store_true", help="Open locked 24 months ONLY if every pre-lock attack passes")
    args = p.parse_args()
    res = run_all_research(unlock=args.unlock)
    print((OUT_DIR / "summary.txt").read_text())


if __name__ == "__main__":
    main()
