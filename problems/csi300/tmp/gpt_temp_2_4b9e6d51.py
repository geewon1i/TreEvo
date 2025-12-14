import pandas as pd
import numpy as np
import numpy as np
import pandas as pd

def heuristics_v2(df: pd.DataFrame) -> pd.Series:
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df.get("volume", pd.Series(index=df.index, dtype=float)).astype(float)
    amount = df.get("amount", pd.Series(index=df.index, dtype=float)).astype(float)

    # Pre-clean inputs
    close.ffill(inplace=True); open_.ffill(inplace=True)
    high.ffill(inplace=True);  low.ffill(inplace=True)
    volume.ffill(inplace=True); amount.ffill(inplace=True)

    # -----------------------------
    # Construct the alpha factor
    # Step 1: 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1.0

    # Step 2: Estimate Hurst exponent via rescaled range (R/S) on log prices over 10-day windows
    log_price = np.log(close)
    window_hurst = 10
    min_periods = 5

    def hurst_rs(ts):
        if len(ts) < min_periods or ts.isna().any():
            return np.nan
        ts = ts.dropna()
        n = len(ts)
        if n < 2:
            return np.nan
        # Mean-adjusted series
        mean_ts = ts.mean()
        cum_dev = (ts - mean_ts).cumsum()
        r = cum_dev.max() - cum_dev.min()
        s = ts.std(ddof=1)
        if s == 0:
            return np.nan
        rs = r / s
        hurst = np.log(rs) / np.log(n)
        return hurst

    hurst_series = log_price.rolling(window=window_hurst, min_periods=min_periods).apply(hurst_rs, raw=False)

    # Step 3: Morning-afternoon dominance ratio over last 3 days
    epsilon = 1e-8
    intraday_ratio = (close - open_) / (high - low + epsilon)
    ma_ratio = intraday_ratio.rolling(window=3, min_periods=1).mean()

    # Step 4: 5-day momentum
    mom_5 = close / close.shift(5) - 1.0

    # Step 5: Overnight drift resilience score over past 10 days
    overnight_gap = (open_ - close.shift(1)).abs()
    prev_range = high.shift(1) - low.shift(1)
    resilient_flag = (overnight_gap < 0.5 * prev_range)
    overnight_resilience = resilient_flag.rolling(window=10, min_periods=1).mean()

    # Step 6: Regime-modulated factor
    factor = pd.Series(np.nan, index=df.index, dtype=float)

    anti_persistent_mask = (hurst_series < 0.5)
    persistent_mask = ~anti_persistent_mask

    factor[anti_persistent_mask] = (mom_5 * ma_ratio)[anti_persistent_mask]
    factor[persistent_mask] = (ret_20 * overnight_resilience)[persistent_mask]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
