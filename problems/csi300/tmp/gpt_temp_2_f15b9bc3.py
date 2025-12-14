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
    # Compute short-term price trend strength: 5-day slope of log(Close)
    log_close = np.log(close)
    def rolling_slope(series, window):
        # Use least squares to compute rolling slope without look-ahead
        x = np.arange(window)
        x_mean = (window - 1) / 2.0
        x_centered = x - x_mean
        denom = np.sum(x_centered ** 2)
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            y_centered = y - np.mean(y)
            return np.dot(x_centered, y_centered) / denom
        return series.rolling(window=window).apply(slope, raw=False)
    
    short_term_slope = rolling_slope(log_close, 5)

    # Compute long-term price trend direction: 60-day cumulative return
    long_term_return = close.pct_change(periods=60, fill_method=None)
    long_term_positive = long_term_return > 0

    # Assess intraday liquidity stability: 10-day coefficient of variation of Volume
    vol_rolling_mean = volume.rolling(window=10).mean()
    vol_rolling_std = volume.rolling(window=10).std()
    cv_volume = vol_rolling_std / vol_rolling_mean
    # Invert to proxy for reliable price discovery; handle division by zero
    cv_volume.replace([np.inf, -np.inf], np.nan, inplace=True)
    liquidity_stability = 1.0 / (1.0 + cv_volume)  # Bounded in (0,1]

    # Combine signals through conditional interaction
    factor = pd.Series(np.nan, index=df.index, dtype=float)
    # Where long-term trend is positive
    long_up = long_term_positive & (~short_term_slope.isna()) & (~liquidity_stability.isna())
    factor.loc[long_up] = short_term_slope.loc[long_up] * (1.0 + liquidity_stability.loc[long_up])
    # Where long-term trend is not positive
    long_down = (~long_term_positive) & (~short_term_slope.isna()) & (~liquidity_stability.isna())
    factor.loc[long_down] = short_term_slope.loc[long_down] * (1.0 - liquidity_stability.loc[long_down])

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
