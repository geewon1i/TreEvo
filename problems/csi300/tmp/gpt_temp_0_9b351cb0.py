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
    epsilon = 1e-8

    # Intraday and overnight components
    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    intraday_return = (close - open_) / (high - low + epsilon)
    overnight_gap = (open_ - prev_close) / (prev_high - prev_low + epsilon)

    # Volatility regime detection
    intraday_vol = intraday_return.rolling(window=7, min_periods=1).std()
    vol_threshold = intraday_vol.rolling(window=20, min_periods=1).quantile(0.9)
    high_vol_regime = intraday_vol > vol_threshold

    # Volume imbalance proxy
    vol_ma5 = volume.rolling(window=5, min_periods=1).mean()
    volume_imbalance = (volume - vol_ma5) / (vol_ma5 + epsilon)

    # Multi-scale trend alignment (for low-vol regime)
    def rolling_slope(series, window):
        # Compute linear regression slope over rolling window
        x = np.arange(window)
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            return np.polyfit(x, y, 1)[0]
        return series.rolling(window=window).apply(slope, raw=False)

    slope3 = rolling_slope(close, 3)
    slope10 = rolling_slope(close, 10)
    slope30 = rolling_slope(close, 30)

    trend3 = np.sign(slope3)
    trend10 = np.sign(slope10)
    trend30 = np.sign(slope30)

    trend_consensus = trend3 * trend10 * trend30
    low_vol_factor = trend_consensus * intraday_return

    # High-vol regime factor
    high_vol_factor = overnight_gap * (1.0 - np.tanh(volume_imbalance))

    # Combine regimes
    factor = high_vol_regime * high_vol_factor + (~high_vol_regime) * low_vol_factor
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
