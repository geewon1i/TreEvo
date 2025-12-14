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

    # Constants
    eps = 1e-8

    # Short-term momentum: 3-day Close return
    short_mom = close.pct_change(periods=3, fill_method=None)

    # Long-term trend: 20-day linear slope of Close
    def rolling_slope(series, window):
        x = np.arange(window)
        x = x - x.mean()
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            return np.dot(x, y) / np.dot(x, x)
        return series.rolling(window=window).apply(slope, raw=False)
    
    long_trend = rolling_slope(close, 20)

    # Regime detector: 5-day average of (High - Low) / (Volume + ε)
    price_range = high - low
    regime_raw = price_range / (volume + eps)
    regime = regime_raw.rolling(window=5, min_periods=1).mean()
    regime_median = regime.rolling(window=30, min_periods=1).median()
    low_regime = regime < regime_median

    # Adjusted momentum for low regime
    overnight_gap = open_ - close.shift(1)
    adjusted_mom = short_mom * (np.abs(open_ - close) + eps) / (price_range + eps)
    overnight_signal = overnight_gap / (price_range + eps)
    low_regime_factor = adjusted_mom + overnight_signal

    # Bullish persistence for high regime
    daily_ret = close.pct_change(fill_method=None)
    pos_ret_mask = daily_ret > 0
    vol_weighted_pos_ret = volume * daily_ret.where(pos_ret_mask, 0)
    bullish_persistence = (
        vol_weighted_pos_ret.rolling(window=5, min_periods=1).sum() /
        (volume.rolling(window=5, min_periods=1).sum() + eps)
    )

    # Bearish urgency for high regime
    down_days = daily_ret <= 0
    close_minus_low = close - low
    bearish_metric = (close_minus_low / (price_range + eps)).where(down_days, np.nan)
    bearish_urgency = (
        bearish_metric.rolling(window=10, min_periods=1)
        .apply(lambda x: x[x.notna()].mean() if x.notna().any() else np.nan, raw=False)
    )
    bearish_urgency = bearish_urgency.fillna(method='ffill').fillna(0.0)

    # Asymmetric trend blend
    asym_blend = (
        bullish_persistence * long_trend -
        bearish_urgency * np.abs(long_trend)
    )

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_regime] = low_regime_factor[low_regime]
    factor[~low_regime] = asym_blend[~low_regime]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
