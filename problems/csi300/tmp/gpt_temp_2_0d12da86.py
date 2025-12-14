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

    # Short-term momentum: (Close - Close[3]) / Close[3]
    short_mom = (close - close.shift(3)) / (close.shift(3) + epsilon)

    # Long-term trend: slope of Close over 20 days
    def rolling_slope(series, window):
        x = np.arange(window)
        x = x - x.mean()
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            y = y - y.mean()
            return np.dot(x, y) / (np.dot(x, x) + epsilon)
        return series.rolling(window=window).apply(slope, raw=False)

    long_trend = rolling_slope(close, 20)

    # Regime proxy: 5-day avg of (High - Low) / (Volume + ε)
    regime_proxy_raw = (high - low) / (volume + epsilon)
    regime_proxy = regime_proxy_raw.rolling(window=5, min_periods=1).mean()
    regime_median_30 = regime_proxy.rolling(window=30, min_periods=1).median()

    # Conditions
    low_regime = regime_proxy < regime_median_30

    # Adjusted momentum
    price_range = high - low + epsilon
    body_size = (open_ - close).abs() + epsilon
    adj_mom = short_mom * (body_size / price_range)

    # Overnight-intraday signal: (Open - Close[1]) / (High - Low + ε)
    overnight_signal = (open_ - close.shift(1)) / price_range

    # Bullish persistence: sum(Volume × max(0, Close - Close[1]) over last 5 days) / (sum(Volume) + ε)
    close_diff = close - close.shift(1)
    bullish_vol = volume * np.maximum(0, close_diff)
    bullish_persistence = (
        bullish_vol.rolling(window=5, min_periods=1).sum() /
        (volume.rolling(window=5, min_periods=1).sum() + epsilon)
    )

    # Bearish urgency: avg over last 10 down days of max(0, Close - Low) / (High - Low + ε)
    down_days = close_diff < 0
    intraday_support = (close - low).clip(lower=0) / price_range
    # Create a mask for down days in rolling window
    def bearish_avg(series, mask, window):
        def avg_down(vals, mask_vals):
            selected = vals[mask_vals]
            if len(selected) == 0:
                return np.nan
            return selected.mean()
        result = pd.Series(index=series.index, dtype=float)
        for i in range(len(series)):
            start = max(0, i - window + 1)
            vals = series.iloc[start:i+1].values
            mask_vals = mask.iloc[start:i+1].values
            result.iloc[i] = avg_down(vals, mask_vals)
        return result

    bearish_urgency = bearish_avg(intraday_support, down_days, 10)

    # Modulated trend
    mod_trend = (bullish_persistence * long_trend) - (bearish_urgency * long_trend.abs())

    # Combine signals based on regime
    factor = pd.Series(index=df.index, dtype=float)
    factor[low_regime] = adj_mom[low_regime] + overnight_signal[low_regime]
    factor[~low_regime] = mod_trend[~low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
