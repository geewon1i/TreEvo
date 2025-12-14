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

    # Short-term momentum: 3-day Close return
    short_mom = close.pct_change(periods=3, fill_method=None)

    # Long-term trend: 20-day linear slope of Close
    def rolling_slope(series, window):
        x = np.arange(window)
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            return np.polyfit(x, y, 1)[0]
        return series.rolling(window=window).apply(slope, raw=False)

    long_trend = rolling_slope(close, 20)

    # Microstructure regime proxy: 5-day avg of (High - Low) / (Volume + ε)
    price_range = high - low
    regime_proxy_raw = price_range / (volume + epsilon)
    regime_proxy = regime_proxy_raw.rolling(window=5, min_periods=1).mean()
    regime_median = regime_proxy.rolling(window=30, min_periods=1).median()

    # Regime condition
    in_low_regime = regime_proxy < regime_median

    # Adjusted momentum and overnight gap for low regime
    abs_oc = (open_ - close).abs()
    adjusted_mom = short_mom * (abs_oc + epsilon) / (price_range + epsilon)
    prev_close = close.shift(1)
    overnight_gap = (open_ - prev_close) / (price_range + epsilon)

    # Bullish volume confirmation: sum(Volume * I[Close > Open]) over last 5 days / (sum(Volume) + ε)
    bullish_mask = (close > open_).astype(float)
    bullish_volume = (volume * bullish_mask).rolling(window=5, min_periods=1).sum()
    total_volume_5d = volume.rolling(window=5, min_periods=1).sum()
    bullish_vol_conf = bullish_volume / (total_volume_5d + epsilon)

    # Bearish urgency proxy: avg(max(0, Close - Low) / (High - Low + ε)) over days where Close < Open in last 10 days
    bearish_mask = close < open_
    upside_move = (close - low).clip(lower=0)
    urgency_raw = upside_move / (price_range + epsilon)
    urgency_masked = urgency_raw.where(bearish_mask, np.nan)
    bearish_urgency = urgency_masked.rolling(window=10, min_periods=1).mean()

    # Modulated trend
    modulated_trend = (bullish_vol_conf * long_trend) - (bearish_urgency * long_trend.abs())

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[in_low_regime] = adjusted_mom[in_low_regime] + overnight_gap[in_low_regime]
    factor[~in_low_regime] = modulated_trend[~in_low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
