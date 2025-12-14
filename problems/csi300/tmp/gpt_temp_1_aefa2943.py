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
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            return np.polyfit(x, y, 1)[0]
        return series.rolling(window=window).apply(slope, raw=False)
    
    long_trend = rolling_slope(close, 20)

    # Microstructure regime proxy: 5-day avg of (High - Low) / (Volume + ε)
    hl_range = high - low
    regime_proxy = (hl_range / (volume + eps)).rolling(window=5, min_periods=1).mean()
    regime_median = regime_proxy.rolling(window=30, min_periods=1).median()

    # PrevClose for overnight gap
    prev_close = close.shift(1)

    # Branch: Regime-adaptive logic
    in_low_regime = regime_proxy < regime_median

    # --- Low regime branch ---
    # Adjusted momentum
    price_diff = (open_ - close).abs() + eps
    adj_mom = short_mom * (price_diff / (hl_range + eps))

    # Overnight gap factor
    overnight_gap = (open_ - prev_close) / (hl_range + eps)
    signal_low_regime = adj_mom + 0.5 * overnight_gap

    # --- High regime branch ---
    # Bullish volume confirmation: sum(Volume * pos daily returns) / (sum(Volume) + ε)
    daily_ret = close.pct_change(fill_method=None)
    pos_ret_mask = daily_ret > 0
    vol_weighted_pos_ret = (volume * daily_ret.where(pos_ret_mask, 0)).rolling(window=5, min_periods=1).sum()
    total_vol_5d = volume.rolling(window=5, min_periods=1).sum()
    bullish_confirm = vol_weighted_pos_ret / (total_vol_5d + eps)

    # Bearish pressure: average over last 10 down days of max(0, Close - Low) / (High - Low + ε)
    down_days = daily_ret < 0
    close_low_ratio = (close - low).clip(lower=0) / (hl_range + eps)
    # Create a helper series that is NaN on up days to ignore them in rolling mean
    bearish_series = close_low_ratio.where(down_days, np.nan)
    # Rolling mean over last 10 observations, but only counting down days (min_periods=1)
    bearish_pressure = bearish_series.rolling(window=10, min_periods=1).mean()
    # Where there were no down days in the window, set to 0
    bearish_pressure = bearish_pressure.fillna(0.0)

    signal_high_regime = (bullish_confirm * long_trend) - (bearish_pressure * long_trend.abs())

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[in_low_regime] = signal_low_regime[in_low_regime]
    factor[~in_low_regime] = signal_high_regime[~in_low_regime]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
