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

    # Short-term momentum: (Close - Close[3]) / Close[3]
    short_mom = (close - close.shift(3)) / (close.shift(3) + eps)

    # Long-term trend: linear slope of Close over 20 days
    def rolling_slope(x):
        if x.isna().any():
            return np.nan
        y = x.values
        x_vals = np.arange(len(y))
        slope, _ = np.polyfit(x_vals, y, 1)
        return slope

    long_trend = close.rolling(window=20, min_periods=10).apply(rolling_slope, raw=False)

    # Microstructure regime proxy: avg_{5d}[(High - Low) / (Volume + ε)]
    price_range = high - low
    regime_proxy_raw = price_range / (volume + eps)
    regime_proxy = regime_proxy_raw.rolling(window=5, min_periods=1).mean()
    regime_median = regime_proxy.rolling(window=30, min_periods=15).median()

    # Regime condition
    in_low_regime = regime_proxy < regime_median

    # Adjusted momentum components
    intraday_move = (open_ - close).abs() + eps
    price_range_eps = price_range + eps
    adjusted_mom = short_mom * (intraday_move / price_range_eps)
    overnight_gap = (open_ - close.shift(1)) / price_range_eps

    # Bullish volume persistence: sum_{5d}[Volume × max(0, Close - Close[1])] / (sum_{5d} Volume + ε)
    close_diff = close - close.shift(1)
    bullish_vol_component = volume * np.maximum(0, close_diff)
    bullish_persistence = (
        bullish_vol_component.rolling(window=5, min_periods=1).sum() /
        (volume.rolling(window=5, min_periods=1).sum() + eps)
    )

    # Bearish urgency: avg_{last 10 down days}[max(0, Close - Low) / (High - Low + ε)]
    down_days = close_diff < 0
    upside_in_down = np.maximum(0, close - low) / price_range_eps
    # Create a rolling window that only considers last 10 down days
    bearish_urgency = pd.Series(index=close.index, dtype=float)
    for i in range(len(close)):
        # Get up to last 10 down days within past 30 days (to avoid excessive lookback)
        window_start = max(0, i - 30)
        past_down = down_days.iloc[window_start:i+1]
        if past_down.any():
            valid_values = upside_in_down.iloc[window_start:i+1][past_down]
            if len(valid_values) > 0:
                bearish_urgency.iloc[i] = valid_values.tail(10).mean()
            else:
                bearish_urgency.iloc[i] = np.nan
        else:
            bearish_urgency.iloc[i] = np.nan

    # Modulated trend
    modulated_trend = (bullish_persistence * long_trend) - (bearish_urgency.abs() * long_trend.abs())

    # Final factor: combine regime-specific signals
    factor = pd.Series(index=close.index, dtype=float)
    factor[in_low_regime] = adjusted_mom[in_low_regime] + overnight_gap[in_low_regime]
    factor[~in_low_regime] = modulated_trend[~in_low_regime]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
