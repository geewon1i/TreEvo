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
    short_term_mom = (close - close.shift(3)) / (close.shift(3) + epsilon)

    # Long-term trend: linear slope over 20 days
    def rolling_slope(series, window):
        x = np.arange(window)
        x = x - x.mean()
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            return np.dot(x, y) / np.dot(x, x)
        return series.rolling(window=window).apply(slope, raw=False)

    long_term_trend = rolling_slope(close, 20)

    # Microstructure regime proxy: avg((High - Low) / (Volume + ε), 5)
    hl_ratio = (high - low) / (volume + epsilon)
    regime_proxy = hl_ratio.rolling(window=5).mean()

    # Median of regime proxy over last 30 days
    regime_median = regime_proxy.rolling(window=30).median()

    # Components for regime < median
    # Adjusted momentum
    price_range = high - low + epsilon
    intraday_move = (open_ - close).abs() + epsilon
    adjusted_momentum = short_term_mom * (intraday_move / price_range)

    # Overnight-intraday bias: (Open - Close[1]) / (High - Low + ε)
    overnight_bias = (open_ - close.shift(1)) / price_range

    # Components for regime >= median
    # Bullish persistence: sum(Volume × max(0, Close - Close[1]), 5) / (sum(Volume, 5) + ε)
    close_diff = close - close.shift(1)
    bullish_vol_weight = volume * np.maximum(0, close_diff)
    bullish_persistence = (
        bullish_vol_weight.rolling(window=5).sum() /
        (volume.rolling(window=5).sum() + epsilon)
    )

    # Bearish urgency: avg(max(0, Close - Low) / (High - Low + ε) on down days, last 10 days)
    intraday_strength = (close - low) / price_range
    down_days = close_diff < 0
    bearish_vals = intraday_strength.where(down_days, np.nan)
    bearish_urgency = bearish_vals.rolling(window=10).mean()

    # Asymmetric trend blend
    asymmetric_blend = (
        bullish_persistence * long_term_trend -
        bearish_urgency * long_term_trend.abs()
    )

    # Regime-adaptive selection
    regime_low = regime_proxy < regime_median
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[regime_low] = adjusted_momentum.loc[regime_low] + overnight_bias.loc[regime_low]
    factor.loc[~regime_low] = asymmetric_blend.loc[~regime_low]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
