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
    epsilon = 1e-10

    # 10-day cumulative return from Close
    ret_10 = close.pct_change(10, fill_method=None)

    # Intraday moves (absolute)
    intraday_move = (close - open_).abs()
    # Rolling 5-day sum of absolute intraday moves
    intraday_sum_5 = intraday_move.rolling(window=5, min_periods=1).sum()
    # Avoid division by zero
    intraday_sum_5 = intraday_sum_5.replace(0, epsilon)
    # p_i for entropy: normalized absolute intraday move
    p_i = intraday_move / intraday_sum_5

    # Entropy over last 5 days: -sum(p_i * log(p_i + ε))
    entropy = -(p_i * np.log(p_i + epsilon)).rolling(window=5, min_periods=1).sum()

    # 30-day median of entropy
    entropy_median_30 = entropy.rolling(window=30, min_periods=1).median()

    # Regime detection: low entropy => momentum regime; else => acceleration regime
    low_entropy_regime = entropy < entropy_median_30

    # ---- Momentum regime (low entropy) ----
    # 3-day momentum
    mom_3 = close.pct_change(3, fill_method=None)
    # Closing-range bias: (Close - Low) / (High - Low + ε)
    range_bias = (close - low) / (high - low + epsilon)
    factor_mom = mom_3 * range_bias

    # ---- Acceleration regime (high entropy) ----
    # Compute return slopes: linear regression slope of cumulative returns
    def rolling_slope(series, window):
        # Compute rolling slope via covariance/variance
        x = np.arange(window)
        x_demeaned = x - x.mean()
        def slope(y):
            if len(y) != window or y.isna().any():
                return np.nan
            y_demeaned = y - y.mean()
            return np.dot(x_demeaned, y_demeaned) / np.dot(x_demeaned, x_demeaned)
        return series.rolling(window=window).apply(slope, raw=False)

    cumret = np.log(close).fillna(method='ffill')
    slope_5 = rolling_slope(cumret, 5)
    slope_20 = rolling_slope(cumret, 20)
    accel_contrast = slope_5 - slope_20

    # Volume-weighted bullish persistence
    bullish_strength = volume * ((close > open_).astype(float)) * (close - open_)
    bullish_persistence = (
        bullish_strength.rolling(window=10, min_periods=1).sum() /
        (volume.rolling(window=10, min_periods=1).sum() + epsilon)
    )

    factor_accel = ret_10 * accel_contrast * bullish_persistence

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_entropy_regime] = factor_mom[low_entropy_regime]
    factor[~low_entropy_regime] = factor_accel[~low_entropy_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
