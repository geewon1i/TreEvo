import pandas as pd
import numpy as np
import numpy as np
import pandas as pd
from scipy.stats import entropy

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

    # 1. 10-day cumulative return from Close
    ret_10d = close / close.shift(10) - 1

    # 2. Behavioral regime detection via 5-day entropy of signed intraday moves
    intraday_range = high - low
    body = (open_ - close).abs() + eps
    move_magnitude = np.log(intraday_range / body + 1)
    move_sign = np.sign(close - open_)
    signed_move = move_sign * move_magnitude

    # Compute entropy over rolling 5-day window
    def rolling_entropy(x):
        if len(x) < 5:
            return np.nan
        # Normalize to probability distribution
        x = np.abs(x) + eps
        p = x / x.sum()
        return entropy(p)

    entropy_5d = signed_move.rolling(window=5, min_periods=1).apply(rolling_entropy, raw=True)

    # Median of entropy over past 30 days
    entropy_median_30d = entropy_5d.rolling(window=30, min_periods=1).median()

    # Regime flag: low entropy = ordered regime
    in_low_regime = entropy_5d < entropy_median_30d

    # Short-term curvature-adjusted momentum
    mom_short = (close - close.shift(3)) - 0.5 * (close.shift(3) - close.shift(6))
    session_bias = (close - (low + open_) / 2) / (high - low + eps)
    factor_low_regime = mom_short * session_bias

    # Else branch: asymmetric persistence and gap-fill urgency
    vol_ma_20 = volume.rolling(window=20, min_periods=1).mean()
    up_days = (close > close.shift(1)) & (volume > vol_ma_20)
    down_days = (close < close.shift(1)) & (volume > vol_ma_20)

    # Count over last N days — use rolling sum with window large enough to capture signal; we use 10 days
    up_count = up_days.rolling(window=10, min_periods=1).sum()
    down_count = down_days.rolling(window=10, min_periods=1).sum()
    persistence = up_count / (down_count + eps)

    # Gap-fill urgency: (Open_t - Close_{t-1}) / (High_t - Low_t)
    overnight_gap = open_ - close.shift(1)
    next_day_range = high - low  # same day's range used as proxy for "next-day" since we cannot look ahead
    gap_urgency = overnight_gap / (next_day_range + eps)

    factor_high_regime = ret_10d * persistence * gap_urgency

    # Combine regimes
    factor = pd.Series(np.where(in_low_regime, factor_low_regime, factor_high_regime), index=df.index)

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
