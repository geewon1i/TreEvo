import pandas as pd
import numpy as np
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
    # Multi-horizon momentum ensemble
    # -----------------------------
    short_mom = close / close.shift(4) - 1
    med_mom = close / close.shift(13) - 1
    long_drift = np.sign(close - close.shift(60))

    # -----------------------------
    # Intra-horizon price path topology
    # -----------------------------
    # Turning point density over last 13 days (local extrema with 2-day lookaround)
    rolling_close = close.rolling(window=5, center=True, min_periods=1)
    local_max = (close == rolling_close.max()) & (close.shift(1) < close) & (close.shift(-1) < close)
    local_min = (close == rolling_close.min()) & (close.shift(1) > close) & (close.shift(-1) > close)
    turning_points = (local_max | local_min).astype(int)
    turning_point_density = turning_points.rolling(window=13, min_periods=1).sum()

    # Fractal dimension proxy: log(range + eps) / log(13)
    eps = 1e-8
    high_13 = high.rolling(window=13, min_periods=1).max()
    low_13 = low.rolling(window=13, min_periods=1).min()
    fractal_dimension = np.log(high_13 - low_13 + eps) / np.log(13)

    # Overnight gap persistence: count of consecutive days where Open != Previous_Close (last 5 days)
    prev_close = close.shift(1)
    gap_occurred = (open_ != prev_close).astype(int)
    # Compute consecutive count ending at each day
    gap_persistence = pd.Series(index=gap_occurred.index, dtype=float)
    current_streak = 0
    for i in range(len(gap_occurred)):
        if gap_occurred.iloc[i] == 1:
            current_streak += 1
        else:
            current_streak = 0
        gap_persistence.iloc[i] = current_streak
    overnight_gap_persistence = gap_persistence.rolling(window=5, min_periods=1).apply(lambda x: x.iloc[-1], raw=False)

    # -----------------------------
    # Liquidity-state modulator
    # -----------------------------
    # Order-flow imbalance: (Vol on up days - Vol on down days) / (High_5d - Low_5d + eps)
    returns_1d = close.pct_change(fill_method=None)
