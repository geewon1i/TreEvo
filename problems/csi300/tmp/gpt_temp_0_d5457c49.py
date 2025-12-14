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

    # 1. Compute 20-day return volatility (not directly used in blending but part of description; we focus on entropy regime)
    log_returns = np.log(close / close.shift(1))
    vol_20 = log_returns.rolling(window=20, min_periods=1).std()

    # 2. Entropy of signed intraday moves over past 15 days
    intraday_move = close - open_
    move_sign = np.sign(intraday_move)
    move_sign = move_sign.replace(0, 1)  # Treat zero moves as positive to avoid zero entropy issues

    # Sliding window entropy over last 15 days
    def entropy_of_series(series):
        if len(series) == 0:
            return np.nan
        values, counts = np.unique(series, return_counts=True)
        probs = counts / len(series)
        entropy = -np.sum(probs * np.log(probs + epsilon))
        return entropy

    entropy_15 = move_sign.rolling(window=15, min_periods=1).apply(entropy_of_series, raw=False)

    # 30-day rolling median of entropy
    entropy_median_30 = entropy_15.rolling(window=30, min_periods=1).median()

    # Regime detection
    low_entropy_regime = entropy_15 < entropy_median_30

    # Branch 1: Low entropy regime
    # Bullish path memory: count consecutive up-days (max 10)
    up_days = (intraday_move > 0).astype(int)
    bullish_memory = up_days.copy()
    for i in range(1, len(up_days)):
        if up_days.iloc[i] == 1:
            bullish_memory.iloc[i] = min(bullish_memory.iloc[i - 1] + 1, 10)
        else:
            bullish_memory.iloc[i] = 0

    # Closing strength ratio
    range_ = high - low + epsilon
    closing_strength = (close - open_) / range_

    # 5-day momentum
    momentum_5 = close.pct_change(periods=5, fill_method=None)

    branch1 = momentum_5 * bullish_memory * closing_strength

    # Branch 2: High entropy regime
    # Bearish exhaustion proxy: down-volume ratio over last 8 days
    down_days = (intraday_move < 0).astype(int)
    down_volume = volume * down_days
    total_volume_8 = volume.rolling(window=8, min_periods=1).sum()
    down_volume_8 = down_volume.rolling(window=8, min_periods=1).sum()
    bearish_exhaustion = down_volume_8 / (total_volume_8 + epsilon)

    # Gap-fill urgency
    gap = open_ - close.shift(1)
    prev_range = high.shift(1) - low.shift(1) + epsilon
    gap_fill_urgency = gap / prev_range
    gap_fill_urgency = gap_fill_urgency.where(gap != 0, 0)

    # 15-day return
    return_15 = close.pct_change(periods=15, fill_method=None)

    branch2 = return_15 * bearish_exhaustion * gap_fill_urgency

    # Soft regime weight
    diff = (entropy_15 - entropy_median_30).abs()
    weight_low = np.exp(-diff)
    weight_high = 1 - weight_low

    factor = weight_low * branch1 + weight_high * branch2
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
