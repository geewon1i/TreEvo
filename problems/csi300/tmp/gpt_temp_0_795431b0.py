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

    # 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1

    # Log returns for short-term dispersion
    log_ret = np.log(close / close.shift(1))
    short_dispersion = log_ret.rolling(window=3, min_periods=1).std()

    # Long-term path roughness
    high_20 = high.rolling(window=20, min_periods=1).max()
    low_20 = low.rolling(window=20, min_periods=1).min()
    close_20 = close.shift(0)  # current close
    open_20 = open_.shift(19)  # open 20 days ago
    path_roughness = (high_20 - low_20) / (close_20 - open_20 + epsilon)

    # Regime condition
    regime_condition = short_dispersion < path_roughness

    # Acceleration signal components
    ret_5 = close / close.shift(5) - 1
    ret_10 = close / close.shift(10) - 1
    acceleration_signal = ret_5 - ret_10

    # Intraday dominance
    intraday_dominance = (close - open_) / (high - low + epsilon)

    # Sequence asymmetry components
    daily_ret = close / close.shift(1) - 1
    up = daily_ret > 0
    down = daily_ret <= 0

    # Build pattern indicators over rolling 15-day window
    def count_patterns(series, pattern):
        # pattern is a tuple like (1,1,0) for ↑↑↓
        n = len(pattern)
        counts = pd.Series(0, index=series.index, dtype=float)
        for i in range(n - 1, len(series)):
            segment = series.iloc[i - n + 1:i + 1]
            match = True
            for j, p in enumerate(pattern):
                if p == 1 and not segment.iloc[j]:
                    match = False
                    break
                if p == 0 and segment.iloc[j]:
                    match = False
                    break
            if match:
                counts.iloc[i] = 1
        return counts

    # ↑↑↓ pattern: (up, up, down)
    pattern_up_up_down = count_patterns(up, (1, 1, 0))
    count_up_up_down = pattern_up_up_down.rolling(window=15, min_periods=1).sum()

    # ↓↓↑ pattern: (down, down, up)
    pattern_down_down_up = count_patterns(down, (1, 1, 0))  # note: using 'down' as boolean
    count_down_down_up = pattern_down_down_up.rolling(window=15, min_periods=1).sum()

    sequence_asymmetry = count_up_up_down - count_down_down_up

    # Overnight gap persistence
    overnight_gap = open_ / close.shift(1) - 1

    # Combine components based on regime
    factor_regime_true = acceleration_signal * intraday_dominance
    factor_regime_false = ret_20 * sequence_asymmetry * overnight_gap

    factor = pd.Series(np.where(regime_condition, factor_regime_true, factor_regime_false), index=df.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
