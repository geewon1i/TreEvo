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
    # Compute components
    epsilon = 1e-8

    # 20-day cumulative return
    ret_20 = close / close.shift(20) - 1

    # Normalized price change: (Close - Open) / (High - Low + ε)
    normalized_change = (close - open_) / (high - low + epsilon)

    # 10-day rolling variance of normalized change
    regime_var = normalized_change.rolling(window=10, min_periods=1).var()

    # 40-day median of regime_var
    regime_median = regime_var.rolling(window=40, min_periods=1).median()

    # Detect structural break regime
    in_break_regime = regime_var > regime_median

    # 5-day return
    ret_5 = close / close.shift(5) - 1

    # 10-day ATR
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    atr_10 = tr.rolling(window=10, min_periods=1).mean()

    # Reversal signal in break regime
    reversal_signal = -np.sign(ret_5) * (ret_5.abs() / (atr_10 + epsilon))

    # Fractal persistence logic for trend enhancement
    daily_ret = close.pct_change(fill_method=None)
    up_days = (daily_ret > 0).astype(int)
    down_days = (daily_ret < 0).astype(int)

    # Consecutive up/down days in last 8 days
    def count_consecutive(series, window=8):
        counts = pd.Series(index=series.index, dtype=float)
        for i in range(len(series)):
            if i == 0:
                counts.iloc[i] = series.iloc[i]
            else:
                if series.iloc[i] == 1:
                    counts.iloc[i] = counts.iloc[i-1] + 1 if counts.iloc[i-1] >= 0 else 1
                else:
                    counts.iloc[i] = 0
        # Now take max over last `window` days ending at each point
        return counts.rolling(window=window, min_periods=1).max()

    U = count_consecutive(up_days, window=8)
    D = count_consecutive(down_days, window=8)

    # Price range over last 5 days
    high_5 = high.rolling(window=5, min_periods=1).max()
    low_5 = low.rolling(window=5, min_periods=1).min()
    range_5 = high_5 - low_5

    weighted_momentum = (U - D) * ret_20 / (range_5 + epsilon)

    # Combine regimes
    factor = pd.Series(index=df.index, dtype=float)
    factor[in_break_regime] = reversal_signal[in_break_regime]
    factor[~in_break_regime] = weighted_momentum[~in_break_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
