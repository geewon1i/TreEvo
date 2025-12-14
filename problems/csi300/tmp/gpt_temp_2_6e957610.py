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

    # 10-day cumulative return from Close
    cum_ret_10 = (close / close.shift(10)) - 1.0

    # Component A: 5-day avg of (High - Low) / (Volume + ε)
    component_A = ((high - low) / (volume + epsilon)).rolling(window=5, min_periods=1).mean()

    # Component B: 3-day entropy of sign sequence of (Close - Open)
    price_change = close - open_
    signs = np.sign(price_change)
    signs = signs.replace({0: 1})  # treat zero change as positive for stability

    # Compute entropy over rolling 3-day window
    def entropy_3day(series):
        if len(series) < 3:
            return 0.0
        counts = series.value_counts()
        probs = counts / len(series)
        entropy_val = -np.sum(probs * np.log(probs + epsilon))
        return entropy_val

    component_B = signs.rolling(window=3, min_periods=1).apply(entropy_3day, raw=False)

    # Regime score = (Component A × Component B) smoothed over 2 days
    regime_score_raw = component_A * component_B
    regime_score = regime_score_raw.rolling(window=2, min_periods=1).mean()

    # 30-day median of regime score
    regime_median_30 = regime_score.rolling(window=30, min_periods=1).median()

    # Branch 1: regime_score < 30-day median
    intra_bar_pressure = (close - open_) / (high - low + epsilon)
    noise_proxy = (high - low) / (np.abs(close - open_) + epsilon)
    momentum_3 = close.pct_change(periods=3, fill_method=None)
    branch1 = momentum_3 * (1.0 / (noise_proxy + epsilon))
    branch1 = intra_bar_pressure * branch1

    # Branch 2: regime_score >= 30-day median
    up_strength = (volume * np.maximum(close - open_, 0)).rolling(window=10, min_periods=1).sum()
    down_strength = (volume * np.maximum(open_ - close, 0)).rolling(window=10, min_periods=1).sum()
    strength_ratio = up_strength / (down_strength + epsilon)

    # Run-length of recent positive daily returns
    daily_ret = close.pct_change(fill_method=None)
    pos_mask = (daily_ret > 0).astype(int)
    run_length = pd.Series(index=pos_mask.index, dtype=float)
    current_run = 0
    for i in range(len(pos_mask)):
        if pos_mask.iloc[i] == 1:
            current_run += 1
        else:
            current_run = 0
        run_length.iloc[i] = current_run
    run_length = run_length.astype(float)

    branch2 = cum_ret_10 * strength_ratio * run_length

    # Determine regime condition
    regime_low = regime_score < regime_median_30
    regime_high = ~regime_low

    # Fuse both branches via multiplicative interaction
    factor = (branch1.where(regime_low, 0.0)) * (branch2.where(regime_high, 0.0) + 1.0)

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
