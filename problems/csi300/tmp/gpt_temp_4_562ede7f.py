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
    # Compute 20-day cumulative return from Close
    cum_return_20 = close.pct_change(20, fill_method=None)

    # Log returns and their signs
    log_returns = np.log(close / close.shift(1))
    signs = np.sign(log_returns)
    signs = signs.replace({0.0: 1.0})  # Treat zero returns as up

    # 7-day entropy of sign sequence
    def shannon_entropy(series):
        # series is a window of +1/-1 values
        counts = series.value_counts()
        probs = counts / len(series)
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        return entropy

    entropy_7 = signs.rolling(window=7, min_periods=1).apply(shannon_entropy, raw=False)

    # 40-day lagged entropy (i.e., entropy_7 shifted by 40)
    lagged_entropy_40 = entropy_7.shift(40)

    # Volume-profile skewness over last 10 days
    returns_1d = close.pct_change(fill_method=None)
    up_days = returns_1d > 0
    down_days = returns_1d < 0
    vol_up = volume.where(up_days, 0).rolling(window=10, min_periods=1).sum()
    vol_down = volume.where(down_days, 0).rolling(window=10, min_periods=1).sum()
    total_vol = volume.rolling(window=10, min_periods=1).sum()
    epsilon = 1e-12
    volume_profile_skewness = (vol_up - vol_down) / (total_vol + epsilon)

    # 5-day return
    return_5 = close.pct_change(5, fill_method=None)

    # Momentum branch
    momentum_branch = return_5 * (1 + volume_profile_skewness)

    # Else branch: overnight gap and intraday reversal
    prev_close = close.shift(1)
    overnight_gap = (open_ / prev_close) - 1
    intraday_reversal = (close - open_) / (high - low + epsilon)
    else_branch = overnight_gap * np.sign(intraday_reversal) * np.abs(return_5)

    # Regime condition
    regime_low_entropy = entropy_7 < lagged_entropy_40

    # Final factor
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[regime_low_entropy] = momentum_branch.loc[regime_low_entropy]
    factor.loc[~regime_low_entropy] = else_branch.loc[~regime_low_entropy]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
