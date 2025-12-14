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
    # Compute 10-day cumulative return from Close
    ret_10d = close.pct_change(10, fill_method=None)

    # Microstructure dispersion: 5-day avg of (High - Low) / (Volume + ε)
    epsilon = 1e-8
    price_range = high - low
    dispersion_daily = price_range / (volume + epsilon)
    dispersion = dispersion_daily.rolling(window=5, min_periods=1).mean()

    # Price path entropy over 5-day ordinal moves (up/down/same)
    daily_ret = close.pct_change(fill_method=None)
    # Classify moves: 1 for up, -1 for down, 0 for flat
    moves = pd.Series(0, index=close.index, dtype=int)
    moves[daily_ret > 1e-8] = 1
    moves[daily_ret < -1e-8] = -1

    def compute_entropy(series):
        # Count occurrences of -1, 0, 1
        counts = series.value_counts()
        total = len(series)
        if total == 0:
            return 0.0
        probs = counts / total
        # Clip to avoid log(0)
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log(probs + epsilon))
        return entropy

    entropy = moves.rolling(window=5, min_periods=1).apply(compute_entropy, raw=False)

    # Composite regime score = dispersion * (1 + entropy)
    composite_regime = dispersion * (1 + entropy)

    # 30-day rolling median of composite regime
    regime_median = composite_regime.rolling(window=30, min_periods=1).median()

    # Short-term momentum condition
    ret_3d = close.pct_change(3, fill_method=None)
    bid_ask_proxy = (open_ - close).abs() + epsilon
    range_ = high - low + epsilon
    inverse_bid_ask = bid_ask_proxy / range_
    short_mom = ret_3d * inverse_bid_ask

    # Intra-week rhythm asymmetry for else branch
    # Determine up-days in 5-day window
    up_days = (daily_ret > 1e-8).astype(int)
    up_first3 = up_days.rolling(window=5, min_periods=1).apply(lambda x: x.iloc[-5:-2].sum() if len(x) >= 5 else x[:-2].sum() if len(x) > 2 else x.sum(), raw=False)
    up_last2 = up_days.rolling(window=5, min_periods=1).apply(lambda x: x.iloc[-2:].sum() if len(x) >= 2 else x.sum(), raw=False)
    total_days_window = up_days.rolling(window=5, min_periods=1).count()
    weight = (up_first3 - up_last2) / (total_days_window + epsilon)
    adjusted_return = ret_10d * (1 + weight)

    # Regime-adaptive selection
    factor = pd.Series(np.nan, index=df.index)
    regime_low = composite_regime < regime_median
    factor[regime_low] = short_mom[regime_low]
    factor[~regime_low] = adjusted_return[~regime_low]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
