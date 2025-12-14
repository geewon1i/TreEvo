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
    ret_10d = close.pct_change(10, fill_method=None)

    # Signed volume imbalance over 5 days
    price_range = high - low + epsilon
    signed_imbalance = (close - open_) / price_range * volume

    # Sign sequence of daily imbalances
    sign_seq = np.sign(signed_imbalance)

    # Compute Shannon entropy over rolling 5-day window
    def shannon_entropy(series):
        # Only consider last 5 values
        vals = series.dropna().iloc[-5:]
        if len(vals) < 2:
            return np.nan
        # Count frequencies of -1, 0, 1
        counts = vals.value_counts()
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log(probs + epsilon))
        return entropy

    entropy_series = sign_seq.rolling(window=5, min_periods=2).apply(shannon_entropy, raw=False)

    # 30-day median entropy as regime threshold
    entropy_median_30d = entropy_series.rolling(window=30, min_periods=10).median()

    # Regime flag: low entropy regime if current entropy < 30d median
    in_low_entropy_regime = entropy_series < entropy_median_30d

    # ---- Low entropy regime branch ----
    # Overnight return: (Open_today - Close_yesterday) / Close_yesterday
    close_shift1 = close.shift(1)
    overnight_ret = (open_ - close_shift1) / (close_shift1 + epsilon)
    momentum_3d = overnight_ret.rolling(window=3, min_periods=1).mean()

    # Inverse gap fill ratio: (High - Low) / (abs(Open - Close_yesterday) + ε)
    gap_size = np.abs(open_ - close_shift1) + epsilon
    inverse_gap_fill_ratio = (high - low) / gap_size

    low_regime_factor = momentum_3d * inverse_gap_fill_ratio

    # ---- High entropy regime branch ----
    # Short-term (4-day) and long-term (21-day) momentum
    ret_4d = close.pct_change(4, fill_method=None)
    ret_21d = close.pct_change(21, fill_method=None)
    divergence = ret_4d - ret_21d

    # Volume-weighted resilience score
    numerator = (volume * (close - low)).rolling(window=10, min_periods=1).sum()
    denominator = (volume * (high - low)).rolling(window=10, min_periods=1).sum() + epsilon
    resilience = numerator / denominator

    high_regime_factor = ret_10d * divergence * resilience

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[in_low_entropy_regime] = low_regime_factor[in_low_entropy_regime]
    factor[~in_low_entropy_regime] = high_regime_factor[~in_low_entropy_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
