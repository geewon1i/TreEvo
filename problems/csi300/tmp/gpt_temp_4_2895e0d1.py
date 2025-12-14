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
    
    # 1. 10-day cumulative return from Close
    ret_10d = (close / close.shift(10)) - 1.0

    # 2. Market entropy regime: 5-day entropy of sign(Close - Open)
    price_direction = np.sign(close - open_)
    # To compute entropy, we count occurrences of -1, 0, +1 in rolling window
    def rolling_entropy(series, window):
        def _entropy(x):
            # Remove NaNs
            x_clean = x.dropna()
            if len(x_clean) == 0:
                return np.nan
            vals, counts = np.unique(x_clean, return_counts=True)
            probs = counts / len(x_clean)
            entropy_val = -np.sum(probs * np.log2(probs + 1e-10))  # avoid log(0)
            return entropy_val
        return series.rolling(window=window).apply(_entropy, raw=False)

    entropy_5d = rolling_entropy(price_direction, window=5)
    entropy_30d_lag = entropy_5d.shift(30)
    
    # 3. Microstructure noise proxy: (High - Low) / (abs(Open - Close) + ε)
    epsilon = 1e-10
    micro_noise_proxy = (high - low) / (np.abs(open_ - close) + epsilon)
    inv_micro_noise = 1.0 / (micro_noise_proxy + epsilon)

    # 4. 3-day momentum (Close-based)
    mom_3d = close / close.shift(3) - 1.0

    # 5. Daily returns for asymmetric persistence
    daily_ret = close.pct_change(fill_method=None)

    # Compute numerator: sum_{i=1 to 10} [Volume_i * max(0, Return_i)]
    pos_ret_vol = volume * np.maximum(0, daily_ret)
    num = pos_ret_vol.rolling(window=10).sum()

    # Compute denominator: sum_{i=1 to 10} [Volume_i * max(0, -Return_i)] + ε
    neg_ret_vol = volume * np.maximum(0, -daily_ret)
    denom = neg_ret_vol.rolling(window=10).sum() + epsilon

    asym_persistence = num / denom

    # 6. Overnight gap bias: (Open_today - Close_yesterday) / (High_yesterday - Low_yesterday + ε)
    overnight_gap = (open_ - close.shift(1)) / (high.shift(1) - low.shift(1) + epsilon)

    # Regime-adaptive logic
    low_entropy_regime = entropy_5d < entropy_30d_lag

    factor = pd.Series(np.nan, index=df.index, dtype=float)

    # In low entropy regime: 3-day momentum scaled by inverse microstructure noise
    factor.loc[low_entropy_regime] = mom_3d * inv_micro_noise

    # In high entropy regime: modulate 10-day return by asymmetric persistence × overnight gap bias
    high_entropy_regime = ~low_entropy_regime
    factor.loc[high_entropy_regime] = ret_10d * asym_persistence * overnight_gap

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
