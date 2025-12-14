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

    # -----------------------------
    # Construct the alpha factor
    epsilon = 1e-8

    # 10-day cumulative return
    returns_1d = close.pct_change(fill_method=None)
    cum_return_10 = (1 + returns_1d).rolling(window=10).apply(np.prod, raw=True) - 1

    # Intraday move signed magnitude
    intraday_move = close - open_
    intraday_range = high - low
    signed_magnitude = np.sign(intraday_move) * np.log((intraday_range / (np.abs(intraday_move) + epsilon)) + 1)

    # Compute 5-day entropy of signed_magnitude
    def entropy_5d(x):
        if len(x) < 5 or x.isna().any():
            return np.nan
        # Normalize to probabilities (non-negative and sum to 1)
        probs = np.abs(x) + epsilon
        probs = probs / probs.sum()
        return entropy(probs)

    entropy_5 = signed_magnitude.rolling(window=5).apply(entropy_5d, raw=False)

    # 30-day median of entropy
    entropy_median_30 = entropy_5.rolling(window=30).median()

    # Base signal: 3-day momentum
    momentum_3 = close.pct_change(periods=3, fill_method=None)

    # Closing-range pressure
    closing_pressure = (close - open_) / (high - low + epsilon)

    # Volatility clustering proxy
    vol_5 = returns_1d.rolling(window=5).std()
    vol_20 = returns_1d.rolling(window=20).std()
    vol_cluster = vol_5 / (vol_20 + epsilon)

    # Asymmetric volume conviction over last 5 days
    pos_ret_mask = returns_1d > 0
    neg_ret_mask = returns_1d < 0

    vol_weighted_pos = (volume * returns_1d.where(pos_ret_mask, 0)).rolling(window=5).sum()
    vol_weighted_neg = (volume * returns_1d.where(neg_ret_mask, 0).abs()).rolling(window=5).sum()
    total_vol_5 = volume.rolling(window=5).sum()

    asym_volume_conviction = (vol_weighted_pos - vol_weighted_neg) / (total_vol_5 + epsilon)

    # Regime-adaptive logic
    regime_low_entropy = entropy_5 < entropy_median_30

    signal_low = momentum_3 * closing_pressure
    signal_high = cum_return_10 * vol_cluster * asym_volume_conviction

    factor = pd.Series(np.where(regime_low_entropy, signal_low, signal_high), index=df.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
