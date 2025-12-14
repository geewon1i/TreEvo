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

    # Log returns and volatility regime detection
    log_returns = np.log(close / close.shift(1))
    vol_15 = log_returns.rolling(window=15, min_periods=1).std()
    vol_20_median = vol_15.rolling(window=20, min_periods=1).median()
    high_vol_regime = vol_15 > vol_20_median

    # Short-term mean reversion intensity (for high vol regime)
    sma3 = close.rolling(window=3, min_periods=1).mean()
    mr_intensity = (close - sma3) / (sma3 + epsilon)

    # Order flow proxy
    price_range = high - low + epsilon
    order_flow_proxy = ((close - open_) / price_range) * volume

    # High-volatility branch
    high_vol_factor = mr_intensity * order_flow_proxy

    # Low-volatility branch components
    # Discretize returns into {+1, 0, -1}
    returns = close.pct_change(fill_method=None)
    return_signs = pd.Series(0, index=returns.index, dtype=int)
    return_signs[returns > 0] = 1
    return_signs[returns < 0] = -1

    # Compute recurrence rate of 3-day motifs in last 12 days
    def compute_recurrence_rate(series, window_size=12, motif_len=3):
        if len(series) < window_size:
            return pd.Series(0.0, index=series.index)
        rec_rates = pd.Series(np.nan, index=series.index)
        for i in range(window_size - 1, len(series)):
            window = series.iloc[i - window_size + 1:i + 1]
            if len(window) < window_size:
                rec_rates.iloc[i] = 0.0
                continue
            motifs = []
            for j in range(len(window) - motif_len + 1):
                motif = tuple(window.iloc[j:j + motif_len])
                motifs.append(motif)
            if len(motifs) == 0:
                rec_rates.iloc[i] = 0.0
                continue
            unique_motifs, counts = np.unique(motifs, axis=0, return_counts=True)
            repeated_count = np.sum(counts[counts > 1])
            rec_rates.iloc[i] = repeated_count / len(motifs) if len(motifs) > 0 else 0.0
        return rec_rates

    recurrence_rate = compute_recurrence_rate(return_signs)

    # Volume imbalance
    pos_volume = volume.where(returns > 0, 0)
    neg_volume = volume.where(returns < 0, 0)
    total_volume = volume
    vol_imbalance = (pos_volume.rolling(window=20, min_periods=1).sum() - 
                     neg_volume.rolling(window=20, min_periods=1).sum()) / (total_volume.rolling(window=20, min_periods=1).sum() + epsilon)

    # Medium-term momentum
    sma5 = close.rolling(window=5, min_periods=1).mean()
    sma20 = close.rolling(window=20, min_periods=1).mean()
    mom = sma5 - sma20

    low_vol_factor = recurrence_rate * vol_imbalance * mom

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[high_vol_regime] = high_vol_factor[high_vol_regime]
    factor[~high_vol_regime] = low_vol_factor[~high_vol_regime]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
