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
    log_ret = np.log(close / close.shift(1))
    log_ret = log_ret.replace([np.inf, -np.inf], np.nan)

    # 20-day return volatility
    vol_20 = log_ret.rolling(window=20, min_periods=10).std()

    # Entropy of sign(log-return) over rolling 15 days
    sign_ret = np.sign(log_ret)
    sign_ret = sign_ret.replace(0, 1)  # Treat zero returns as positive for entropy stability

    def entropy_rolling(series):
        counts = series.value_counts()
        probs = counts / len(series)
        entropy_val = -np.sum(probs * np.log(probs + 1e-12))
        return entropy_val

    entropy_15 = sign_ret.rolling(window=15, min_periods=8).apply(entropy_rolling, raw=False)
    median_entropy_30 = entropy_15.rolling(window=30, min_periods=15).median()

    low_vol_regime = entropy_15 < median_entropy_30

    # Bearish path memory with exponential decay
    neg_returns = log_ret.where(log_ret < 0, 0)
    decay_weights = np.exp(-0.1 * np.arange(20)[::-1])  # Most recent = weight[0]
    decay_weights = decay_weights / decay_weights.sum()

    bearish_memory = neg_returns.rolling(window=20, min_periods=10).apply(
        lambda x: np.dot(x[-len(decay_weights):], decay_weights[-len(x):]), raw=True
    )

    # Short-term momentum (5-day close return)
    mom_5 = close.pct_change(periods=5, fill_method=None)

    # Modulated momentum in low-vol regime
    eps = 1e-6
    modulated_mom = mom_5 / (np.abs(bearish_memory) + eps)
    modulated_mom = modulated_mom.where(low_vol_regime, np.nan)

    # Bullish acceleration
    ma5 = close.rolling(window=5, min_periods=3).mean()
    ma20 = close.rolling(window=20, min_periods=10).mean()
    bullish_accel = (close - ma5) - (ma5 - ma20)

    # Volume-sustained upside persistence
    intraday_range = close - open_
    total_intraday_range = intraday_range.abs().rolling(window=12, min_periods=6).sum()
    pos_condition = (close > open_) & (volume > volume.rolling(window=10, min_periods=5).mean())
    
    pos_days_count = pos_condition.rolling(window=12, min_periods=6).sum()
    pos_range_sum = (intraday_range.where(pos_condition, 0)).rolling(window=12, min_periods=6).sum()
    
    upside_persistence = pos_days_count * (pos_range_sum / (total_intraday_range + eps))
    upside_persistence = upside_persistence.where(~low_vol_regime, np.nan)

    # Combine regimes
    factor = modulated_mom.fillna(0) + upside_persistence.fillna(0)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
