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

    # 1. Short-term mean-reversion intensity
    ma20 = close.rolling(window=20, min_periods=1).mean()
    deviation = close - ma20
    sign_oc = np.sign(open_ - close)
    signed_reversion = deviation * sign_oc

    # 2. Volatility regime via entropy of signed returns
    returns = close.pct_change(fill_method=None)
    # Define magnitude threshold as rolling 10-day std; fallback to global std if needed
    mag_thresh = returns.rolling(window=10, min_periods=1).std()
    mag_thresh = mag_thresh.fillna(mag_thresh.mean())
    # Avoid division by zero or NaN in threshold
    mag_thresh = mag_thresh.replace([np.inf, -np.inf], np.nan).fillna(1e-8)

    # Discretize returns into {-1, 0, +1}
    discretized = pd.Series(0, index=returns.index, dtype=int)
    discretized[returns > mag_thresh] = 1
    discretized[returns < -mag_thresh] = -1

    # Compute Shannon entropy over last 7 days
    def shannon_entropy(series):
        counts = series.value_counts()
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        return entropy

    entropy_7d = discretized.rolling(window=7, min_periods=1).apply(shannon_entropy, raw=False)

    # Regime flag: entropy < rolling median of entropy over 30 days
    entropy_30d_median = entropy_7d.rolling(window=30, min_periods=1).median()
    regime_flag = entropy_7d < entropy_30d_median

    # 3. Intraday auction imbalance
    epsilon = 1e-8
    hl_range = high - low + epsilon
    morning_pressure = (open_ - low) / hl_range
    afternoon_absorption = (close - open_) / hl_range
    net_imbalance = morning_pressure - afternoon_absorption

    # 4. Conditionally fuse signals
    softplus_net = np.log(1 + np.exp(net_imbalance))  # softplus(x) = log(1 + exp(x))
    log_volume = np.log(volume + 1)
    tanh_net = np.tanh(net_imbalance)

    factor = pd.Series(np.nan, index=df.index, dtype=float)
    factor[regime_flag] = signed_reversion[regime_flag] * softplus_net[regime_flag]
    factor[~regime_flag] = -signed_reversion[~regime_flag] * log_volume[~regime_flag] * tanh_net[~regime_flag]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
