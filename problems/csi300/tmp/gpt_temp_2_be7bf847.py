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

    # Log returns
    log_ret = np.log(close / close.shift(1))
    log_ret = log_ret.replace([np.inf, -np.inf], np.nan)

    # 20-day return volatility
    vol_20 = log_ret.rolling(window=20, min_periods=1).std()

    # Sign of log returns for entropy calculation
    sign_ret = np.sign(log_ret)
    sign_ret = sign_ret.replace(0, 1)  # treat zero returns as positive to avoid zero entropy

    # Rolling 15-day entropy of sign(log-return)
    def entropy_rolling(series, window):
        def _entropy(x):
            if len(x.dropna()) == 0:
                return np.nan
            vals, counts = np.unique(x, return_counts=True)
            probs = counts / len(x)
            return -np.sum(probs * np.log(probs + epsilon))
        return series.rolling(window=window, min_periods=1).apply(_entropy, raw=False)

    entropy_15 = entropy_rolling(sign_ret, 15)
    median_entropy_30 = entropy_15.rolling(window=30, min_periods=1).median()

    # Regime condition
    low_vol_regime = entropy_15 < median_entropy_30

    # Bullish path strength (for low-vol regime)
    daily_ret = close.pct_change(fill_method=None)
    up_days = daily_ret > 0
    price_range = high - low + epsilon
    body_strength = (close - open_) / price_range
    weighted_pos_ret = daily_ret.where(up_days, 0) * body_strength
    bullish_strength = weighted_pos_ret.rolling(window=5, min_periods=1).sum()

    # Morning-afternoon divergence proxy on up-days only
    div_proxy = body_strength.where(up_days, 0)
    bullish_factor = bullish_strength * div_proxy

    # Bearish persistence (for high-vol regime)
    down_days = daily_ret < 0
    # Compute consecutive down days count in last 8 sessions
    def count_consecutive_down(x):
        if len(x) == 0:
            return 0
        count = 0
        for val in reversed(x):
            if not val:
                break
            count += 1
        return count

    bearish_persistence = down_days.rolling(window=8, min_periods=1).apply(count_consecutive_down, raw=True)

    # Asymmetric pressure score
    numerator = (volume * (high - close)).rolling(window=15, min_periods=1).sum()
    denominator = (volume * (close - low)).rolling(window=15, min_periods=1).sum() + epsilon
    pressure_score = (numerator / denominator) * bearish_persistence

    # Raw 15-day return
    raw_return_15 = close.pct_change(periods=15, fill_method=None)

    bearish_factor = raw_return_15 * pressure_score

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_vol_regime] = bullish_factor[low_vol_regime]
    factor[~low_vol_regime] = bearish_factor[~low_vol_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
