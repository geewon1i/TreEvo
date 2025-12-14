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

    # 1. 15-day cumulative return
    ret_1d = close.pct_change(fill_method=None)
    cum_ret_15 = (1 + ret_1d).rolling(window=15, min_periods=1).apply(np.prod, raw=True) - 1

    # 2. Volatility regime detection via entropy of log-return signs
    sign_ret = np.sign(ret_1d)
    # Replace zeros with previous non-zero sign to avoid zero entropy from flat days
    sign_ret_nozero = sign_ret.replace(0, method='pad').fillna(0)

    def entropy_sign(series):
        if len(series) == 0:
            return np.nan
        vals, counts = np.unique(series, return_counts=True)
        probs = counts / len(series)
        probs = probs[probs > 0]
        if len(probs) == 0:
            return 0.0
        return -np.sum(probs * np.log(probs + epsilon))

    entropy_7 = sign_ret_nozero.rolling(window=7, min_periods=1).apply(entropy_sign, raw=False)
    entropy_30_median = entropy_7.rolling(window=30, min_periods=1).median()

    low_entropy_regime = entropy_7 < entropy_30_median

    # 3. Upside momentum in low-entropy regime
    pos_ret_5 = ret_1d.where(ret_1d > 0, 0).rolling(window=5, min_periods=1).sum()
    intraday_strength = (close - open_) / (high - low + epsilon)
    upside_factor = pos_ret_5 * intraday_strength

    # 4. Downside resilience in high-entropy regime
    # Identify drawdown and recovery days over past 12 days
    rolling_12 = ret_1d.rolling(window=12, min_periods=1)
    drawdown_days = (ret_1d < 0).rolling(window=12, min_periods=1).sum()
    recovery_days = (ret_1d > 0).rolling(window=12, min_periods=1).sum()
    # Avoid division by zero
    downside_resilience = recovery_days / (drawdown_days + epsilon)

    # Asymmetric volume response
    vol_pos = (volume * ret_1d.where(ret_1d > 0, 0)).rolling(window=12, min_periods=1).sum()
    vol_neg_sq = (volume * (ret_1d.where(ret_1d < 0, 0) ** 2)).rolling(window=12, min_periods=1).sum()
    asym_volume_response = vol_pos / (vol_neg_sq + epsilon)

    modulated_return = cum_ret_15 * downside_resilience * asym_volume_response

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_entropy_regime] = upside_factor[low_entropy_regime]
    factor[~low_entropy_regime] = modulated_return[~low_entropy_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
