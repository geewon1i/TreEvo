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
    
    # 20-day volatility
    vol_20 = log_ret.rolling(window=20, min_periods=1).std()
    
    # 60-day median of volatility
    vol_median_60 = vol_20.rolling(window=60, min_periods=1).median()
    
    # Regime flag: low volatility if current < median
    low_vol_regime = vol_20 < vol_median_60

    # Components for low-vol regime
    morning_evening_divergence = (close - open_) / (high - low + epsilon)
    bullish_mask = (close > open_).astype(int)
    bullish_persistence = bullish_mask.rolling(window=5, min_periods=1).sum()
    momentum_5 = close.pct_change(periods=5, fill_method=None)
    low_vol_output = momentum_5 * (bullish_persistence / 5.0) * morning_evening_divergence

    # Components for high-vol regime
    # 15-day window for tail asymmetry and path roughness
    ret_15 = log_ret.rolling(window=15, min_periods=1)
    
    # Get top 3 up and down returns by magnitude in last 15 days
    def tail_asymmetry(series):
        if len(series.dropna()) < 3:
            return np.nan
        sorted_abs = series.abs().sort_values(ascending=False)
        top3_idx = sorted_abs.index[:3]
        top3_rets = series.loc[top3_idx]
        down_rets = top3_rets[top3_rets < 0]
        up_rets = top3_rets[top3_rets > 0]
        sum_down = down_rets.sum() if not down_rets.empty else 0.0
        sum_up = up_rets.sum() if not up_rets.empty else 0.0
        # Avoid division by zero; if no up moves, set asymmetry large
        if abs(sum_up) < epsilon:
            return np.sign(sum_down) * 10.0 if sum_down != 0 else 1.0
        return abs(sum_down) / abs(sum_up)
    
    tail_asym = log_ret.rolling(window=15, min_periods=1).apply(tail_asymmetry, raw=False)

    # Path roughness: sum of absolute log returns / absolute total log return over 15 days
    sum_abs_log_ret = log_ret.abs().rolling(window=15, min_periods=1).sum()
    total_log_ret_15 = log_ret.rolling(window=15, min_periods=1).sum().abs()
    path_roughness = sum_abs_log_ret / (total_log_ret_15 + epsilon)
    
    momentum_10 = close.pct_change(periods=10, fill_method=None)
    high_vol_output = -1.0 * momentum_10 * tail_asym * (1.0 + path_roughness)

    # Combine regimes
    factor = low_vol_regime * low_vol_output + (~low_vol_regime) * high_vol_output
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
