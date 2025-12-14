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
    returns = close.pct_change(fill_method=None)
    cum_ret_10 = (1 + returns).rolling(window=10).apply(np.prod, raw=True) - 1

    # Volatility regime detection
    log_returns = np.log(close / close.shift(1))
    vol_5 = log_returns.rolling(window=5).std()
    median_vol_30 = vol_5.rolling(window=30).median()
    low_vol_regime = vol_5 < median_vol_30

    # Closing-range bias
    range_ = high - low
    range_bias = (close - open_) / (range_ + epsilon)

    # Acceleration in low-vol regime
    mom_3 = close.pct_change(periods=3, fill_method=None)
    mom_10 = close.pct_change(periods=10, fill_method=None)
    acceleration = mom_3 - mom_10
    low_vol_factor = acceleration * range_bias

    # Directional persistence asymmetry in high-vol regime
    # Positive and negative daily returns
    pos_ret = returns.where(returns > 0, 0)
    neg_ret = returns.where(returns < 0, 0).abs()

    # Bullish path strength: last 8 days, weighted by (Close - Low)
    bullish_weight = (close - low).rolling(window=8).apply(lambda x: np.sum(x * pos_ret.reindex(x.index)), raw=False)
    # Bearish path decay: last 8 days, weighted by (High - Close)
    bearish_weight = (high - close).rolling(window=8).apply(lambda x: np.sum(x * neg_ret.reindex(x.index)), raw=False)

    # Volume confirmation ratio
    up_days = returns > 0
    down_days = returns < 0
    vol_up = volume.where(up_days, 0).rolling(window=8).sum()
    vol_down = volume.where(down_days, 0).rolling(window=8).sum()
    total_vol = volume.rolling(window=8).sum()
    vol_ratio = (vol_up - vol_down) / (total_vol + epsilon)

    high_vol_factor = cum_ret_10 * (bullish_weight - bearish_weight) * vol_ratio

    # Combine regimes
    factor = low_vol_regime * low_vol_factor + (~low_vol_regime) * high_vol_factor
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
