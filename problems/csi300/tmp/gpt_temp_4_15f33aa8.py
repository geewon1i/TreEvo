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

    epsilon = 1e-8

    # 3-day and 10-day returns
    ret_3 = close.pct_change(3, fill_method=None)
    ret_10 = close.pct_change(10, fill_method=None)

    # 10-day volatility (std of daily returns)
    daily_ret = close.pct_change(fill_method=None)
    vol_10 = daily_ret.rolling(window=10, min_periods=5).std()

    # Short-term acceleration
    acceleration = (ret_3 - ret_10) / (vol_10 + epsilon)

    # Signed Volume Imbalance (SVI) over 5 days
    sign_close_open = np.sign(close - open_)
    signed_volume = sign_close_open * volume
    svi_5 = signed_volume.rolling(window=5, min_periods=3).sum() / (volume.rolling(window=5, min_periods=3).sum() + epsilon)

    # 20-day median of absolute SVI
    abs_svi = svi_5.abs()
    svi_median_20 = abs_svi.rolling(window=20, min_periods=10).median()

    # Identify regime: |SVI| > median(|SVI|_20)
    strong_regime = abs_svi > svi_median_20

    # Bullish path components
    up_days = close > open_
    up_volume = volume.where(up_days, 0)
    total_volume_5 = volume.rolling(window=5, min_periods=3).sum()
    up_volume_5 = up_volume.rolling(window=5, min_periods=3).sum()
    upside_participation_ratio = up_volume_5 / (total_volume_5 + epsilon)

    pos_move = np.maximum(0, close - open_)
    avg_up_move = pos_move.where(up_days).rolling(window=5, min_periods=3).mean()
    bullish_scale = upside_participation_ratio * avg_up_move

    # Bearish/neutral path components
    down_days = close < open_
    down_volume = volume.where(down_days, np.nan)
    # Reversal urgency: (Close - Low)/(High - Low) on down-volume days, averaged over 5 days
    range_ = high - low + epsilon
    reversal_urgency_raw = (close - low) / range_
    reversal_urgency = reversal_urgency_raw.where(down_days).rolling(window=5, min_periods=3).mean()

    # Co-movement stability via autocorrelation decay of 5-day returns
    # Since no sector ETF is provided, we approximate using self-return autocorrelation decay
    ret_5 = close.pct_change(5, fill_method=None)
    ac1 = ret_5.rolling(window=20).apply(lambda x: pd.Series(x).autocorr(lag=1), raw=False)
    ac5 = ret_5.rolling(window=20).apply(lambda x: pd.Series(x).autocorr(lag=5), raw=False)
    # Autocorrelation decay rate from lag-1 to lag-5
    ac_decay = ac1 - ac5
    co_movement_stability = 1 - ac_decay

    # Combine bearish modulation
    bear_modulation = reversal_urgency * co_movement_stability

    # Assemble factor
    factor = pd.Series(np.nan, index=df.index, dtype=float)
    factor[strong_regime] = acceleration[strong_regime] * bullish_scale[strong_regime]
    factor[~strong_regime] = acceleration[~strong_regime] * bear_modulation[~strong_regime]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
