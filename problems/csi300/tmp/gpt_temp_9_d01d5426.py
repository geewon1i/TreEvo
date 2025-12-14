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

    # 10-day cumulative return
    ret_10d = close / close.shift(10) - 1.0

    # Component A: 5-day avg of (High - Low) / (Volume + ε)
    component_A = ((high - low) / (volume + epsilon)).rolling(window=5, min_periods=1).mean()

    # Component B: 3-day rolling autocorrelation of returns
    daily_ret = close.pct_change(fill_method=None)
    component_B = daily_ret.rolling(window=3, min_periods=3).apply(
        lambda x: x.autocorr(lag=1) if len(x.dropna()) >= 2 else 0.0, raw=False
    )
    component_B = component_B.fillna(0.0)

    # Regime score
    regime_score = component_A * (1.0 + component_B.abs())

    # Regime thresholds over past 30 days
    median_30 = regime_score.rolling(window=30, min_periods=1).median()
    pct70_30 = regime_sync = regime_score.rolling(window=30, min_periods=1).quantile(0.7)

    # Initialize final factor
    factor = pd.Series(np.nan, index=df.index, dtype=float)

    # Short-term momentum branch
    short_mom = (close - close.shift(3)) / (close.shift(3) + epsilon)
    intraday_conviction = (close - open_) / (high - low + epsilon)
    short_signal = short_mom * intraday_conviction

    # Reversal pressure branch
    pos_ret_sum = daily_ret.where(daily_ret > 0, 0).rolling(window=5, min_periods=1).sum()
    neg_ret_sum = daily_ret.where(daily_ret < 0, 0).rolling(window=5, min_periods=1).sum()
    reversal_pressure = (pos_ret_sum - neg_ret_sum) / 5.0
    volume_trend = (volume - volume.shift(5)) / (volume.shift(5) + epsilon)
    reversal_modulated = ret_10d * (-reversal_pressure * volume_trend)

    # Open-close dominance asymmetry branch
    range_norm = (high - low + epsilon)
    up_days = (close > open_)
    down_days = (close < open_)
    up_strength = ((close - open_) / range_norm).where(up_days, 0)
    down_strength = ((open_ - close) / range_norm).where(down_days, 0)
    asymmetry = (
        up_strength.rolling(window=7, min_periods=1).sum() -
        down_strength.rolling(window=7, min_periods=1).sum()
    )
    vol_weight = (
        volume.rolling(window=3, min_periods=1).sum() /
        (volume.rolling(window=10, min_periods=1).sum() + epsilon)
    )
    blend_signal = ret_10d * asymmetry * vol_weight

    # Assign based on regime
    low_regime = regime_score < median_30
    high_regime = regime_score > pct70_30
    mid_regime = ~(low_regime | high_regime)

    factor.loc[low_regime] = short_signal.loc[low_regime]
    factor.loc[high_regime] = reversal_modulated.loc[high_regime]
    factor.loc[mid_regime] = blend_signal.loc[mid_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
