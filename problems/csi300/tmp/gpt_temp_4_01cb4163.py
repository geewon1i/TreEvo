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

    # Volatility regime: 5-day avg of (High - Low) / Close
    hl_range = (high - low) / (close + epsilon)
    vol_regime = hl_range.rolling(window=5, min_periods=1).mean()
    vol_regime_lag30 = vol_regime.shift(30)

    # Short-term reversal intensity: (Close - Open) / (High - Low + ε) over past 3 days, averaged
    daily_reversal = (close - open_) / (hl_range + epsilon)
    reversal_intensity = daily_reversal.rolling(window=3, min_periods=1).mean()

    # 3-day return
    ret_3d = close / close.shift(3) - 1.0

    # Adjusted momentum under low volatility regime
    adjusted_momentum = ret_3d / (reversal_intensity.abs() + epsilon)

    # Detect asymmetric tail exhaustion
    daily_ret = close.pct_change(fill_method=None)
    up_day = daily_ret > 0
    down_day = daily_ret < 0

    # Consecutive up/down days
    def count_consecutive(series):
        count = pd.Series(0, index=series.index)
        for i in range(1, len(series)):
            if series.iloc[i]:
                count.iloc[i] = count.iloc[i-1] + 1
            else:
                count.iloc[i] = 0
        return count

    consec_up = count_consecutive(up_day)
    consec_down = count_consecutive(down_day)

    # Sharp pullback: >2% drop after >=3 up-days
    pullback_signal = (daily_ret < -0.02) & (consec_up.shift(1) >= 3)
    bounce_signal = (daily_ret > 0.02) & (consec_down.shift(1) >= 3)

    # Rolling counts over a reasonable window (e.g., 20 days)
    pullback_count = pullback_signal.rolling(window=20, min_periods=1).sum()
    bounce_count = bounce_signal.rolling(window=20, min_periods=1).sum()

    # Volume-weighted upside strength: sum(Volume * pos daily returns) / (sum(Volume) + ε)
    pos_ret = daily_ret.clip(lower=0)
    vol_weighted_upside = (volume * pos_ret).rolling(window=20, min_periods=1).sum() / (volume.rolling(window=20, min_periods=1).sum() + epsilon)

    # Net exhaustion bias modulation
    net_exhaustion_bias = (bounce_count - pullback_count) * vol_weighted_upside

    # Combine regimes
    low_vol_regime = vol_regime < vol_regime_lag30
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[low_vol_regime] = adjusted_momentum.loc[low_vol_regime]
    factor.loc[~low_vol_regime] = ret_10d.loc[~low_vol_regime] * (1.0 + net_exhaustion_bias.loc[~low_vol_regime])

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
