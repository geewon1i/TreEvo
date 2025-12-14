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

    # 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1

    # Daily returns for volatility
    daily_ret = close.pct_change(fill_method=None)
    
    # 10-day rolling std of daily returns (volatility regime estimate)
    vol_10 = daily_ret.rolling(window=10, min_periods=5).std()

    # 40-day median of the volatility regime
    vol_regime_median = vol_10.rolling(window=40, min_periods=20).median()

    # Boolean mask: low-volatility regime
    low_vol_mask = vol_10 < vol_regime_median

    # Overnight vs intraday return asymmetry
    prev_close = close.shift(1)
    overnight_ret = open_ / prev_close - 1
    intraday_ret = close / open_ - 1
    asymmetry = intraday_ret - overnight_ret  # Equivalent to (close/prev - open/prev)

    # 5-day momentum
    mom_5 = close / close.shift(5) - 1

    # Scale by inverse of absolute overnight gap
    overnight_gap_abs = (open_ / prev_close - 1).abs()
    scaled_mom_5 = mom_5 / (overnight_gap_abs + epsilon)

    # ---- High-volatility branch ----
    # 3-day forward return autocorrelation (avoid look-ahead: use past 3 days to predict next?)
    # Since we cannot use future data, reinterpret as: 
    # "3-day lagged autocorrelation" ≈ correlation between r_t and r_{t-3}
    # Similarly, 15-day backward autocorrelation = corr(r_t, r_{t-15})
    ret = daily_ret.copy()
    autocorr_3 = ret.rolling(window=60, min_periods=30).apply(
        lambda x: pd.Series(x).autocorr(lag=3) if len(x) >= 10 else 0.0, raw=False
    )
    autocorr_15 = ret.rolling(window=60, min_periods=30).apply(
        lambda x: pd.Series(x).autocorr(lag=15) if len(x) >= 20 else 0.0, raw=False
    )
    lead_lag_tension = autocorr_3 - autocorr_15

    # Signed volume imbalance over 20 days
    up_days = ret > 0
    down_days = ret < 0
    vol_up = volume.where(up_days, 0).rolling(window=20, min_periods=10).sum()
    vol_down = volume.where(down_days, 0).rolling(window=20, min_periods=10).sum()
    total_vol = volume.rolling(window=20, min_periods=10).sum()
    volume_imbalance = (vol_up - vol_down) / (total_vol + epsilon)

    modulated_ret_20 = ret_20 * volume_imbalance

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index, dtype=float)
    factor.loc[low_vol_mask] = scaled_mom_5.loc[low_vol_mask]
    factor.loc[~low_vol_mask] = modulated_ret_20.loc[~low_vol_mask] * lead_lag_tension.loc[~low_vol_mask]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
