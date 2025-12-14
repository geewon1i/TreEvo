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
    # Step 1: Compute 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1.0

    # Step 2: Compute 5-day returns for regime detection
    ret_5 = close.pct_change(periods=5, fill_method=None)

    # Simulate CSI 300 peer group cross-sectional dispersion and ranking
    # Since we don't have actual peer data, we simulate using rolling cross-sectional quantiles via z-score proxy
    # In practice, this would use actual peer returns; here we approximate decile rank using rolling window
    # We'll use a rolling window of 252 days to estimate percentile (as a proxy for cross-section)
    # Note: This is a heuristic due to lack of true peer data in input
    rolling_window = 252
    ret_5_rank = ret_5.rolling(window=rolling_window, min_periods=10).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) >= 10 else np.nan, 
        raw=False
    )

    # Identify bottom decile (<= 10th percentile)
    in_bottom_decile = ret_5_rank <= 0.1

    # Short-term reversal intensity over past 3 days: (Close - Open) / (High - Low + ε)
    epsilon = 1e-8
    daily_body = close - open_
    daily_range = high - low
    reversal_intensity = (daily_body / (daily_range + epsilon)).rolling(window=3, min_periods=1).mean()

    # Volume anomaly: Volume / (10-day median Volume + ε)
    vol_median_10 = volume.rolling(window=10, min_periods=1).median()
    volume_anomaly = volume / (vol_median_10 + epsilon)

    # Reversal component
    reversal_component = reversal_intensity * volume_anomaly

    # Else branch: trend quality and modulation
    # Count days where Close > Open in last 5 days
    up_days = (close > open_).rolling(window=5, min_periods=1).sum()

    # Compute daily returns
    daily_ret = close.pct_change(fill_method=None)

    # Positive daily returns mask
    pos_ret_mask = daily_ret > 0
    vol_weighted_pos_ret = (volume * daily_ret.where(pos_ret_mask, 0)).rolling(window=5, min_periods=1).sum()
    total_vol_5d = volume.rolling(window=5, min_periods=1).sum()
    stock_metric = vol_weighted_pos_ret / (total_vol_5d + epsilon)

    # Simulate peer median of same metric (again, no real peers; use rolling historical median as proxy)
    peer_median_metric = stock_metric.rolling(window=rolling_window, min_periods=10).median()

    # Avoid division by zero
    peer_relative_upside = stock_metric / (peer_median_metric + epsilon)

    # Trend consistency modulation
    trend_modulation = up_days * peer_relative_upside

    # Modulated momentum
    momentum_component = ret_20 * trend_modulation

    # Combine regimes
    factor = pd.Series(np.where(in_bottom_decile, reversal_component, momentum_component), index=df.index)

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
