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

    # 1. Compute 20-day rolling volatility from Close returns
    close_returns = close.pct_change(fill_method=None)
    vol_20 = close_returns.rolling(window=20, min_periods=1).std()

    # 2. Identify low-volatility regime: current vol < 30-day median vol
    vol_30_median = vol_20.rolling(window=30, min_periods=1).median()
    low_vol_regime = vol_20 < vol_30_median

    # In low-vol regime: short-term mean reversion intensity weighted by signed order flow proxy
    price_range = high - low + epsilon
    mr_intensity = (open_ - close) / price_range

    signed_order_flow = (close - open_) * volume / (np.abs(close - open_) * volume + epsilon)
    low_vol_signal = mr_intensity * signed_order_flow

    # In high-vol regime:
    # Auction imbalance: first-hour vs last-hour return divergence over last 5 days
    # Since we only have daily data, approximate "first-hour return" as (open - prev_close) / prev_close
    # and "last-hour return" as (close - open) / open
    prev_close = close.shift(1)
    first_hour_ret = (open_ - prev_close) / (prev_close + epsilon)
    last_hour_ret = (close - open_) / (open_ + epsilon)

    first_hour_mean_5d = first_hour_ret.rolling(window=5, min_periods=1).mean()
    last_hour_mean_5d = last_hour_ret.rolling(window=5, min_periods=1).mean()
    auction_imbalance = first_hour_mean_5d - last_hour_mean_5d

    # Tail-risk asymmetry: ratio of 90th percentile negative return magnitude to 10th percentile positive return magnitude over past 15 days
    rets_15 = close_returns.rolling(window=15, min_periods=1)
    neg_rets = -rets_15.apply(lambda x: x[x < 0].min() if len(x[x < 0]) > 0 else 0.0, raw=False)
    pos_rets = rets_15.apply(lambda x: x[x > 0].max() if len(x[x > 0]) > 0 else 0.0, raw=False)

    # Safer quantile-based approach
    neg_mag_90 = rets_15.apply(lambda x: np.percentile(x[x < 0], 10) if len(x[x < 0]) >= 2 else x.min(), raw=False)
    neg_mag_90 = -neg_mag_90  # make positive magnitude

    pos_mag_10 = rets_15.apply(lambda x: np.percentile(x[x > 0], 90) if len(x[x > 0]) >= 2 else x.max(), raw=False)

    tail_risk_asymmetry = neg_mag_90 / (pos_mag_10 + epsilon)

    high_vol_signal = auction_imbalance * tail_risk_asymmetry

    # Fuse signals via regime-conditioned selector
    factor = pd.Series(index=df.index, dtype=float)
    factor[low_vol_regime] = low_vol_signal[low_vol_regime]
    factor[~low_vol_regime] = high_vol_signal[~low_vol_regime]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
