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
    # Compute short-term and long-term momentum
    ret_5d = close.pct_change(periods=5, fill_method=None)
    ret_60d = close.pct_change(periods=60, fill_method=None)

    # Estimate liquidity regime
    avg_vol_10d = volume.rolling(window=10, min_periods=1).mean()
    abs_ret_5d = close.pct_change(fill_method=None).abs().rolling(window=5, min_periods=1).sum()
    price_impact_proxy = abs_ret_5d / volume.replace(0, np.nan)
    price_impact_proxy = price_impact_proxy.rolling(window=5, min_periods=1).mean()

    # For peer-relative ranking, we need cross-sectional context.
    # Since the function operates on a single stock's time series,
    # we cannot compute true cross-sectional ranks without panel data.
    # Therefore, we reinterpret "peer-relative" as relative to its own history:
    # i.e., normalize momentum by its rolling volatility or use rank over rolling window.

    # Approximate peer-relative rank using rolling historical percentile (window=90)
    def rolling_rank(series, window=90):
        return series.rolling(window=window, min_periods=1).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
        )

    short_mom_rank = rolling_rank(ret_5d, window=90)
    long_mom_rank = rolling_rank(ret_60d, window=90)

    # Scale short-term momentum by inverse price impact (favor liquid moves)
    # Avoid division by zero or inf
    inv_price_impact = 1.0 / (price_impact_proxy + 1e-8)
    scaled_short = short_mom_rank * inv_price_impact

    # Sigmoid-transformed volume trend for long-term scaling
    vol_trend = volume.pct_change(periods=5, fill_method=None)
    sigmoid_vol = 1.0 / (1.0 + np.exp(-vol_trend))
    scaled_long = long_mom_rank * sigmoid_vol

    # Curvature-aware weighting: weight long-term more when its acceleration is positive
    # Acceleration = second difference of cumulative return
    cum_ret_60d = (1 + close.pct_change(fill_method=None)).cumprod()
    first_diff = cum_ret_60d.diff()
    acceleration = first_diff.diff()
    long_weight = (acceleration > 0).astype(float)
    short_weight = 1.0 - long_weight

    factor = short_weight * scaled_short + long_weight * scaled_long
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
