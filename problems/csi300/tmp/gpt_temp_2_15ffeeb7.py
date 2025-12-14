import pandas as pd
import numpy as np
import numpy as np
import pandas as pd
from scipy.stats import linregress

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

    # 1. Short-term reversal: -3-day return
    ret_3d = close.pct_change(periods=3, fill_method=None)
    short_rev = -ret_3d

    # 2. Medium-term trend: 20-day slope of log(close)
    log_close = np.log(close)
    def rolling_slope(x):
        if x.isna().any():
            return np.nan
        y = x.values
        x_vals = np.arange(len(y))
        slope, _, _, _, _ = linregress(x_vals, y)
        return slope

    medium_trend = log_close.rolling(window=20, min_periods=10).apply(rolling_slope, raw=False)

    # 3. Liquidity proxy: 10-day avg volume * current close
    avg_volume_10d = volume.rolling(window=10, min_periods=5).mean()
    liquidity_proxy = avg_volume_10d * close

    # 4. Cross-sectional liquidity regime (requires panel context; simulate with rank-based median per day)
    # Since we only have one stock's time series, we cannot compute cross-sectional median.
    # However, the problem implies this is part of a larger cross-sectional system.
    # For single-series compatibility, we approximate regime using rolling median of liquidity_proxy.
    liquidity_median = liquidity_proxy.rolling(window=60, min_periods=20).median()

    # Regime weights: 
    # - When liquidity < median → weight reversal more (e.g., w_rev=0.7, w_trend=0.3)
    # - When liquidity >= median → weight trend more (e.g., w_rev=0.3, w_trend=0.7)
    # Use piecewise weights without normalization
    weight_rev = pd.Series(np.where(liquidity_proxy < liquidity_median, 0.7, 0.3), index=df.index)
    weight_trend = pd.Series(np.where(liquidity_proxy < liquidity_median, 0.3, 0.7), index=df.index)

    factor = weight_rev * short_rev + weight_trend * medium_trend
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
