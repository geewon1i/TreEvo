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
    # Step 1: 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1.0

    # Step 2: Detect volatility regime via 10-day rolling std of log returns
    log_ret = np.log(close / close.shift(1))
    vol_10 = log_ret.rolling(window=10, min_periods=10).std()
    vol_regime_threshold = vol_10.rolling(window=60, min_periods=60).quantile(0.25)
    low_vol_regime = vol_10 < vol_regime_threshold

    # Intraday dominance signal
    epsilon = 1e-8
    intraday_range = high - low + epsilon
    intraday_dom = (close - open_) / intraday_range

    # Volume surge ratio
    vol_5_avg = volume.rolling(window=5, min_periods=5).mean()
    vwap = amount / (volume + epsilon)
    volume_surge_ratio = (volume / (vol_5_avg + epsilon)) / (1.0 + (close - vwap).abs())

    # Weighted recent 5-day momentum under low vol regime
    mom_5 = close / close.shift(5) - 1.0
    low_vol_factor = mom_5 * intraday_dom * volume_surge_ratio

    # Else branch: multi-scale trend alignment
    def rolling_slope(series, window):
        def slope(y):
            if len(y) < 2:
                return 0.0
            x = np.arange(len(y))
            mask = ~np.isnan(y)
            if mask.sum() < 2:
                return 0.0
            y_clean = y[mask]
            x_clean = x[mask]
            if len(x_clean) < 2:
                return 0.0
            coeffs = np.polyfit(x_clean, y_clean, 1)
            return coeffs[0]
        return series.rolling(window=window, min_periods=window).apply(slope, raw=True)

    slope_short = rolling_slope(close, 3)
    slope_medium = rolling_slope(close, 10)
    slope_long = rolling_slope(close, 30)

    curvature = (slope_medium - slope_short) * (slope_long - slope_medium)

    # Volume persistence: count of consecutive days with Volume > 10-day avg Volume
    vol_10_avg = volume.rolling(window=10, min_periods=10).mean()
    above_avg = volume > vol_10_avg
    vol_persistence = above_avg * (above_avg.groupby((above_avg != above_avg.shift()).cumsum()).cumcount() + 1)
    vol_persistence = vol_persistence.where(above_avg, 0)

    high_vol_factor = ret_20 * np.sign(curvature) * curvature.abs() * vol_persistence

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
