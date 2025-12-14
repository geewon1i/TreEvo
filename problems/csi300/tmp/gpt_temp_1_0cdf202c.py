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
    prev_close = close.shift(1)
    overnight = open_ / prev_close - 1.0
    intraday = close / open_ - 1.0

    # Handle potential division by zero or invalid values
    overnight.replace([np.inf, -np.inf], np.nan, inplace=True)
    intraday.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Volatility regime detection
    intraday_std_7 = intraday.rolling(window=7, min_periods=1).std()
    vol_regime_threshold = intraday_std_7.rolling(window=20, min_periods=1).quantile(0.9)
    high_vol = intraday_std_7 > vol_regime_threshold

    epsilon = 1e-8

    # High volatility branch: trend exhaustion + liquidity attenuation
    intraday_3sum = intraday.rolling(window=3, min_periods=1).sum()
    # Compute max drawdown over last 3 days for intraday returns
    cumsum_intraday = intraday.rolling(window=3, min_periods=1).apply(
        lambda x: (x.cumsum() - x.cumsum().cummax()).min(), raw=False
    )
    # Max drawdown is negative or zero; we take absolute value and add epsilon to avoid div by zero
    max_dd = -cumsum_intraday + epsilon
    trend_exhaustion = intraday_3sum / max_dd

    avg_vol_20 = volume.rolling(window=20, min_periods=1).mean()
    liquidity_stress = volume / (avg_vol_20 + epsilon)
    high_vol_component = trend_exhaustion * liquidity_stress

    # Low volatility branch: multi-scale trend alignment + overnight-intraday divergence
    # Compute rolling slopes via linear regression (using correlation * std ratio trick)
    def rolling_slope(series, window):
        x = np.arange(window)
        def slope(y):
            if len(y) < 2:
                return 0.0
            y = y[-window:]
            valid = ~np.isnan(y)
            if valid.sum() < 2:
                return 0.0
            x_valid = x[:len(y)][valid]
            y_valid = y[valid]
            if len(x_valid) < 2:
                return 0.0
            slope_val = np.cov(x_valid, y_valid)[0, 1] / (np.var(x_valid) + epsilon)
            return slope_val
        return series.rolling(window=window, min_periods=1).apply(slope, raw=False)

    short_trend = rolling_slope(close, 5)
    medium_trend = rolling_slope(close, 20)

    alignment = short_trend * medium_trend
    signs_match = np.sign(short_trend) == np.sign(medium_trend)
    alignment = np.where(signs_match, np.abs(alignment), -np.abs(alignment))

    ovr_intr_div = (overnight - intraday) * volume
    low_vol_component = alignment + ovr_intr_div

    # Combine regimes
    factor = np.where(high_vol, high_vol_component, low_vol_component)
    factor = pd.Series(factor, index=df.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
