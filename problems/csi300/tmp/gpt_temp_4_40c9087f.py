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

    # Overnight and intraday returns
    overnight_ret = np.log(open_ / close.shift(1))
    intraday_ret = np.log(close / open_)

    # Volatility regime detection
    intraday_vol_5d = intraday_ret.rolling(window=5, min_periods=1).std()
    vol_regime_threshold = intraday_vol_5d.rolling(window=20, min_periods=1).quantile(0.75)
    high_vol_regime = intraday_vol_5d > vol_regime_threshold

    # Component 1: High-volatility regime logic
    # Short-term cumulative intraday return (3-day)
    cum_intraday_3d = intraday_ret.rolling(window=3, min_periods=1).sum()

    # Autocorrelation of 1-day intraday returns over last 5 days
    def autocorr_1lag(series):
        if len(series) < 2:
            return 0.0
        lagged = series.shift(1)
        valid = series.notna() & lagged.notna()
        if valid.sum() < 2:
            return 0.0
        corr = np.corrcoef(series[valid], lagged[valid])[0, 1]
        return corr if np.isfinite(corr) else 0.0

    autocorr_5d = intraday_ret.rolling(window=5, min_periods=2).apply(autocorr_1lag, raw=False)
    reversal_pressure = cum_intraday_3d * (1 - autocorr_5d.fillna(0.0))

    # Liquidity resilience proxy
    price_range = high - low
    liquidity_resilience = volume / (price_range + epsilon)
    high_vol_component = reversal_pressure / (liquidity_resilience + epsilon)

    # Component 2: Low-volatility regime logic
    # Slopes via linear regression (using rolling windows)
    def rolling_slope(series, window):
        def slope(x):
            if len(x) < 2:
                return 0.0
            x_vals = np.arange(len(x))
            valid = ~np.isnan(x)
            if valid.sum() < 2:
                return 0.0
            coeffs = np.polyfit(x_vals[valid], x[valid], 1)
            return coeffs[0]
        return series.rolling(window=window, min_periods=2).apply(slope, raw=False)

    short_slope = rolling_slope(close, 4)
    medium_slope = rolling_slope(close, 12)
    alignment_score = (
        np.sign(short_slope) * np.sign(medium_slope) * 
        np.abs(short_slope / (medium_slope + epsilon))
    )

    total_daily_ret = overnight_ret + intraday_ret
    overnight_abs = np.abs(overnight_ret)
    intraday_abs = np.abs(intraday_ret)
    overnight_ratio = overnight_abs / (overnight_abs + intraday_abs + epsilon)
    low_vol_component = total_daily_ret * alignment_score * overnight_ratio

    # Combine components based on regime
    factor = pd.Series(np.where(high_vol_regime, high_vol_component, low_vol_component), index=df.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
