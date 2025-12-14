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
    # Step 1: Decompose returns
    overnight_ret = np.log(open_ / close.shift(1))
    intraday_ret = np.log(close / open_)

    # Step 2: Volatility regime detection
    intraday_vol_5d = intraday_ret.rolling(window=5, min_periods=1).std()
    vol_regime_threshold = intraday_vol_5d.rolling(window=20, min_periods=1).quantile(0.9)
    high_vol_regime = intraday_vol_5d > vol_regime_threshold

    # Step 3: Trend exhaustion in high volatility regime
    momentum_3d = close.pct_change(periods=3, fill_method=None)
    returns_1d = close.pct_change(fill_method=None)
    autocorr_5d = returns_1d.rolling(window=5, min_periods=2).apply(
        lambda x: x.autocorr(lag=1) if len(x.dropna()) >= 2 else 0.0, raw=False
    )
    autocorr_5d = autocorr_5d.fillna(0.0)
    reversal_pressure = momentum_3d * (1 - autocorr_5d)
    high_vol_component = reversal_pressure * overnight_ret.abs()

    # Step 4: Multi-scale trend alignment in low volatility regime
    def rolling_slope(series, window):
        def slope(x):
            if len(x) < 2:
                return 0.0
            x = x.astype(float)
            y = np.arange(len(x))
            valid = ~np.isnan(x)
            if valid.sum() < 2:
                return 0.0
            x_clean = x[valid]
            y_clean = y[valid]
            if len(x_clean) < 2:
                return 0.0
            coeffs = np.polyfit(y_clean, x_clean, 1)
            return coeffs[0]
        return series.rolling(window=window, min_periods=1).apply(slope, raw=False)

    st_slope = rolling_slope(close, 5)
    mt_slope = rolling_slope(close, 20)
    lt_slope = rolling_slope(close, 60)

    eps = 1e-8
    trend_consistency = (
        np.sign(st_slope) * np.sign(mt_slope) * np.sign(lt_slope) *
        (st_slope.abs() + eps) / (lt_slope.abs() + eps)
    )

    # Step 5: Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[high_vol_regime] = high_vol_component.loc[high_vol_regime]
    factor.loc[~high_vol_regime] = trend_consistency.loc[~high_vol_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
