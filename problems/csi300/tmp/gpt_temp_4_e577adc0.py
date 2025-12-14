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

    # 1. Daily returns
    daily_ret = close.pct_change(fill_method=None)

    # 2. Intraday range positioning weight: (Close - Low) / (High - Low), handle zero denominator
    intraday_range = high - low
    intraday_position = (close - low) / intraday_range
    intraday_position = intraday_position.where(intraday_range > 1e-8, 0.5)  # fallback to neutral if range ~0

    # 3. Weighted recent returns: multiply last 10 days of returns by position weights
    weighted_ret = daily_ret * intraday_position
    momentum_10d = weighted_ret.rolling(window=10, min_periods=1).sum()

    # 4. Volatility regime: 5-day rolling std of daily returns
    vol_5d = daily_ret.rolling(window=5, min_periods=1).std()
    vol_5d = vol_5d.fillna(vol_5d.mean())  # avoid all-NaN during warm-up

    # 5. Momentum slopes for acceleration
    # Fit linear regression slope over windows using covariance method
    def rolling_slope(series, window):
        x = np.arange(window)
        x_demeaned = x - x.mean()
        def cov_yx(y):
            if len(y) < window or y.isna().any():
                return np.nan
            y_demeaned = y - y.mean()
            return np.dot(x_demeaned, y_demeaned) / (x_demeaned ** 2).sum()
        return series.rolling(window=window, min_periods=window).apply(cov_yx, raw=False)

    slope_3d = rolling_slope(momentum_10d, 3)
    slope_10d = rolling_slope(momentum_10d, 10)
    acceleration = slope_3d - slope_10d

    # Define regime thresholds
    vol_threshold = vol_5d.median()
    acc_threshold = 0.0  # acceleration sign-based

    # Initialize factor
    factor = pd.Series(np.nan, index=df.index, dtype=float)

    # Regime conditions
    high_vol = vol_5d > vol_threshold
    low_vol = ~high_vol
    neg_acc = acceleration < acc_threshold
    pos_acc = ~neg_acc

    # Regime 1: high volatility AND negative acceleration → attenuate
    mask1 = high_vol & neg_acc
    factor.loc[mask1] = momentum_10d.loc[mask1] * 0.2  # strong attenuation

    # Regime 2: low volatility AND positive acceleration → amplify via sigmoid
    mask2 = low_vol & pos_acc
    boost_factor = 2.0
    amplified = momentum_10d.loc[mask2] * boost_factor
    factor.loc[mask2] = (1 / (1 + np.exp(-amplified))) - 0.5  # center sigmoid around 0

    # Regime 3: otherwise → modulate linearly by inverse volatility
    mask3 = ~(mask1 | mask2)
    inv_vol_mod = 1.0 / (1.0 + vol_5d.loc[mask3])
    factor.loc[mask3] = momentum_10d.loc[mask3] * inv_vol_mod

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
