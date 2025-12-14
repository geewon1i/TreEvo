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
    # Compute 20-day cumulative return from Close
    ret_20 = close.pct_change(periods=20, fill_method=None)

    # Intraday rhythm state: (Close - Open) / (High - Low + ε) over last 3 days
    epsilon = 1e-8
    intraday_rhythm = (close - open_) / (high - low + epsilon)
    avg_rhythm_3d = intraday_rhythm.rolling(window=3, min_periods=1).mean()

    # Morning-afternoon dominance proxy: (Open - Low) / (High - Low + ε)
    morning_proxy = (open_ - low) / (high - low + epsilon)

    # Ultra-short trend: 2-day return weighted by morning proxy
    ret_2 = close.pct_change(periods=2, fill_method=None)
    ultra_short_trend = ret_2 * morning_proxy

    # Path fractality adjustment
    # 5-day rolling returns
    ret_1 = close.pct_change(periods=1, fill_method=None)
    rolling_ret_5 = ret_1.rolling(window=5, min_periods=1)

    # Rescaled range (R/S) approximation for Hurst-like exponent
    def rescaled_range(x):
        if len(x) < 2 or x.isna().all():
            return np.nan
        mean_x = x.mean()
        deviates = x - mean_x
        cum_dev = deviates.cumsum()
        R = cum_dev.max() - cum_dev.min()
        S = x.std(ddof=1)
        if S == 0:
            return np.nan
        return R / S

    rs_5 = rolling_ret_5.apply(rescaled_range, raw=False)

    # Max drawdown window length proxy over 5-day returns
    def max_dd_length(x):
        if len(x) < 2:
            return 1.0
        cumret = (1 + x).cumprod()
        running_max = cumret.expanding().max()
        drawdown = (cumret - running_max) / running_max
        # Find longest consecutive negative drawdown period
        in_dd = drawdown < 0
        max_len = 0
        curr_len = 0
        for val in in_dd:
            if val:
                curr_len += 1
                max_len = max(max_len, curr_len)
            else:
                curr_len = 0
        return float(max_len) if max_len > 0 else 1.0

    dd_window = rolling_ret_5.apply(max_dd_length, raw=False)

    # Fractal dimension proxy: log(5) / log(max_drawdown_window_length + ε)
    fractal_dim_proxy = np.log(5) / np.log(dd_window + epsilon)
    
    # Avoid division by zero or negative modulation
    fractal_modulation = 1.0 / (fractal_dim_proxy + epsilon)
    adjusted_return = ret_20 * fractal_modulation

    # Regime selection
    factor = pd.Series(index=df.index, dtype=float)
    regime_high = avg_rhythm_3d > 0.6
    factor[regime_high] = ultra_short_trend[regime_high]
    factor[~regime_high] = adjusted_return[~regime_high]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
