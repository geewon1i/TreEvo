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
    # Compute 5-day overnight gap momentum: (Open / prev Close) cumulative product over 5 days
    prev_close = close.shift(1)
    overnight_ratio = open_ / (prev_close + 1e-12)
    overnight_momentum = overnight_ratio.rolling(window=5, min_periods=1).apply(np.prod, raw=True)

    # Detect volatility clustering regime via 10-day rolling variance of log returns
    log_returns = np.log(close / close.shift(1)).fillna(0)
    rolling_var = log_returns.rolling(window=10, min_periods=1).var()
    vol_regime_threshold = rolling_var.rolling(window=20, min_periods=1).quantile(0.75)
    high_vol_regime = rolling_var > vol_regime_threshold

    # Common epsilon for numerical stability
    eps = 1e-12

    # Initialize factor
    factor = pd.Series(np.nan, index=df.index, dtype=float)

    # High volatility regime branch
    intraday_exhaustion = (close - open_) / (high - low + eps)
    avg_volume_5d = volume.rolling(window=5, min_periods=1).mean()
    volume_participation = (volume / (avg_volume_5d + eps)) * (np.abs(close - open_) / (high - low + eps))
    attenuation = intraday_exhaustion * volume_participation
    factor.loc[high_vol_regime] = overnight_momentum.loc[high_vol_regime] * attenuation.loc[high_vol_regime]

    # Low volatility regime branch
    # Compute directional run persistence: max consecutive up-days minus max consecutive down-days over last 8 days
    daily_ret = close.pct_change(fill_method=None).fillna(0)
    up_days = (daily_ret > 0).astype(int)
    down_days = (daily_ret < 0).astype(int)

    def max_consecutive(series):
        # Reset count at zeros
        cumsum = (~series.astype(bool)).cumsum()
        return series.groupby(cumsum).cumsum().groupby(cumsum).max().reindex(series.index)

    max_up_run = up_days.rolling(window=8, min_periods=1).apply(lambda x: max_consecutive(pd.Series(x, index=x.index)).iloc[-1], raw=False)
    max_down_run = down_days.rolling(window=8, min_periods=1).apply(lambda x: max_consecutive(pd.Series(x, index=x.index)).iloc[-1], raw=False)
    run_persistence = max_up_run - max_down_run

    # Range-concentration signal
    low_3d = low.rolling(window=3, min_periods=1).min()
    high_3d = high.rolling(window=3, min_periods=1).max()
    range_concentration = (close - low_3d) / (high_3d - low_3d + eps)

    modulation = run_persistence * range_concentration
    factor.loc[~high_vol_regime] = overnight_momentum.loc[~high_vol_regime] * modulation.loc[~high_vol_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
