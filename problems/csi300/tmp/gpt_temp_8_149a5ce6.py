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
    # Compute multi-scale momentum base
    returns = close.pct_change(fill_method=None)
    mom_short = close.pct_change(periods=3, fill_method=None)
    mom_medium = close.pct_change(periods=20, fill_method=None)

    # Detect directional regime using price path asymmetry (10-day window)
    ret_10d = returns.rolling(window=10, min_periods=1)
    pos_ret_sum = ret_10d.apply(lambda x: x[x > 0].sum(), raw=False)
    neg_ret_sum = ret_10d.apply(lambda x: x[x < 0].sum(), raw=False)
    abs_ret_sum = ret_10d.apply(lambda x: np.abs(x).sum(), raw=False)

    # Avoid division by zero
    abs_ret_sum = abs_ret_sum.replace(0, np.nan)
    upside_capture = pos_ret_sum / abs_ret_sum
    downside_capture = -neg_ret_sum / abs_ret_sum  # make positive

    # Regime classification
    bullish_regime = upside_capture > downside_capture

    # Dynamically select momentum horizon based on regime
    selected_mom = pd.Series(np.nan, index=df.index)
    selected_mom[bullish_regime] = mom_medium[bullish_regime]
    selected_mom[~bullish_regime] = mom_short[~bullish_regime]

    # Adjust signal by proximity to recent structural levels (60-day)
    high_60 = high.rolling(window=60, min_periods=1).max()
    low_60 = low.rolling(window=60, min_periods=1).min()

    dist_to_high = (close - high_60) / high_60
    dist_to_low = (close - low_60) / low_60

    # Apply asymmetric damping
    factor = selected_mom.copy()
    # In bullish regime and near 60-day high → reduce signal
    near_high = dist_to_high > -0.05  # within 5% of high
    factor[bullish_regime & near_high] *= 0.7

    # In bearish regime and near 60-day low → amplify signal
    near_low = dist_to_low < 0.05  # within 5% of low
    factor[~bullish_regime & near_low] *= 1.3

    # Note: Sector-relative adjustment is omitted because GICS sector info is not in input df.
    # Per problem statement, only (open, high, low, close, volume, amount) are available.
    # Therefore, skip peer-relative step to comply with input constraints.

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
