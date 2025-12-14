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

    # 20-day cumulative return
    cum_return_20 = close / close.shift(20) - 1

    # 5-day std of OHLC
    ohlc = pd.concat([open_, high, low, close], axis=1)
    ohlc_std_5 = ohlc.std(axis=1).rolling(window=5, min_periods=1).mean()

    # 5-day avg of ((High - Low) / (Volume + ε)) * std_ohlc
    price_range = high - low
    liquidity_vol_regime_raw = (price_range / (volume + epsilon)) * ohlc_std_5
    regime = liquidity_vol_regime_raw.rolling(window=5, min_periods=1).mean()

    # 30-day median of regime
    regime_median_30 = regime.rolling(window=30, min_periods=1).median()

    # Short-term momentum adjustment
    ret_3 = close / close.shift(3) - 1
    body = close - open_
    sign_body = np.sign(body)
    body_ratio = np.abs(body) / (price_range + epsilon)
    short_mom_adj = ret_3 * (1 + sign_body * body_ratio)

    # Long-term modulation by path asymmetry
    # Compute consecutive up/down runs over last 10 days
    close_diff = close.diff()
    up_mask = close_diff > 0
    down_mask = close_diff < 0

    # Helper function to compute max consecutive True in boolean series over rolling window
    def max_consecutive_true(series, window):
        # Pad with False at beginning to handle initial state
        s = series.copy()
        result = pd.Series(np.nan, index=s.index)
        for i in range(len(s)):
            start = max(0, i - window + 1)
            window_slice = s.iloc[start:i+1]
            if len(window_slice) == 0:
                result.iloc[i] = 0
                continue
            # Group consecutive Trues
            groups = (window_slice != window_slice.shift(1)).cumsum()
            if window_slice.any():
                max_run = window_slice.groupby(groups).sum().max()
                result.iloc[i] = max_run
            else:
                result.iloc[i] = 0
        return result

    up_run = max_consecutive_true(up_mask, 10)
    down_run = max_consecutive_true(down_mask, 10)

    weighted_persistence = (up_run**2 - down_run**2) / (10 + epsilon)

    long_term_mod = cum_return_20 * weighted_persistence

    # Regime-adaptive selection
    factor = pd.Series(np.nan, index=df.index)
    low_regime = regime < regime_median_30
    factor[low_regime] = short_mom_adj[low_regime]
    factor[~low_regime] = long_term_mod[~low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
