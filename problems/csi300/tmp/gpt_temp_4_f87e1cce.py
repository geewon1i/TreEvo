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
    # Construct multi-scale momentum base
    # Short-term momentum: 5-day cumulative return
    close_5d = close.shift(5)
    short_mom = (close / close_5d - 1).fillna(0)

    # Long-term trend alignment
    sma_60 = close.rolling(window=60, min_periods=1).mean()
    trend_sign = np.sign(close - sma_60)
    long_term_aligned_mom = trend_sign * short_mom.abs()

    # Encode price path as recurrence motif
    # Compute 3-day returns
    ret_3d = close.pct_change(periods=3, fill_method=None).fillna(0)

    # Sliding window pattern matching over past 20 days
    fractal_recurrence = pd.Series(0.0, index=df.index)

    for i in range(20, len(df)):
        current_window = ret_3d.iloc[i-10:i].values  # last 10 days: indices [i-10, i)
        history_window = ret_3d.iloc[i-20:i-10].values  # prior 10 days: [i-20, i-10)

        count = 0
        for j in range(len(current_window) - 2):  # 3-day patterns in current window
            pat = current_window[j:j+3]
            for k in range(len(history_window) - 2):
                hist_pat = history_window[k:k+3]
                if np.allclose(pat, hist_pat, atol=1e-5):
                    count += 1
                    break  # count each current pattern only once
        fractal_recurrence.iloc[i] = count

    # Path resilience: ratio of days closing above open during up-trend (10d EMA slope > 0)
    ema_10 = close.ewm(span=10, min_periods=10).mean()
    ema_slope = ema_10.diff()
    up_trend_mask = ema_slope > 0
    green_days = (close > open_) & up_trend_mask
    path_resilience = (
        green_days.rolling(window=20, min_periods=1)
        .sum() / up_trend_mask.rolling(window=20, min_periods=1).sum()
    ).fillna(0)

    # Infer latent microstructure regime
    epsilon = 1e-8
    daily_flow = (close - open_) / (high - low + epsilon)
    order_flow_proxy = daily_flow.rolling(window=5, min_periods=1).mean()

    vol_5d_min = volume.rolling(window=5, min_periods=1).min()
    vol_30d_median = volume.rolling(window=30, min_periods=1).median()
    liquidity_gap = (vol_5d_min < 0.3 * vol_30d_median).astype(int)

    # Dynamically modulate momentum via cross-scale fusion
    factor = long_term_aligned_mom.copy()

    boost_condition = (fractal_recurrence >= 2) & (liquidity_gap == 0)
    attenuate_condition = path_resilience < 0.4

    factor[boost_condition] *= (1 + order_flow_proxy[boost_condition])
    factor[attenuate_condition] *= np.exp(-long_term_aligned_mom.abs()[attenuate_condition])

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
