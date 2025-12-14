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

    epsilon = 1e-8

    # 10-day cumulative return from Close
    ret_10d = close / close.shift(10) - 1

    # Component A: 5-day avg of (High - Low) / (Volume + ε)
    component_a = (high - low) / (volume + epsilon)
    component_a = component_a.rolling(window=5, min_periods=1).mean()

    # Component B: 3-day entropy of signed volume imbalance
    signed_volume = np.sign(close - open_) * volume
    # To compute entropy over 3-day window, we treat the 3 values as a distribution
    # Normalize to probabilities (absolute values normalized)
    abs_signed_vol = signed_volume.abs()
    vol_sum_3d = abs_signed_vol.rolling(window=3, min_periods=1).sum()
    prob = abs_signed_vol / (vol_sum_3d + epsilon)
    # Clip to avoid log(0)
    prob = prob.clip(lower=epsilon)
    entropy = -(prob * np.log(prob)).rolling(window=3, min_periods=1).sum()
    component_b = entropy

    # Regime score = rank(Component A) + rank(Component B) over past 20 days
    def rolling_rank(series, window):
        return series.rolling(window=window, min_periods=1).apply(lambda x: pd.Series(x).rank(method='min').iloc[-1], raw=False)

    rank_a = rolling_rank(component_a, 20)
    rank_b = rolling_rank(component_b, 20)
    regime_score = rank_a + rank_b

    median_regime = regime_score.rolling(window=20, min_periods=1).median()

    # Short-term momentum and intraday conviction
    ret_2d = close / close.shift(2) - 1
    intraday_conviction = (close - open_).abs() / (high - low + epsilon)

    # Overnight vs. intraday momentum ratio
    overnight_return = close / open_
    prev_close = close.shift(1)
    intraday_return = open_ / prev_close
    # Avoid division by zero or invalids
    intraday_return = intraday_return.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    overnight_intraday_ratio = overnight_return / intraday_return

    # Volume-phase alignment: correlation between daily returns and signed volume over last 7 days
    daily_ret = close.pct_change(fill_method=None)
    signed_vol = np.sign(daily_ret) * volume  # alternative: sign(Close - Open) * Volume
    # Compute rolling correlation over 7 days
    vol_phase_alignment = daily_ret.rolling(window=7, min_periods=2).corr(signed_vol)
    vol_phase_alignment = vol_phase_alignment.fillna(0)

    # Upside volume strength
    upside_vol = volume * np.maximum(close - open_, 0)
    downside_vol = volume * np.maximum(open_ - close, 0)
    upside_strength = upside_vol.rolling(window=10, min_periods=1).sum() / (downside_vol.rolling(window=10, min_periods=1).sum() + epsilon)

    # Modulated long-term factor
    modulated_factor = ret_10d * overnight_intraday_ratio * vol_phase_alignment * upside_strength

    # Combine regimes
    short_term_factor = ret_2d * intraday_conviction
    factor = pd.Series(index=df.index, dtype=float)
    factor = short_term_factor.where(regime_score < median_regime, modulated_factor)

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
