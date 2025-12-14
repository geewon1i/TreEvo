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

    # 10-day cumulative return
    ret_10d = (close / close.shift(10)) - 1

    # Component A: 5-day avg of (High - Low) / (Volume + ε)
    price_range = high - low
    component_a_raw = price_range / (volume + epsilon)
    component_a = component_a_raw.rolling(window=5, min_periods=1).mean()

    # Component B: 3-day volatility changepoint score using rolling std(Close, 2) differences
    # First compute rolling std over 2 days
    roll_std_2 = close.rolling(window=2, min_periods=1).std()
    # Then compute absolute difference of this std over 3 days
    vol_diff = roll_std_2.diff().abs()
    component_b = vol_diff.rolling(window=3, min_periods=1).sum()

    # Regime detection: rank(Component A) + rank(Component B) over past 30 days
    # Since we don't have sector info, we do time-series ranking within the asset itself
    # Using rolling window to simulate cross-sectional ranking locally
    def rolling_rank(series, window):
        return series.rolling(window=window, min_periods=1).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)

    rank_a = rolling_rank(component_a, 30)
    rank_b = rolling_rank(component_b, 30)
    regime_score = rank_a + rank_b
    regime_median = regime_score.rolling(window=30, min_periods=1).median()
    low_regime = regime_score < regime_median

    # VWAP approximation using amount and volume
    vwap = amount / (volume + epsilon)

    # Intraday-phase-adjusted 3-day momentum for low regime
    momentum_3d = close - open_.shift(1)
    intraday_phase_weight = (close - vwap) / (high - low + epsilon)
    adjusted_mom_3d = momentum_3d * intraday_phase_weight

    # Liquidity resilience proxy
    sma_vol_10 = volume.rolling(window=10, min_periods=1).mean()
    volume_resilience = (volume / (sma_vol_10 + epsilon))
    price_efficiency = (open_ - close).abs() / (high - low + epsilon)
    liquidity_proxy = volume_resilience * price_efficiency

    low_regime_factor = adjusted_mom_3d * liquidity_proxy

    # Lead-lag asymmetry for high regime
    daily_ret = close.pct_change(fill_method=None)
    vol_change_sign = np.sign(volume.diff())
    ret_sign = np.sign(daily_ret)
    lead_lag_terms = ret_sign * vol_change_sign
    lead_lag_asymmetry = lead_lag_terms.rolling(window=10, min_periods=1).sum()

    # Volume-profile imbalance
    up_volume = volume.where(close > open_, 0)
    down_volume = volume.where(close < open_, 0)
    vol_imbalance = (up_volume.rolling(window=10, min_periods=1).sum() - 
                     down_volume.rolling(window=10, min_periods=1).sum()) / \
                    (volume.rolling(window=10, min_periods=1).sum() + epsilon)

    high_regime_factor = ret_10d * lead_lag_asymmetry * vol_imbalance

    # Combine regimes
    factor = low_regime.astype(float) * low_regime_factor + (~low_regime).astype(float) * high_regime_factor
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
