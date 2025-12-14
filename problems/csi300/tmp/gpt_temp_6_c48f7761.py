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
    # Compute short-term momentum: 3-day Close return
    st_mom = close.pct_change(periods=3, fill_method=None)

    # Compute long-term trend: 20-day linear slope of Close
    def rolling_slope(series, window):
        x = np.arange(window)
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            return np.polyfit(x, y, 1)[0]
        return series.rolling(window=window).apply(slope, raw=False)
    
    lt_trend = rolling_slope(close, 20)

    # Estimate liquidity regime via 5-day avg of (Volume × (High - Low) / (Close + ε))
    epsilon = 1e-8
    price_range = high - low
    liquidity_proxy = volume * (price_range / (close + epsilon))
    liq_regime = liquidity_proxy.rolling(window=5, min_periods=1).mean()
    liq_median = liq_regime.rolling(window=30, min_periods=1).median()

    # Intraday pressure
    intraday_pressure = (close - open_) / (price_range + epsilon)

    # Inverse effective spread proxy
    inv_spread_proxy = price_range / (np.abs(close - open_) + epsilon)

    # Overnight gap persistence
    prior_close = close.shift(1)
    overnight_gap = (open_ / (prior_close + epsilon)) - 1
    st_mom_sign = np.sign(st_mom)

    # Bullish conviction and bearish resilience require more days; define placeholders
    # For bullish conviction: sum(Volume * pos daily returns over 10 days) / (sum(Volume) + ε)
    daily_ret = close.pct_change(fill_method=None)
    pos_volume_ret = volume * np.where(daily_ret > 0, daily_ret, 0)
    bullish_conviction = (
        pos_volume_ret.rolling(window=10, min_periods=1).sum() /
        (volume.rolling(window=10, min_periods=1).sum() + epsilon)
    )

    # Bearish resilience: count(consecutive down days <= 2) / 10
    down_days = (daily_ret < 0).astype(int)
    consecutive_down = down_days * (down_days.groupby((down_days != down_days.shift()).cumsum()).cumcount() + 1)
    bearish_resilience = (
        (consecutive_down <= 2).rolling(window=10, min_periods=1).sum() / 10.0
    )

    # Co-movement stability requires sector ETF data — not available in df.
    # Since sector ETF is not provided, we approximate co-movement stability as 1.0
    # (i.e., assume perfect stability due to lack of external data)
    comovement_stability = 1.0

    # Build factor conditionally
    regime_low = liq_regime < liq_median

    # High liquidity branch
    modulated_lt_trend = lt_trend * bullish_conviction * (1 + bearish_resilience) * comovement_stability

    # Low liquidity branch
    scaled_st_mom = st_mom * inv_spread_proxy
    adjusted_st_mom = scaled_st_mom + (overnight_gap * st_mom_sign)

    factor = pd.Series(np.where(regime_low, adjusted_st_mom, modulated_lt_trend), index=df.index)

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
