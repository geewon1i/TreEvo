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

    # Constants
    eps = 1e-8

    # Short-term momentum: 3-day Close return
    short_mom = close.pct_change(periods=3, fill_method=None)

    # Long-term trend: 20-day linear slope of Close
    def rolling_slope(series, window):
        x = np.arange(window)
        def slope(y):
            if len(y) < window or y.isna().any():
                return np.nan
            return np.polyfit(x, y, 1)[0]
        return series.rolling(window=window).apply(slope, raw=False)
    
    long_trend = rolling_slope(close, 20)

    # Liquidity regime proxy: 5-day avg of (High - Low) / (Volume + ε)
    price_range = high - low
    liquidity_proxy = (price_range / (volume + eps)).rolling(window=5).mean()
    liquidity_regime_threshold = liquidity_proxy.rolling(window=30).median()
    low_liquidity = liquidity_proxy < liquidity_regime_threshold

    # Components for low liquidity regime
    prev_close = close.shift(1)
    overnight_divergence = (open_ - prev_close) / (price_range + eps)
    intraday_intensity = (np.abs(open_ - close) + eps) / (price_range + eps)
    adj_short_mom = short_mom * intraday_intensity

    # Components for high liquidity regime
    daily_ret = close.pct_change(fill_method=None)
    pos_volume = volume.where(daily_ret > 0, 0)
    bullish_vol_conf = (
        pos_volume.rolling(window=5).sum() 
        / (volume.rolling(window=5).sum() + eps)
    )

    down_days = daily_ret < 0
    bearish_urgency_raw = np.maximum(0, close - low) / (price_range + eps)
    bearish_urgency_masked = bearish_urgency_raw.where(down_days, np.nan)
    bearish_urgency = (
        bearish_urgency_masked.rolling(window=10)
        .apply(lambda x: x.dropna().mean() if len(x.dropna()) > 0 else np.nan, raw=False)
    )

    asymmetric_blend = (
        bullish_vol_conf * long_trend 
        - bearish_urgency * np.abs(long_trend)
    )

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_liquidity] = adj_short_mom[low_liquidity] + overnight_divergence[low_liquidity]
    factor[~low_liquidity] = asymmetric_blend[~low_liquidity]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
