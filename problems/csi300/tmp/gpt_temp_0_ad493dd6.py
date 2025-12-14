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
    prev_close = close.shift(1)
    overnight_return = open_ / prev_close - 1
    intraday_return = close / open_ - 1

    # Volatility regime detection
    intraday_std_7 = intraday_return.rolling(window=7, min_periods=1).std()
    vol_regime_threshold = intraday_std_7.rolling(window=20, min_periods=1).quantile(0.9)
    high_vol_regime = intraday_std_7 > vol_regime_threshold

    # Short-term trend exhaustion in high volatility regime
    sum_intraday_3 = intraday_return.rolling(window=3, min_periods=1).sum()
    rolling_high_3 = intraday_return.rolling(window=3, min_periods=1).max()
    rolling_low_3 = intraday_return.rolling(window=3, min_periods=1).min()
    max_dd_3 = rolling_high_3 - rolling_low_3  # proxy for max drawdown magnitude
    epsilon = 1e-8
    trend_exhaustion = sum_intraday_3 / (max_dd_3 + epsilon)

    # Liquidity resilience proxy
    avg_volume_20 = volume.rolling(window=20, min_periods=1).mean()
    volume_ratio = volume / (avg_volume_20 + epsilon)
    price_range_ratio = (close - low) / (high - low + epsilon)
    liquidity_resilience = volume_ratio * price_range_ratio

    high_vol_factor = trend_exhaustion * liquidity_resilience

    # Multi-scale trend alignment in low volatility regime
    # Short-term slope: linear regression slope over last 5 days on close
    def rolling_slope(series, window):
        x = np.arange(window)
        def slope(y):
            if len(y) < window:
                return 0.0
            return np.polyfit(x, y, 1)[0]
        return series.rolling(window=window).apply(slope, raw=True)

    short_slope = rolling_slope(close, 5)
    # VWAP
    vwap = amount / volume
    vwap.replace([np.inf, -np.inf], np.nan, inplace=True)
    vwap.ffill(inplace=True)
    medium_slope = rolling_slope(vwap, 20)
    alignment = short_slope * medium_slope
    signs_equal = np.sign(short_slope) == np.sign(medium_slope)
    alignment = np.where(signs_equal, np.abs(alignment), -np.abs(alignment))
    alignment = pd.Series(alignment, index=close.index)

    # Session-specific momentum persistence
    pos_overnight = (overnight_return > 0).astype(int)
    consecutive_count = pos_overnight * (pos_overnight.groupby((pos_overnight != pos_overnight.shift(1)).cumsum()).cumcount() + 1)
    weighted_consecutive = consecutive_count.rolling(window=5, min_periods=1).apply(lambda x: x.iloc[-1], raw=False)

    overnight_dir = np.sign(overnight_return)
    intraday_reinforced = (np.sign(intraday_return) == overnight_dir) & (overnight_dir != 0)
    reinforcement_ratio = intraday_reinforced.rolling(window=5, min_periods=1).mean()

    low_vol_factor = weighted_consecutive * reinforcement_ratio

    # Combine regimes
    factor = pd.Series(np.where(high_vol_regime, high_vol_factor, low_vol_factor), index=close.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
