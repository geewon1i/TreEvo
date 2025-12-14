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
    
    # 1. Compute 20-day cumulative return from Close
    ret_20 = close.pct_change(periods=20, fill_method=None)
    
    # 2. Detect liquidity-volatility regime
    epsilon = 1e-8
    price_range = high - low
    volume_adj = volume + epsilon
    liquidity_ratio = price_range / volume_adj
    
    # Compute std of OHLC over 5 days
    ohlc = pd.concat([open_, high, low, close], axis=1)
    ohlc_std = ohlc.std(axis=1).rolling(window=5, min_periods=1).mean()
    
    regime_raw = (liquidity_ratio * ohlc_std).rolling(window=7, min_periods=1).mean()
    regime_threshold = regime_raw.rolling(window=25, min_periods=1).median()
    low_regime = regime_raw < regime_threshold

    # 3. Short-term momentum for low regime
    ret_3 = close.pct_change(periods=3, fill_method=None)
    price_direction = np.sign(close - open_)
    intra_day_strength = np.abs(close - open_) / (price_range + epsilon)
    short_mom = ret_3 * (1 + price_direction * intra_day_strength)

    # 4. Path asymmetry for high regime
    daily_ret = close.pct_change(fill_method=None)
    up_days = (daily_ret > 0).astype(int)
    down_days = (daily_ret < 0).astype(int)

    # Count consecutive up/down days in last 10 days
    def count_consecutive(series, direction):
        counts = pd.Series(0, index=series.index, dtype=float)
        current = 0
        for i in range(len(series)):
            if series.iloc[i] == direction:
                current += 1
            else:
                current = 0
            counts.iloc[i] = current
        return counts

    U = count_consecutive((daily_ret > 0).astype(int), 1).rolling(window=10, min_periods=1).max()
    D = count_consecutive((daily_ret < 0).astype(int), 1).rolling(window=10, min_periods=1).max()

    path_asymmetry = (U - D) / (U + D + epsilon)
    long_modulated = ret_20 * path_asymmetry

    # 5. Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_regime] = short_mom[low_regime]
    factor[~low_regime] = long_modulated[~low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
