import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure we work with a copy to avoid modifying the original DataFrame
    df = df.copy()

    # Typical price
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money flow = typical price * volume
    money_flow = typical_price * df['volume']

    # Raw money flow direction: compare typical price to previous day
    shifted_typical = typical_price.shift(1)
    pos_flow = money_flow.where(typical_price > shifted_typical, 0)
    neg_flow = money_flow.where(typical_price < shifted_typical, 0)

    # Rolling window for MFI-like calculation (e.g., 14 days)
    window = 14
    pos_sum = pos_flow.rolling(window=window, min_periods=1).sum()
    neg_sum = neg_flow.rolling(window=window, min_periods=1).sum()

    # Avoid division by zero
    mfi_ratio = pos_sum / (neg_sum + 1e-12)

    # Alternative: use log ratio for stability
    mfi_log_ratio = np.log1p(mfi_ratio)

    # Volume-weighted close volatility: std of close weighted by volume over window
    def vol_weighted_std(series, weights, window):
        def _weighted_std(s, w):
            if len(s) == 0 or w.sum() == 0:
                return np.nan
            weighted_mean = np.average(s, weights=w)
            weighted_var = np.average((s - weighted_mean)**2, weights=w)
            return np.sqrt(weighted_var)
        return series.rolling(window=window).apply(
            lambda x: _weighted_std(x, weights.loc[x.index]), raw=False
        )

    # Approximate volume-weighted volatility of close prices
    vol_weighted_vol = vol_weighted_std(df['close'], df['volume'], window=5)

    # Intraday intensity: (close - open) / (high - low), clipped to avoid inf
    intraday_intensity = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-12)
    intraday_intensity = intraday_intensity.clip(-1, 1)

    # Combine signals: MFI trend, volatility, and intraday intensity
    factor = mfi_log_ratio * intraday_intensity / (vol_weighted_vol + 1e-12)

    # Rank normalization to improve stationarity
    factor_rank = factor.groupby(factor.index).rank(pct=True)
    
    return factor_rank
