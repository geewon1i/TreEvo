import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure required columns exist
    required_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Primitive Features
    close = df['close']
    open_ = df['open']
    high = df['high']
    low = df['low']
    volume = df['volume']
    amount = df['amount']

    range_ = high - low
    body = (close - open_).abs()
    direction = np.sign(close - open_)

    vwap_est = amount / volume
    vwap_est = vwap_est.where(volume > 1e-8, np.nan)

    # Derived Ratios
    close_over_vwap = close / vwap_est
    close_over_vwap = close_over_vwap.where(vwap_est > 1e-8, np.nan)

    range_over_close = range_ / close
    range_over_close = range_over_close.where(close > 1e-8, np.nan)

    body_over_range = body / range_
    body_over_range = body_over_range.where(range_ > 1e-8, np.nan)

    # Temporal Patterns - Single-day
    gap = open_ - close.shift(1)
    intraday_mom = close - open_
    reversal_strength = (high + low) / 2 - close

    # Multi-day sequences (causal only)
    price_change_1d = close - close.shift(1)
    price_change_3d = close - close.shift(3)
    price_change_5d = close - close.shift(5)

    cumvol_3d = volume.rolling(window=3, min_periods=1).sum()
    cumvol_5d = volume.rolling(window=5, min_periods=1).sum()

    # Consecutive up/down days
    up_day = (close > close.shift(1)).astype(int)
    down_day = (close < close.shift(1)).astype(int)
    
    def count_consecutive(series):
        result = pd.Series(index=series.index, dtype='float64')
        count = 0
        for i in range(len(series)):
            if pd.isna(series.iloc[i]) or series.iloc[i] == 0:
                count = 0
            else:
                count += 1
            result.iloc[i] = count
        return result

    consec_up = count_consecutive(up_day)
    consec_down = count_consecutive(down_day)

    recent_volatility = range_.rolling(window=5, min_periods=1).sum()

    # Regime flags
    high_volume_day = (volume > 1.5 * volume.shift(1)).astype(int)
    large_range_day = (range_ > 1.8 * range_.shift(1)).astype(int)

    # Interaction Constructs
    vol_weighted_range = range_ * volume
    amount_driven_mom = price_change_1d * amount
    absorption = body * volume

    upper_shadow = high - np.maximum(open_, close)
    lower_shadow = np.minimum(open_, close) - low
    shadow_imbalance = upper_shadow - lower_shadow

    gap_fill_ratio = intraday_mom / gap
    gap_fill_ratio = gap_fill_ratio.where(gap.abs() > 1e-8, np.nan)

    avg_vol_3d = volume.rolling(window=3, min_periods=1).mean()
    volume_surge = volume - avg_vol_3d

    # Candidate factor: Shadow Imbalance weighted by Volume Surge
    # Intuition: Strong buying/selling pressure reflected in shadow asymmetry amplified by unusual volume
    factor = shadow_imbalance * volume_surge

    # Ensure no future data leakage
    factor = factor.copy()

    return factor
