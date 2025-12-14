import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure required columns exist
    required_cols = {'open', 'high', 'low', 'close', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")
    
    # Compute intraday return
    df = df.copy()
    df['intraday_return'] = df['close'] - df['open']
    
    # Rolling window (5 days)
    window = 5
    roll = df['intraday_return'].rolling(window=window, min_periods=1)
    
    # Sum of positive intraday returns over rolling window
    pos_returns = roll.apply(lambda x: x[x > 0].sum(), raw=False)
    
    # Sum of absolute values of negative intraday returns over rolling window
    neg_returns = roll.apply(lambda x: (-x[x < 0]).sum(), raw=False)
    
    # Directional Imbalance
    directional_imbalance = pos_returns - neg_returns
    
    # Price Shadow Asymmetry
    epsilon = 1e-8
    high_low_range = df['high'] - df['low'] + epsilon
    upper_shadow_ratio = (df['high'] - df['close']) / high_low_range
    lower_shadow_ratio = (df['open'] - df['low']) / high_low_range
    net_shadow_skew = upper_shadow_ratio - lower_shadow_ratio
    
    # Local Volume Surge: current volume / median of past 5 days (t-5 to t-1)
    volume_rolling = df['volume'].shift(1).rolling(window=5, min_periods=1)
    median_past_volume = volume_rolling.median()
    volume_ratio = df['volume'] / (median_past_volume + epsilon)
    
    # Skew-Adjusted Imbalance
    skew_adjusted_imbalance = directional_imbalance * net_shadow_skew
    
    # Final Alpha Factor
    alpha = skew_adjusted_imbalance * volume_ratio
    
    return alpha
