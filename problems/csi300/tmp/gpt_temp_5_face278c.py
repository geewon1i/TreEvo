import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure the input DataFrame has the necessary columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Compute cumulative returns for momentum signals
    df = df.copy()
    df['ret'] = df['close'].pct_change()
    
    # Short-term (5-day) and medium-term (20-day) cumulative returns
    df['mom_short'] = df['close'].pct_change(periods=5)
    df['mom_medium'] = df['close'].pct_change(periods=20)

    # Dollar volume = close * volume (amount may be in different units; use close * volume for consistency)
    df['dollar_volume'] = df['close'] * df['volume']
    
    # 1 rolling window for liquidity-adjusted volatility metric
    window_vol = 10
    window_hist = 60

    # 10-day average dollar volume
    avg_dollar_volume = df['dollar_volume'].rolling(window=window_vol, min_periods=1).mean()

    # 10-day average absolute return
    avg_abs_ret = df['ret'].abs().rolling(window=window_vol, min_periods=1).mean()

    # Liquidity-adjusted volatility: scale absolute return by inverse of dollar volume
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    df['liq_adj_vol'] = avg_abs_ret / (avg_dollar_volume + epsilon)

    # Rolling 60-day percentile rank of liquidity-adjusted volatility
    def percentile_rank(x):
        if len(x.dropna()) == 0:
            return np.nan
        return np.searchsorted(np.sort(x.dropna()), x.iloc[-1], side='left') / len(x.dropna())

    df['vol_percentile'] = df['liq_adj_vol'].rolling(window=window_hist, min_periods=1).apply(
        percentile_rank, raw=False
    )

    # Initialize blended momentum
    df['blended_mom'] = np.nan

    # Define regime conditions
    low_vol = df['vol_percentile'] < 0.3
    high_vol = df['vol_percentile'] > 0.7
    moderate_vol = ~(low_vol | high_vol)

    # Apply dynamic blending
    df.loc[low_vol, 'blended_mom'] = 0.3 * df.loc[low_vol, 'mom_short'] + 0.7 * df.loc[low_vol, 'mom_medium']
    df.loc[high_vol, 'blended_mom'] = 0.8 * df.loc[high_vol, 'mom_short'] + 0.2 * df.loc[high_vol, 'mom_medium']
    df.loc[moderate_vol, 'blended_mom'] = 0.5 * df.loc[moderate_vol, 'mom_short'] + 0.5 * df.loc[moderate_vol, 'mom_medium']

    # Non-linear scaling using sigmoid-like transformation (soft clipping)
    # Use tanh scaled to preserve direction and compress extremes
    scaled_signal = np.tanh(df['blended_mom'] * 2)  # multiplier adjusts sensitivity

    return scaled_signal
