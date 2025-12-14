import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure required columns exist
    required_cols = {'open', 'high', 'low', 'close', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")
    
    eps = 1e-8
    
    # Compute Upper Shadow Ratio
    upper_shadow = df['high'] - np.maximum(df['open'], df['close'])
    total_range = df['high'] - df['low'] + eps
    upper_shadow_ratio = upper_shadow / total_range

    # Compute Lower Shadow Ratio
    lower_shadow = np.minimum(df['open'], df['close']) - df['low']
    lower_shadow_ratio = lower_shadow / total_range

    # Directional Bias Signal
    bullish = df['close'] > df['open']
    bearish = df['close'] < df['open']
    direction = pd.Series(0, index=df.index)
    direction[bullish] = 1
    direction[bearish] = -1

    # Body size (not directly used in final factor but informs logic)
    # body_size = np.where(bullish, df['close'] - df['open'], 
    #                      np.where(bearish, df['open'] - df['close'], 0))

    # Rolling 3-day Volume Slope (using raw differences)
    vol_diff1 = df['volume'].diff(1)  # V_t - V_{t-1}
    vol_diff2 = df['volume'].diff(2) - df['volume'].diff(1)  # (V_{t-1} - V_{t-2}) -> but we need slope over 3 days

    # Better: compute linear regression slope over last 3 days using manual formula
    # For a 3-point window [t-2, t-1, t], slope = ( (x0*y0 + x1*y1 + x2*y2) - 3*x_bar*y_bar ) / (sum(x_i^2) - 3*x_bar^2)
    # But simpler: use covariance with time index [0,1,2]
    def rolling_volume_slope(series, window=3):
        if len(series) < window:
            return pd.Series([np.nan] * len(series), index=series.index)
        slopes = []
        for i in range(len(series)):
            if i < window - 1:
                slopes.append(np.nan)
            else:
                y = series.iloc[i - window + 1:i + 1].values
                x = np.arange(window)
                # Compute slope of y ~ x
                slope = np.cov(x, y)[0, 1] / np.var(x)
                slopes.append(slope)
        return pd.Series(slopes, index=series.index)

    volume_slope = rolling_volume_slope(df['volume'], window=3)

    # Volume trend interpretation:
    # Positive slope → increasing volume trend
    # Negative slope → decreasing volume trend

    # Determine if volume trend supports or contradicts directional bias
    # Support: 
    #   - Bullish (dir=+1) and volume_slope > 0 → support
    #   - Bearish (dir=-1) and volume_slope < 0 → support
    # Contradiction otherwise (excluding zero direction)

    volume_supports = (
        ((direction == 1) & (volume_slope > 0)) |
        ((direction == -1) & (volume_slope < 0))
    )

    volume_contradicts = (
        ((direction == 1) & (volume_slope < 0)) |
        ((direction == -1) & (volume_slope > 0))
    )

    # Net Shadow Imbalance
    net_shadow_imbalance = (upper_shadow_ratio - lower_shadow_ratio) * direction

    # Adjust by volume confirmation
    # If supports: amplify (multiply by >1 factor)
    # If contradicts: invert or attenuate (multiply by negative or small factor)
    # We'll use: factor = 1.5 if supports, -0.5 if contradicts, 1.0 otherwise (e.g., no direction or neutral volume)

    adjustment_factor = pd.Series(1.0, index=df.index)
    adjustment_factor[volume_supports] = 1.5
    adjustment_factor[volume_contradicts] = -0.5

    alpha = net_shadow_imbalance * adjustment_factor

    return alpha
