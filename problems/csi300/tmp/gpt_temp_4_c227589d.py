import pandas as pd
import numpy as np
import pandas as pd
import numpy as np
from scipy.stats import linregress

def heuristics_v2(df):
    # Ensure the DataFrame is sorted by date
    df = df.sort_index()
    
    close = df['close']
    
    # Short-term price acceleration
    # 3-day cumulative return
    ret_3d = close.pct_change(periods=3)
    # 5-day prior momentum: momentum ending 5 days ago (i.e., 3-day return shifted by 5)
    prior_ret_3d = ret_3d.shift(5)
    # Acceleration: current 3d return minus prior 3d return
    acceleration = ret_3d - prior_ret_3d

    # Medium-term trend consistency
    # 20-day cumulative return
    ret_20d = close.pct_change(periods=20)
    
    # 10-day moving average slope via linear regression
    def rolling_slope(series, window=10):
        slopes = pd.Series(index=series.index, dtype='float64')
        for i in range(window - 1, len(series)):
            y = series.iloc[i - window + 1:i + 1].values
            x = np.arange(window)
            # Use scipy's linregress to get slope
            slope, _, _, _, _ = linregress(x, y)
            slopes.iloc[i] = slope
        return slopes

    slope_10d = rolling_slope(close, window=10)
    
    # Alignment: check if 20-day return and 10-day slope have same sign
    aligned = (ret_20d >= 0) == (slope_10d >= 0)
    
    # Volatility-adjusted trend reliability
    # 5-day close-to-close std deviation
    vol_5d = close.pct_change().rolling(window=5).std()
    # Avoid division by zero
    vol_5d = vol_5d.replace(0, np.nan)
    trend_snr = ret_20d / vol_5d

    # Synthesize conviction score
    conviction = pd.Series(index=close.index, dtype='float64')
    
    # Where aligned: boost by trend_snr
    aligned_mask = aligned.fillna(False)
    conviction[aligned_mask] = acceleration[aligned_mask] * trend_snr[aligned_mask]
    
    # Where misaligned: suppress based on divergence magnitude
    misaligned_mask = ~aligned_mask
    divergence = acceleration[misaligned_mask] * (-1)  # opposite direction
    # Suppress signal: scale down by trend_snr (if trend_snr is high, suppression stronger)
    # But ensure we don't amplify noise when trend_snr is low; use absolute acceleration scaled inversely by SNR
    # If trend_snr is NaN or zero, default to zero
    snr_safe = trend_snr.copy()
    snr_safe = snr_safe.where(snr_safe.notna() & (snr_safe != 0), 1.0)
    suppression_factor = 1.0 / (1.0 + snr_safe.abs())
    conviction[misaligned_mask] = acceleration[misaligned_mask] * suppression_factor[misaligned_mask]

    # Forward-fill initial NaNs if needed, but typically leave as NaN
    return conviction
