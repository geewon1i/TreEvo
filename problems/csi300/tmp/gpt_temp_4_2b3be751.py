import pandas as pd
import numpy as np
import pandas as pd
import numpy as np
from scipy.stats import linregress

def heuristics_v2(df):
    # Ensure required columns exist
    required_cols = ['close', 'volume', 'amount']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # Estimate shares outstanding from amount and close (amount = price * volume)
    # shares_outstanding = amount / close, but avoid division by zero
    close = df['close'].copy()
    close.replace(0, np.nan, inplace=True)
    shares_outstanding = df['amount'] / close
    shares_outstanding.ffill(inplace=True)
    
    # Handle potential missing values in shares_outstanding
    if shares_outstanding.isnull().all():
        shares_outstanding[:] = 1.0
    else:
        shares_outstanding.bfill(inplace=True)
        shares_outstanding.ffill(inplace=True)
    
    # Daily turnover ratio (Volume / Shares Outstanding)
    turnover = df['volume'] / shares_outstanding
    turnover.replace([np.inf, -np.inf], np.nan, inplace=True)
    turnover.ffill(inplace=True)
    turnover.bfill(inplace=True)
    
    # 10-day average turnover and its volatility (std)
    turnover_10d_avg = turnover.rolling(window=10, min_periods=1).mean()
    turnover_10d_std = turnover.rolling(window=10, min_periods=1).std()
    turnover_volatility = turnover_10d_std / turnover_10d_avg
    turnover_volatility.replace([np.inf, -np.inf], np.nan, inplace=True)
    turnover_volatility.ffill(inplace=True)
    turnover_volatility.bfill(inplace=True)
    
    # Compute 3-day return slope using linear regression on Close prices
    def compute_slope(series):
        if len(series) < 3:
            return np.nan
        x = np.arange(len(series))
        y = series.values
        # Mask out NaNs
        valid = ~np.isnan(y)
        if valid.sum() < 2:
            return np.nan
        slope, _, _, _, _ = linregress(x[valid], y[valid])
        return slope
    
    close_3d_slope = df['close'].rolling(window=3, min_periods=1).apply(compute_slope, raw=False)
    
    # Medium-term trend: 20-day cumulative return
    returns = df['close'].pct_change()
    cum_return_20d = (1 + returns).rolling(window=20, min_periods=1).apply(lambda x: np.prod(x) - 1, raw=True)
    
    # Check for strong recent drawdowns (>10% drop in last 5 days)
    cum_return_5d = (1 + returns).rolling(window=5, min_periods=1).apply(lambda x: np.prod(x) - 1, raw=True)
    no_drawdown = cum_return_5d > -0.10  # True if no severe drawdown
    
    # Medium-term trend direction: sign of 20-day cumulative return
    trend_direction = np.sign(cum_return_20d)
    
    # Combine short-term acceleration with medium-term trend direction
    combined_signal = close_3d_slope * trend_direction
    
    # Apply drawdown filter: set signal to 0 if severe drawdown occurred
    combined_signal = combined_signal.where(no_drawdown, 0.0)
    
    # Scale by inverse of turnover volatility (add small epsilon to avoid division by zero)
    epsilon = 1e-8
    scaled_signal = combined_signal / (turnover_volatility + epsilon)
    
    # Asymmetric response: boost positive trends more than penalizing negative ones
    # For example, multiply positive signals by 1.5, leave negative as is
    final_signal = scaled_signal.copy()
    final_signal = np.where(scaled_signal > 0, scaled_signal * 1.5, scaled_signal)
    
    # Convert to Series with same index as input
    result = pd.Series(final_signal, index=df.index)
    
    # Forward fill any remaining NaNs (though should be minimal)
    result.ffill(inplace=True)
    result.bfill(inplace=True)
    
    return result
