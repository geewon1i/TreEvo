import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure the input DataFrame has the required columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")
    
    # Compute daily returns
    close = df['close']
    returns = close.pct_change()
    
    # Multi-horizon momentum signal
    cum_ret_5 = close.pct_change(periods=5)
    cum_ret_20 = close.pct_change(periods=20)
    
    # Avoid division by zero or NaN; use safe ratio
    momentum_acceleration = cum_ret_5 / cum_ret_20
    momentum_acceleration = momentum_acceleration.replace([np.inf, -np.inf], np.nan)
    
    # Market liquidity condition
    vol_10 = df['volume'].rolling(window=10).mean()
    vol_60 = df['volume'].rolling(window=60).mean()
    liquidity_ratio = df['volume'] / vol_60
    liquidity_ratio = liquidity_ratio.replace([np.inf, -np.inf], np.nan)
    
    # Identify high/low liquidity regime
    high_liquidity = liquidity_ratio > 1.0
    low_liquidity = liquidity_ratio < 1.0
    
    # Near-term volatility
    vol_5 = returns.rolling(window=5).std()
    vol_60_median = returns.rolling(window=60).apply(lambda x: x.median(), raw=False)
    low_volatility = vol_5 < vol_60_median
    high_volatility = vol_5 >= vol_60_median
    
    # Composite regime definitions
    strong_trend = high_liquidity & low_volatility
    fragile_price = low_liquidity & high_volatility
    neutral_regime = ~(strong_trend | fragile_price)
    
    # Adaptive scaling
    scaled_factor = momentum_acceleration.copy()
    
    # Amplify in strong trend (e.g., multiply by 1.5)
    scaled_factor.loc[strong_trend] = momentum_acceleration.loc[strong_trend] * 1.5
    
    # Attenuate in fragile price action (e.g., multiply by 0.5)
    scaled_factor.loc[fragile_price] = momentum_acceleration.loc[fragile_price] * 0.5
    
    # Neutral regime remains unscaled (already copied)
    
    # Forward-fill any remaining NaNs due to rolling windows
    scaled_factor.ffill(inplace=True)
    
    return scaled_factor
