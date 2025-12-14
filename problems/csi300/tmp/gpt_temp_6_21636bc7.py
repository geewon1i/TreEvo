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
    # Compute medium-term price momentum with exponential weighting (half-life = 3 days)
    # Calculate daily returns
    daily_ret = close.pct_change(fill_method=None)
    
    # Create exponential weights for last 10 days (including today)
    halflife = 3
    decay_factor = 0.5 ** (1 / halflife)
    weights = np.array([decay_factor ** i for i in range(9, -1, -1)])  # [w0, w1, ..., w9] where w0 is oldest
    weights = weights / weights.sum()
    
    # Apply rolling window with exponential weighting
    momentum = daily_ret.rolling(window=10).apply(
        lambda x: np.dot(x, weights) if len(x) == 10 and not x.isna().any() else np.nan,
        raw=False
    )

    # Modulate momentum by intraday stability
    # Compute normalized intraday range: (High - Low) / Open
    intraday_range = (high - low) / open_
    # Compute median of past 15 days
    volatility_median = intraday_range.rolling(window=15, min_periods=10).median()
    # Invert the measure: lower volatility amplifies momentum
    volatility_adjustment = 1.0 / (volatility_median + 1e-8)  # Avoid division by zero

    adjusted_momentum = momentum * volatility_adjustment

    # Gate the final signal with turnover consistency
    # Estimate shares outstanding from amount and close (if close != 0)
    shares_outstanding = amount / close
    shares_outstanding = shares_outstanding.replace([np.inf, -np.inf], np.nan)
    
    # Compute daily turnover ratio
    turnover = volume / shares_outstanding
    turnover = turnover.replace([np.inf, -np.inf], np.nan)
    
    # Assess turnover smoothness via std of log(turnover)
    log_turnover = np.log(turnover + 1e-8)  # Add small constant to avoid log(0)
    turnover_std = log_turnover.rolling(window=20, min_periods=15).std()
    
    # Suppress momentum when turnover is erratic (high std)
    # Use inverse of turnover_std as gating factor
    gating_factor = 1.0 / (turnover_std + 1e-8)
    
    factor = adjusted_momentum * gating_factor
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
