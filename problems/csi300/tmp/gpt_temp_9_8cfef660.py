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
    # Base momentum signal: 10-day cumulative return
    base_momentum = close / close.shift(10) - 1.0

    # Ultra-short path geometry (3-day window)
    # Price trajectory curvature
    epsilon = 1e-8
    curvature = (close - 2 * close.shift(1) + close.shift(2)) / (close.shift(1) + epsilon)

    # Symbolic entropy of return signs over 3-day window
    returns_3d = close.pct_change(fill_method=None)
    signs = np.sign(returns_3d)
    # Map to discrete symbols: +1, -1, 0
    # Compute rolling frequency over last 3 days including today
    def symbolic_entropy_window(s):
        counts = s.value_counts()
        probs = counts / len(s)
        entropy = -np.sum(probs * np.log(probs + epsilon))
        return entropy

    symbolic_entropy = signs.rolling(window=3, min_periods=1).apply(symbolic_entropy_window, raw=False)

    # Intermediate trend stability (20-day window)
    log_close = np.log(close)
    slope_5 = log_close.diff(5)
    slope_20 = log_close.diff(20)
    trend_stability = np.abs(slope_5) / (np.abs(slope_20) + epsilon)

    # Microstructure-aware volume-pressure proxy (5-day)
    price_direction = np.sign(close - open_)
    vol_weighted_dir = (volume * price_direction).rolling(window=5, min_periods=1).sum()
    total_volume = volume.rolling(window=5, min_periods=1).sum()
    volume_pressure_proxy = vol_weighted_dir / (total_volume + epsilon)

    # Dynamic regime fusion
    # Initialize final factor as base momentum
    factor = base_momentum.copy()

    # Regime 1: Low entropy and positive curvature
    cond1 = (symbolic_entropy < 0.8) & (curvature > 0)
    
    # For co-movement burst score: since we don't have peer data,
    # we approximate using autocorrelation of returns with volume weighting
    # as a proxy for synchronized activity
    returns_5d = close.pct_change(5, fill_method=None)
    vol_returns = returns_5d * volume
    # Compute rolling correlation between returns_5d and vol_returns over 5 days
    # Using covariance formula to avoid apply
    roll_window = 5
    cov = (returns_5d.rolling(window=roll_window).mean() * vol_returns.rolling(window=roll_window).mean())
    cov = (returns_5d * vol_returns).rolling(window=roll_window).mean() - cov
    var_r = returns_5d.rolling(window=roll_window).var()
    var_vr = vol_returns.rolling(window=roll_window).var()
    corr_proxy = cov / (np.sqrt(var_r * var_vr) + epsilon)
    co_movement_burst = corr_proxy

    modulated_momentum = base_momentum * (1 + co_movement_burst * volume_pressure_proxy)

    # Regime 2: Unstable trend
    cond2 = (~cond1) & (trend_stability < 0.5)
    inverse_curvature = -curvature / (np.abs(curvature) + epsilon)
    blended_momentum = base_momentum + inverse_curvature * volume_pressure_proxy

    # Apply regimes
    factor = pd.Series(np.where(cond1, modulated_momentum, 
                                np.where(cond2, blended_momentum, base_momentum)), 
                       index=base_momentum.index)

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
