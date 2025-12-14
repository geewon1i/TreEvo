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
    # Construct the alpha factor
    
    # 1. Price path complexity signature
    # 1a. 10-day cumulative return
    cum_ret_10 = close / close.shift(10) - 1.0

    # 1b. Shannon entropy of directional sequence (10-day window)
    returns_sign = np.sign(close.diff())
    returns_sign = returns_sign.replace(0.0, np.nan).fillna(method='pad')  # handle flat days by forward fill sign
    # Create binary up/down: 1 for up, 0 for down
    up_down = (returns_sign > 0).astype(int)
    
    def shannon_entropy(series):
        if len(series.dropna()) < 2:
            return np.nan
        counts = series.value_counts()
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log2(probs))
        return entropy

    entropy = up_down.rolling(window=10, min_periods=5).apply(shannon_entropy, raw=False)

    # 2. Microstructure-driven regime
    # 2a. Volume-profile asymmetry (5-day)
    ret_dir = np.sign(close.diff())
    vol_up = volume.where(ret_dir > 0, 0)
    vol_down = volume.where(ret_dir < 0, 0)
    vol_asymmetry = (vol_up.rolling(5).sum() - vol_down.rolling(5).sum()) / volume.rolling(5).sum().replace(0, np.nan)

    # 2b. Effective spread pressure (3-day, volume-weighted)
    epsilon = 1e-8
    price_pressure = (close - open_) / (high - low + epsilon)
    eff_spread_pressure = (price_pressure * volume).rolling(3).sum() / volume.rolling(3).sum().replace(0, np.nan)

    # 3. Momentum modulation logic
    # Base momentum: 5-day return
    mom_5 = close / close.shift(5) - 1.0

    # Adaptive baseline adjustment: residual of 5-day return vs 20-day MA of close
    ma_20 = close.rolling(20).mean()
    baseline_residual = mom_5 - (close / ma_20 - 1.0)

    # Initialize factor
    factor = pd.Series(np.nan, index=close.index)

    # Conditions
    cond1 = (entropy < 0.7) & (vol_asymmetry > 0.2)
    cond2 = (entropy > 0.95) | (eff_spread_pressure < -0.8)

    # Apply logic
    factor.loc[cond1] = mom_5.loc[cond1] * 1.5  # Amplify momentum
    factor.loc[cond2] = -mom_5.loc[cond2]       # Invert to mean-reversion
    neutral_mask = (~cond1) & (~cond2)
    factor.loc[neutral_mask] = baseline_residual.loc[neutral_mask]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
