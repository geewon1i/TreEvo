import pandas as pd
import numpy as np
import numpy as np
import pandas as pd
from scipy.stats import entropy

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
    # Step 1: 15-day cumulative return
    returns = close.pct_change(fill_method=None)
    log_returns = np.log(close / close.shift(1))
    cum_return_15 = (close / close.shift(15)) - 1

    # Step 2: Volatility regime detection
    vol_7 = log_returns.rolling(window=7, min_periods=1).std()
    vol_20_median = vol_7.rolling(window=20, min_periods=1).median()
    low_vol_regime = vol_7 < vol_20_median

    # Step 3: Intraday extremity ratio for low-vol regime
    epsilon = 1e-8
    intraday_ratio = (close - open_) / (high - low + epsilon)
    adjusted_momentum_low_vol = cum_return_15 * intraday_ratio

    # Step 4: Directional entropy for high-vol regime
    def run_length_entropy(signs):
        if len(signs) == 0:
            return 1.0
        runs = []
        current_run = 1
        for i in range(1, len(signs)):
            if signs.iloc[i] == signs.iloc[i-1]:
                current_run += 1
            else:
                runs.append(current_run)
                current_run = 1
        runs.append(current_run)
        # Normalize run lengths to probabilities
        total = sum(runs)
        if total == 0:
            probs = [1.0]
        else:
            probs = [r / total for r in runs]
        # Compute entropy; handle edge cases
        ent = entropy(probs, base=2)
        return ent if not np.isnan(ent) and ent > 0 else 1.0

    # Create sign sequence over rolling window
    signs = np.sign(returns)
    signs = signs.replace(0, method='ffill').fillna(0)

    # Apply entropy calculation over rolling 15-day window
    entropy_series = pd.Series(index=signs.index, dtype=float)
    for i in range(14, len(signs)):
        window_signs = signs.iloc[i-14:i+1]
        ent_val = run_length_entropy(window_signs)
        entropy_series.iloc[i] = ent_val

    # Avoid division by zero; cap entropy at a small positive value
    entropy_series = entropy_series.clip(lower=1e-8)
    inverse_entropy = 1.0 / entropy_series
    adjusted_momentum_high_vol = cum_return_15 * inverse_entropy

    # Combine regimes
    factor = pd.Series(index=df.index, dtype=float)
    factor[low_vol_regime] = adjusted_momentum_low_vol[low_vol_regime]
    factor[~low_vol_regime] = adjusted_momentum_high_vol[~low_vol_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
