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
    # Step 1: Compute 10-day cumulative return
    ret_10d = close / close.shift(10) - 1.0

    # Step 2: Behavioral regime detection via entropy of signed intraday moves
    signed_move = np.sign(close - open_)
    # Replace 0 with 1 to avoid zero signs (neutral days treated as positive for stability)
    signed_move = signed_move.replace(0, 1)

    def rolling_entropy(s, window):
        ent = pd.Series(index=s.index, dtype=float)
        for i in range(window - 1, len(s)):
            window_vals = s.iloc[i - window + 1:i + 1]
            counts = window_vals.value_counts()
            probs = counts.values / window
            ent.iloc[i] = entropy(probs, base=2)
        return ent

    entropy_5d = rolling_entropy(signed_move, 5)
    entropy_median_30d = entropy_5d.rolling(window=30, min_periods=1).median()

    # Regime mask: low entropy = ordered regime
    ordered_regime = entropy_5d < entropy_median_30d

    # Step 3: Ordered regime logic
    momentum_acc = (close / close.shift(3)) - (close.shift(3) / close.shift(6))
    epsilon = 1e-8
    closing_range_pressure = (close - low) / (high - low + epsilon)
    factor_ordered = momentum_acc * closing_range_pressure

    # Step 4: Disordered regime logic
    # Since GICS sector info is not available in df, we approximate cross-sectional context using market-wide ranking
    # In practice, one would group by sector; here we rank globally as a fallback
    ret_5d = close.pct_change(periods=5, fill_method=None)
    # Rank: higher return => higher rank (1 = lowest, N = highest)
    rank_5d = ret_5d.rank(method='average', pct=True)
    
    # Volume-sustained upside persistence over 10 days
    up_days = (close > close.shift(1)).astype(float)
    vol_up_10d = (volume * up_days).rolling(window=10, min_periods=1).sum()
    vol_total_10d = volume.rolling(window=10, min_periods=1).sum()
    upside_persistence = vol_up_10d / (vol_total_10d + epsilon)
    
    factor_disordered = ret_10d * rank_5d * upside_persistence

    # Combine regimes
    factor = pd.Series(index=df.index, dtype=float)
    factor.loc[ordered_regime.fillna(False)] = factor_ordered.loc[ordered_regime.fillna(False)]
    factor.loc[~ordered_regime.fillna(True)] = factor_disordered.loc[~ordered_regime.fillna(True)]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
