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
    # Compute 20-day return acceleration: (Close / Close[10] - Close[10] / Close[20])
    close_shift10 = close.shift(10)
    close_shift20 = close.shift(20)
    acceleration = (close / close_shift10) - (close_shift10 / close_shift20)

    # Compute candlestick ordinal patterns for entropy
    # Encode each candle as permutation of [Open, High, Low, Close]
    # We'll assign ranks to OHLC values per day and convert to a tuple pattern
    ohlc = pd.concat([open_, high, low, close], axis=1)
    ohlc.columns = ['O', 'H', 'L', 'C']
    
    # To avoid division by zero in later steps
    epsilon = 1e-10

    # Function to get ordinal pattern as a string
    def get_ordinal_pattern(row):
        values = row.values
        # Get indices that would sort the array
        sorted_indices = np.argsort(values)
        # Create rank array: rank[i] = position of i-th original element in sorted order
        ranks = np.empty_like(sorted_indices)
        ranks[sorted_indices] = np.arange(len(values))
        return tuple(ranks)

    patterns = ohlc.apply(get_ordinal_pattern, axis=1)
    pattern_series = pd.Series(patterns, index=df.index)

    # Map each unique pattern to an integer label for entropy calculation
    pattern_codes = pattern_series.astype('category').cat.codes

    # Rolling Shannon entropy over 5-day window
    def shannon_entropy(series_window):
        if len(series_window) == 0:
            return np.nan
        value_counts = series_window.value_counts()
        probabilities = value_counts / len(series_window)
        entropy = -np.sum(probabilities * np.log2(probabilities + epsilon))
        return entropy

    entropy_5d = pattern_codes.rolling(window=5, min_periods=1).apply(shannon_entropy, raw=False)

    # 30-day median entropy
    median_entropy_30d = entropy_5d.rolling(window=30, min_periods=1).median()

    # Intraday rhythm asymmetry: (Close - Open) / (High - Low + ε)
    intraday_asym = (close - open_) / (high - low + epsilon)
    asym_avg_3d = intraday_asym.rolling(window=3, min_periods=1).mean()

    # Liquidity-adjusted reversal strength components
    # Consecutive down-days in past 5 days
    returns = close.pct_change(fill_method=None)
    down_days = (returns < 0).astype(int)
    def count_consecutive_down(series):
        count = 0
        for val in reversed(series):
            if val == 1:
                count += 1
            else:
                break
        return count
    consecutive_down_5d = down_days.rolling(window=5, min_periods=1).apply(count_consecutive_down, raw=True)

    # Volume surge ratio: Volume / SMA(Volume, 20)
    sma_vol_20 = volume.rolling(window=20, min_periods=1).mean()
    volume_surge_ratio = volume / (sma_vol_20 + epsilon)

    # Blend logic
    regime_low_complexity = entropy_5d < median_entropy_30d
    scaled_acceleration = acceleration * asym_avg_3d
    blended_component = consecutive_down_5d * volume_surge_ratio
    factor = pd.Series(np.where(regime_low_complexity, scaled_acceleration, blended_component), index=df.index)

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
