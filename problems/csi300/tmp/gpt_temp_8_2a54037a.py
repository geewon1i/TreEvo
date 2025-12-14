import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure the input DataFrame has the required columns and is sorted by date
    df = df.copy()
    df = df.sort_index()

    # Initialize output series
    factor = pd.Series(index=df.index, dtype='float64')

    # Precompute necessary lagged values
    close_prev = df['close'].shift(1)
    high_prev = df['high'].shift(1)
    low_prev = df['low'].shift(1)
    volume_prev = df['volume'].shift(1)
    amount_prev2 = df['amount'].shift(2)
    volume_prev2 = df['volume'].shift(2)
    close_prev2 = df['close'].shift(2)

    # --- Overnight-Intraday Asymmetry Signal ---
    gap_dir = df['open'] - close_prev
    intraday_rev = df['close'] - df['open']
    asym_signal = gap_dir * np.sign(intraday_rev) * np.abs(intraday_rev)

    # --- Decay-Weighted Aggressive Buying Count ---
    # Define daily buying signature for t, t-1, t-2
    def buying_signature(idx):
        c = df['close'].iloc[idx]
        l = df['low'].iloc[idx]
        h = df['high'].iloc[idx]
        v = df['volume'].iloc[idx]
        v_prev = df['volume'].iloc[idx - 1] if idx - 1 >= 0 else np.nan
        cond1 = (c - l) > (h - c)
        cond2 = v > v_prev if not pd.isna(v_prev) else False
        return cond1 and cond2

    buy_count = pd.Series(index=df.index, dtype='float64')
    decay_weights = [1.0, 0.6, 0.3]

    for i in range(len(df)):
        score = 0.0
        for d, w in enumerate(decay_weights):
            if i - d >= 0:
                if buying_signature(i - d):
                    score += w
        buy_count.iloc[i] = score

    # --- Volatility Compression with Price Extremity Filter ---
    range_curr = df['high'] - df['low']
    range_prev = high_prev - low_prev
    range_contraction = range_curr < (0.75 * range_prev)

    # Compute rolling max/min over t-5 to t-1 (5 days lookback excluding current)
    roll_high_5 = df['high'].rolling(window=5, min_periods=1).max().shift(1)
    roll_low_5 = df['low'].rolling(window=5, min_periods=1).min().shift(1)
    roll_close_5 = df['close'].rolling(window=5, min_periods=1).max().shift(1)
    atr_like = roll_high_5 - roll_low_5
    near_recent_high = df['close'] > (roll_close_5 - 0.1 * atr_like)

    compression_signal = pd.Series(0.0, index=df.index)
    valid_compression = range_contraction & near_recent_high
    compression_signal[valid_compression] = df['open'][valid_compression] - df['close'][valid_compression]

    # --- Hybrid Liquidity-Flow Imbalance ---
    eps = 1e-8
    avg_price_t = df['amount'] / (df['volume'] + eps)
    avg_price_t2 = amount_prev2 / (volume_prev2 + eps)
    turnover_pressure = (avg_price_t - avg_price_t2) * np.sign(df['close'] - df['open'])
    volume_surge = df['volume'] > (1.5 * volume_prev2)
    liquidity_imbalance = turnover_pressure.where(volume_surge, 0.0)

    # Combine all components additively (as per design rules favoring additive constructs)
    factor = (
        asym_signal +
        buy_count +
        compression_signal +
        liquidity_imbalance
    )

    return factor
