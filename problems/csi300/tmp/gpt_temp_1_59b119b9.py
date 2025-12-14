import pandas as pd
import numpy as np
def heuristics_v2(df):
    import numpy as np
    import pandas as pd

    # Ensure required columns exist
    required_cols = {'open', 'high', 'low', 'close', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")

    df = df.copy()
    eps = 1e-9

    # Prior close
    df['close_prev'] = df['close'].shift(1)

    # 1.2.1.1 Up-move strength: (high - close_prev) when close > open
    up_move = np.where(df['close'] > df['open'], df['high'] - df['close_prev'], 0.0)
    
    # 1.2.1.2 Down-move pressure: (close_prev - low) when close < open
    down_move = np.where(df['close'] < df['open'], df['close_prev'] - df['low'], 0.0)

    # 1.2.2 Gap opening: raw open vs prior close
    gap_open = df['open'] - df['close_prev']

    # 1.3.1 Raw intraday range
    raw_range = df['high'] - df['low']

    # 1.3.2 Close position within range without division: (close - low) * sign(high - low + eps)
    close_position = (df['close'] - df['low']) * np.sign(raw_range + eps)

    # 1.4.1 Volume-energy proxy: volume * |close - open|
    energy = df['volume'] * np.abs(df['close'] - df['open'])

    # 1.4.2 Compare current energy with prior day's
    energy_prev = energy.shift(1)
    energy_change = energy - energy_prev

    # 1.5.1 Short-term momentum: sum of signed price changes over last 3 days
    price_change = df['close'] - df['close'].shift(1)
    momentum_3d = price_change.rolling(window=3, min_periods=1).sum()

    # 1.5.2 Consecutive up/down days count (max 5 days history)
    up_flag = (df['close'] > df['close'].shift(1)).astype(int)
    down_flag = (df['close'] < df['close'].shift(1)).astype(int)

    # Helper to count consecutive occurrences
    def count_consecutive(series):
        result = pd.Series(index=series.index, dtype=float)
        count = 0
        for i in range(len(series)):
            if series.iloc[i] == 1:
                count += 1
            else:
                count = 0
            result.iloc[i] = count
        return result

    consec_up = count_consecutive(up_flag)
    consec_down = count_consecutive(down_flag)
    net_consec = consec_up - consec_down

    # 1.6.1 Long upper shadow: high - max(open, close)
    upper_shadow = df['high'] - np.maximum(df['open'], df['close'])
    # Threshold: 75th percentile of raw_range over last 5 days (causal)
    range_rolling = raw_range.rolling(window=5, min_periods=1)
    threshold = range_rolling.quantile(0.75, interpolation='linear')
    long_upper_shadow = np.where(upper_shadow > threshold, upper_shadow, 0.0)

    # 1.6.2 Exhaustion gap: open significantly above prior high AND volume declining
    prior_high = df['high'].shift(1)
    volume_prev = df['volume'].shift(1)
    exhaustion_gap = np.where(
        (df['open'] > prior_high + raw_range.shift(1) * 0.5) & 
        (df['volume'] < volume_prev * 0.8),
        df['open'] - prior_high,
        0.0
    )

    # Combine all components into a single factor
    # Weights are heuristic and designed to balance magnitudes approximately
    factor = (
        up_move * 1.0 +
        (-down_move) * 1.0 +
        gap_open * 0.5 +
        close_position * 0.1 +
        energy_change * 1e-6 +
        momentum_3d * 1.0 +
        net_consec * 0.5 +
        (-long_upper_shadow) * 0.5 +
        (-exhaustion_gap) * 1.0
    )

    return factor.astype(float)
