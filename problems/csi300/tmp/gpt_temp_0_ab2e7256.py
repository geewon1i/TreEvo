import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input DataFrame has the required columns
    required_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Sort index just in case
    df = df.sort_index()

    # Initialize factor series
    factor = pd.Series(index=df.index, dtype='float64')

    # 1.1 Momentum curvature via second-order differences
    close = df['close']
    delta1 = close.diff()
    delta2 = delta1.diff()
    factor += delta2

    # 1.2 Exhaustion gaps
    open_t = df['open']
    close_t = df['close']
    high_prev = df['high'].shift(1)
    low_prev = df['low'].shift(1)
    gap_size = (open_t - close_t).abs()
    prev_range = high_prev - low_prev
    exhaustion_gap = pd.Series(0.0, index=df.index)
    exhaustion_condition = gap_size > prev_range
    exhaustion_gap[exhaustion_condition] = df['volume'][exhaustion_condition]
    factor += exhaustion_gap

    # 1.3 Intraday commitment
    open_ = df['open']
    high = df['high']
    low = df['low']
    close_ = df['close']
    commitment_open = (open_ - low) - (high - open_)
    commitment_close = (close_ - low) - (high - close_)
    net_commitment = commitment_open + commitment_close
    factor += net_commitment

    # 1.4 Anomalous execution patterns
    volume = df['volume']
    amount = df['amount']
    vol_6d = volume.rolling(window=6, min_periods=1).apply(lambda x: x[:-1].max() if len(x) > 1 else np.nan, raw=False)
    amt_6d_med = amount.rolling(window=6, min_periods=1).apply(lambda x: np.median(x[:-1]) if len(x) > 1 else np.nan, raw=False)
    amt_6d = amount.rolling(window=6, min_periods=1).apply(lambda x: x[:-1].max() if len(x) > 1 else np.nan, raw=False)
    vol_6d_med = volume.rolling(window=6, min_periods=1).apply(lambda x: np.median(x[:-1]) if len(x) > 1 else np.nan, raw=False)

    cond1 = (volume > vol_6d) & (amount <= amt_6d_med)
    cond2 = (amount > amt_6d) & (volume <= vol_6d_med)
    anomalous_exec = pd.Series(0.0, index=df.index)
    anomalous_exec[cond1] = amount[cond1]
    anomalous_exec[cond2] = volume[cond2]
    factor += anomalous_exec

    # 1.5 Directional persistence (streaks)
    close_dir = np.sign(close.diff())
    streak = pd.Series(0, index=df.index, dtype='int64')
    current_streak = 0
    last_dir = 0
    for i in range(1, len(df)):
        curr_dir = close_dir.iloc[i]
        if curr_dir == 0:
            streak.iloc[i] = 0
            last_dir = 0
        elif curr_dir == last_dir:
            current_streak += 1
            streak.iloc[i] = current_streak
        else:
            current_streak = 1
            streak.iloc[i] = current_streak
            last_dir = curr_dir
    factor += streak

    # 1.6 Supply-demand imbalance from volume spikes
    vol_5d_max = volume.rolling(window=5, min_periods=1).apply(lambda x: x[:-1].max() if len(x) > 1 else np.nan, raw=False)
    return_t = close.pct_change()
