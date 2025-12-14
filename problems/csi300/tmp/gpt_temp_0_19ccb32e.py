import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the DataFrame is sorted by date
    df = df.sort_index()

    # 1. Directional bias: (close - open) / (high - low), with handling for zero range
    price_range = df['high'] - df['low']
    directional_bias = (df['close'] - df['open']) / price_range
    directional_bias = directional_bias.replace([np.inf, -np.inf], 0).fillna(0)

    # 2. Consecutive up/down days (raw count of streaks)
    returns = df['close'].diff()
    signs = np.sign(returns)
    signs = signs.fillna(0)

    # Initialize streak array
    streak = pd.Series(index=df.index, dtype='int64')
    current_streak = 0
    prev_sign = 0

    for i, idx in enumerate(df.index):
        curr_sign = signs.loc[idx]
        if curr_sign == 0:
            current_streak = 0
        elif curr_sign == prev_sign:
            current_streak += np.sign(current_streak) if current_streak != 0 else curr_sign
        else:
            current_streak = curr_sign
        streak.loc[idx] = current_streak
        prev_sign = curr_sign

    # Cap streak at ±3 for interpretability and stability
    streak = streak.clip(-3, 3)

    # 3. Signed volume: volume * sign(close - open)
    signed_volume = df['volume'] * np.sign(df['close'] - df['open'])

    # 4. Average trade size = amount / volume (when volume > 0)
    avg_trade_size = df['amount'] / df['volume']
    avg_trade_size = avg_trade_size.replace([np.inf, -np.inf], 0).fillna(0)

    # Flag days where avg trade size > 5-day median (using only past data)
    median_5d = avg_trade_size.rolling(window=5, min_periods=1).median().shift(1)
    large_trades = (avg_trade_size > median_5d).astype(int)

    # 5. Momentum-reversal interaction: today's return * yesterday's return
    daily_return = df['close'].pct_change()
    momentum_reversal = daily_return * daily_return.shift(1)
    momentum_reversal = momentum_reversal.fillna(0)

    # 6. New 5-day highs minus new 5-day lows (using only past 5 days including today)
    high_5d = df['high'].rolling(window=5, min_periods=1).max()
    low_5d = df['low'].rolling(window=5, min_periods=1).min()
    new_highs = (df['high'] >= high_5d).astype(int)
    new_lows = (df['low'] <= low_5d).astype(int)
    net_new_extremes = new_highs - new_lows

    # Combine all components into a single interpretable alpha factor
    # Each term is scaled intuitively; no normalization across time or assets
    alpha = (
        directional_bias +
        0.1 * streak +
        1e-6 * signed_volume +
        0.5 * large_trades +
        100 * momentum_reversal +
        net_new_extremes
    )

    return alpha
