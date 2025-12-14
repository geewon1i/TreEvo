import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure the DataFrame is sorted by date
    df = df.sort_index()
    
    # 1.1.1 & 1.1.2: Directional strength signal
    high_low = df['high'] - df['low']
    directional_strength = np.where(high_low == 0, 0, (df['close'] - df['open']) / high_low)
    
    # 1.2.1 & 1.2.2: Gap size and gap fill tendency
    prev_close = df['close'].shift(1)
    gap_size = df['open'] - prev_close
    gap_fill_tendency = np.where(high_low == 0, 0, gap_size / high_low)
    
    # 2.1 & 2.2: Average trade size surge (N=5)
    avg_trade_size = df['amount'] / df['volume']
    N = 5
    avg_trade_size_rolling = avg_trade_size.rolling(window=N + 1, min_periods=1)
    # Count how many of the last N days (excluding today) had lower avg trade size
    def count_lower(x):
        if len(x) < 2:
            return 0
        today = x.iloc[-1]
        past = x.iloc[:-1]
        return (past < today).sum()
    institutional_surge = avg_trade_size_rolling.apply(count_lower, raw=False)
    
    # 3.1 & 3.2: UpMove / (UpMove + DownMove)
    up_move = np.maximum(0, df['high'] - prev_close)
    down_move = np.maximum(0, prev_close - df['low'])
    move_sum = up_move + down_move
    up_ratio = np.where(move_sum == 0, 0.5, up_move / move_sum)
    
    # 4.1, 4.2, 4.3: Candle streaks
    candle_sign = np.sign(df['close'] - df['open'])
    # Replace 0 with previous non-zero sign to avoid breaking streaks; if all zero, treat as positive
    candle_sign_nozero = candle_sign.replace(0, method='ffill').fillna(1)
    
    # Compute streaks
    streak = pd.Series(index=df.index, dtype=int)
    current_streak = 0
    last_sign = 0
    for i, (idx, sign_val) in enumerate(candle_sign_nozero.items()):
        sign_int = int(np.sign(sign_val))
        if sign_int == 0:
            sign_int = 1  # fallback
        if i == 0 or sign_int != last_sign:
            current_streak = 1
        else:
            current_streak += 1
        streak[idx] = current_streak
        last_sign = sign_int
    
    momentum_exhaustion = candle_sign * streak
    
    # 5.1 & 5.2: Extreme event reactions (M=10)
    M = 10
    daily_range = df['high'] - df['low']
    rolling_ranges = daily_range.rolling(window=M, min_periods=1)
    median_range = rolling_ranges.median()
    is_volatile = daily_range > median_range
    
    mid_price = (df['high'] + df['low']) / 2
    close_in_upper_half = (df['close'] >= mid_price).astype(int)
    extreme_reaction = np.where(is_volatile, 
                                np.where(close_in_upper_half, 1, -1) * daily_range,
                                0)
    
    # 6.1, 6.2, 6.3: Multi-day directional ratio (K=5)
    K = 5
    net_direction = (df['close'] - df['open']).rolling(window=K, min_periods=1).sum()
    total_volatility = (df['high'] - df['low']).rolling(window=K, min_periods=1).sum()
    multi_day_ratio = np.where(total_volatility == 0, 0, net_direction / total_volatility)
    
    # Combine all components into a single factor (simple sum for interpretability)
    factor = (
        directional_strength +
        gap_fill_tendency +
        institutional_surge.fillna(0) +
        up_ratio +
        momentum_exhaustion +
        extreme_reaction +
        multi_day_ratio
    )
    
    return factor
