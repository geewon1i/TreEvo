import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure the DataFrame is sorted by date
    df = df.sort_index()
    
    # 1.1.1 Price Resilience
    high_low_diff = df['high'] - df['low']
    resilience = np.where(high_low_diff != 0, (df['close'] - df['open']) / high_low_diff, 0)
    
    # 1.2 Opening Auction Imbalance
    open_imbalance = (df['open'] - df['low']) - (df['high'] - df['open'])
    
    # 1.3 Directional Streak
    daily_return = df['close'].diff()
    direction = np.sign(daily_return)
    direction = direction.replace(0, np.nan).fillna(method='ffill').fillna(0)
    
    # Compute streak length
    streak = pd.Series(index=df.index, dtype=float)
    current_streak = 0
    prev_dir = 0
    for i, date in enumerate(df.index):
        curr_dir = direction.loc[date]
        if i == 0:
            streak.loc[date] = 0
            prev_dir = curr_dir
            continue
        if curr_dir == 0:
            current_streak = 0
        elif curr_dir == prev_dir:
            current_streak += 1
        else:
            current_streak = 1
        streak.loc[date] = current_streak
        prev_dir = curr_dir
    
    # 1.3.2 Streak strength
    abs_return = daily_return.abs()
    streak_strength = streak * abs_return
    
    # 1.4 Volume-weighted closing bias
    mid_price = (df['high'] + df['low']) / 2
    closing_bias = (df['close'] - mid_price) * df['volume']
    
    # 1.5 Gap-fill tendency
    prev_close = df['close'].shift(1)
    gap_fill = pd.Series(0.0, index=df.index)
    gap_up_mask = df['open'] > prev_close
    gap_down_mask = df['open'] < prev_close
    gap_fill.loc[gap_up_mask] = prev_close.loc[gap_up_mask] - df['low'].loc[gap_up_mask]
    gap_fill.loc[gap_down_mask] = df['high'].loc[gap_down_mask] - prev_close.loc[gap_down_mask]
    
    # 1.6.1 Combine resilience and closing bias
    factor_1 = resilience * closing_bias
    
    # 1.6.2 Overnight gap magnitude * gap-fill tendency
    overnight_gap = (df['open'] - prev_close).abs()
    factor_2 = overnight_gap * gap_fill
    
    # 1.6.3 Streak strength as momentum decay indicator
    factor_3 = -streak_strength  # negative because long streaks may indicate exhaustion
    
    # Final factor: combine all three interpretable signals
    final_factor = factor_1 + factor_2 + factor_3
    
    return final_factor
