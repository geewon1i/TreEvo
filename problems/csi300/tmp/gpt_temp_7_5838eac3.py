import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def heuristics_v2(df):
    # Ensure the DataFrame is sorted by date
    df = df.sort_index()

    # Initialize columns with NaN where needed
    df['overnight_return'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
    df['intraday_return'] = (df['close'] - df['open']) / df['open']

    df['overnight_move_mag'] = (df['open'] - df['close'].shift(1)).abs()
    df['intraday_range'] = df['high'] - df['low']

    df['overnight_activity'] = df['overnight_move_mag'] * df['volume'].shift(1)
    df['intraday_activity'] = df['intraday_range'] * df['volume']

    # Directional streaks: initialize streak counters
    df['overnight_up_streak'] = 0
    df['overnight_down_streak'] = 0
    df['intraday_up_streak'] = 0
    df['intraday_down_streak'] = 0

    # Compute overnight directional streaks
    overnight_direction = np.sign(df['open'] - df['close'].shift(1))
    for i in range(1, len(df)):
        if overnight_direction.iloc[i] > 0:
            df.loc[df.index[i], 'overnight_up_streak'] = df['overnight_up_streak'].iloc[i-1] + 1
            df.loc[df.index[i], 'overnight_down_streak'] = 0
        elif overnight_direction.iloc[i] < 0:
            df.loc[df.index[i], 'overnight_down_streak'] = df['overnight_down_streak'].iloc[i-1] + 1
            df.loc[df.index[i], 'overnight_up_streak'] = 0
        else:
            df.loc[df.index[i], 'overnight_up_streak'] = 0
            df.loc[df.index[i], 'overnight_down_streak'] = 0

    # Compute intraday directional streaks
    intraday_direction = np.sign(df['close'] - df['open'])
    for i in range(len(df)):
        if intraday_direction.iloc[i] > 0:
            if i == 0:
                df.loc[df.index[i], 'intraday_up_streak'] = 1
                df.loc[df.index[i], 'intraday_down_streak'] = 0
            else:
                df.loc[df.index[i], 'intraday_up_streak'] = df['intraday_up_streak'].iloc[i-1] + 1
                df.loc[df.index[i], 'intraday_down_streak'] = 0
        elif intraday_direction.iloc[i] < 0:
            if i == 0:
                df.loc[df.index[i], 'intraday_down_streak'] = 1
                df.loc[df.index[i], 'intraday_up_streak'] = 0
            else:
                df.loc[df.index[i], 'intraday_down_streak'] = df['intraday_down_streak'].iloc[i-1] + 1
                df.loc[df.index[i], 'intraday_up_streak'] = 0
        else:
            df.loc[df.index[i], 'intraday_up_streak'] = 0
            df.loc[df.index[i], 'intraday_down_streak'] = 0

    # Overnight Regime Strength
    df['overnight_regime_strength'] = np.where(
        df['open'] > df['close'].shift(1),
        df['overnight_up_streak'] * df['overnight_activity'],
        -df['overnight_down_streak'] * df['overnight_activity']
    )

    # Intraday Regime Strength
    df['intraday_regime_strength'] = np.where(
        df['close'] > df['open'],
        df['intraday_up_streak'] * df['intraday_activity'],
        -df['intraday_down_streak'] * df['intraday_activity']
    )

    # Intraday Stability Weight
    df['intraday_range_ratio'] = df['intraday_range'] / df['open']
    df['stability_weight'] = 1 / (1 + df['intraday_range_ratio'])

    # Raw Regime Divergence and Stability-Adjusted Alpha
    df['raw_regime_divergence'] = df['overnight_regime_strength'] - df['intraday_regime_strength']
    df['alpha'] = df['raw_regime_divergence'] * df['stability_weight']

    return df['alpha']
