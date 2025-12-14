import numpy as np
def heuristics_v2(df):
    # Ensure input has required columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError("Input DataFrame must contain: open, high, low, close, amount, volume")

    # Make a copy to avoid modifying original
    df = df.copy()

    # 1.1.1.1 Rolling high-low spread over past 5 days
    df['range'] = df['high'] - df['low']
    df['rolling_range_5'] = df['range'].rolling(window=5, min_periods=1).apply(
        lambda x: (x.iloc[-1] > x[:-1]).sum(), raw=False
    )

    # 1.1.2.1 Closeness of close to high vs low
    df['intraday_momentum'] = (df['close'] - df['low']) - (df['high'] - df['close'])

    # 1.1.2.2 Consecutive days with close > open (raw streak length)
    df['up_day'] = (df['close'] > df['open']).astype(int)
    df['streak'] = df['up_day'].groupby((df['up_day'] != df['up_day'].shift(1)).cumsum()).cumcount() + 1
    df['streak'] = df['streak'] * df['up_day']  # reset to 0 on down days

    # 1.2.1.1-1.2.1.2 Volume imbalance: up-volume minus down-volume over last 5 days
    df['vol_up'] = df['volume'].where(df['close'] > df['open'], 0)
    df['vol_down'] = df['volume'].where(df['close'] < df['open'], 0)
    df['vol_imbalance_5'] = (
        df['vol_up'].rolling(window=5, min_periods=1).sum() -
        df['vol_down'].rolling(window=5, min_periods=1).sum()
    )

    # 1.2.2.1 Large positive return with low volume
