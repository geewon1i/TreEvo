import numpy as np
def heuristics_v2(df):
    # Ensure input has required columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError("DataFrame must contain open, high, low, close, amount, volume")

    df = df.copy()
    df['prev_close'] = df['close'].shift(1)
    
    # 1.1.1 Gap magnitude relative to prior day's range
    df['gap'] = df['open'] - df['prev_close']
    df['prior_range'] = df['high'].shift(1) - df['low'].shift(1)
    df['norm_gap'] = df['gap'] / df['prior_range'].replace(0, np.nan)
    
    # 1.1.2 Sign persistence over past 3 days
    df['gap_sign'] = np.sign(df['gap'])
    df['sign_persistence'] = df['gap_sign'].rolling(window=3).apply(lambda x: (x == x.iloc[-1]).sum(), raw=False)
    
    # 1.2.1 Ratio of abs overnight return to abs intraday return
