import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input has required columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Calculate typical price
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money flow (typical price * volume)
    money_flow = typical_price * df['volume']

    # Raw money flow ratio over a short window (e.g., 5 days)
    mf_pos = money_flow.where(df['close'] > df['close'].shift(1), 0)
    mf_neg = money_flow.where(df['close'] < df['close'].shift(1), 0)

    # Use rolling sum with min_periods=1 to handle start of series
    n = 5
    mf_pos_sum = mf_pos.rolling(window=n, min_periods=1).sum()
    mf_neg_sum = mf_neg.rolling(window=n, min_periods=1).sum()

    # Avoid division by zero
    epsilon = 1e-10
    mf_ratio = mf_pos_sum / (mf_neg_sum + epsilon)

    # Money Flow Index (MFI) approximation
    mfi = 100 - (100 / (1 + mf_ratio))

    # Price-volume trend normalized by amount to capture smart money
    pvt = (df['close'] - df['close'].shift(1)) / df['close'].shift(1) * df['volume']
    pvt_norm = pvt / (df['amount'].replace(0, np.nan) + epsilon)

    # Intraday intensity: how much of the range is captured at close
    intraday_intensity = (df['close'] - df['low']) - (df['high'] - df['close'])
    intraday_intensity /= (df['high'] - df['low'] + epsilon)

    # Combine signals: invert MFI (overbought = bearish), boost with volume confirmation
    factor = -mfi + 50 * pvt_norm + 30 * intraday_intensity

    # Rank normalization across cross-section (if multi-asset); else z-score over time
    # Since we assume single asset time series, use rolling z-score
    factor = factor.rolling(window=20, min_periods=10).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + epsilon), raw=False
    )

    return factor
