import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input has the necessary columns
    required_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Typical Price
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money Flow
    money_flow = typical_price * df['volume']

    # Raw Money Flow Ratio over 5-day window
    mf_pos = money_flow.where(df['close'] > df['close'].shift(1), 0)
    mf_neg = money_flow.where(df['close'] < df['close'].shift(1), 0)

    mf_pos_sum = mf_pos.rolling(window=5, min_periods=1).sum()
    mf_neg_sum = mf_neg.rolling(window=5, min_periods=1).sum()

    # Avoid division by zero
    epsilon = 1e-10
    mf_ratio = mf_pos_sum / (mf_neg_sum + epsilon)

    # Money Flow Index (MFI) approximation
    mfi = 100 - (100 / (1 + mf_ratio))

    # Price-volume trend (PVT)
    price_change_pct = df['close'].pct_change().fillna(0)
    pvt = (price_change_pct * df['volume']).cumsum()

    # Rolling volatility of returns (5-day)
    returns = df['close'].pct_change().fillna(0)
    volatility = returns.rolling(window=5, min_periods=1).std()

    # Normalized volume spike indicator
    avg_volume = df['volume'].rolling(window=20, min_periods=1).mean()
    volume_spike = (df['volume'] - avg_volume) / (avg_volume + epsilon)

    # Combine into a composite factor
    # We want to be long when MFI is not overbought (<80) and volume is supportive
    # and volatility is relatively low (stable accumulation)
    factor = (100 - mfi) * (1 - volatility) * (1 + volume_spike)

    # Rank normalization across assets if multi-asset; but since no groupby info,
    # we assume single asset time series — so we standardize over time
    factor = factor.rolling(window=20, min_periods=1).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + epsilon), raw=False
    )

    return factor.astype(np.float32)
