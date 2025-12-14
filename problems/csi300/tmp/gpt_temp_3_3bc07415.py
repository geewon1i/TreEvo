import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input has the necessary columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Typical Price (average of high, low, close)
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money Flow = Typical Price * Volume
    money_flow = typical_price * df['volume']

    # Raw Money Flow: positive if today's typical price > yesterday's, else negative
    typical_price_shifted = typical_price.shift(1)
    raw_money_flow = money_flow.copy()
    raw_money_flow = np.where(typical_price > typical_price_shifted, money_flow, -money_flow)

    # Positive and Negative Money Flow over rolling window (e.g., 14 days)
    window = 14
    pos_flow = pd.Series(np.where(raw_money_flow > 0, raw_money_flow, 0), index=df.index)
    neg_flow = pd.Series(np.where(raw_money_flow < 0, -raw_money_flow, 0), index=df.index)

    pos_flow_sum = pos_flow.rolling(window=window, min_periods=1).sum()
    neg_flow_sum = neg_flow.rolling(window=window, min_periods=1).sum()

    # Money Flow Ratio
    mfr = pos_flow_sum / (neg_flow_sum + 1e-12)  # Avoid division by zero

    # Money Flow Index (MFI)
    mfi = 100 - (100 / (1 + mfr))

    # Normalize MFI to [-1, 1] for use as a factor
    normalized_mfi = (mfi - 50) / 50  # maps 0->-1, 50->0, 100->1

    # Additionally, incorporate volume-price confirmation:
    # High volume on up-days should reinforce bullishness
    price_change = df['close'].diff()
    vol_up = np.where(price_change > 0, df['volume'], 0)
    vol_down = np.where(price_change < 0, df['volume'], 0)

    vol_ratio = (
        pd.Series(vol_up, index=df.index).rolling(window=5, min_periods=1).sum() /
        (pd.Series(vol_down, index=df.index).rolling(window=5, min_periods=1).sum() + 1e-12)
    )

    # Combine MFI and volume ratio into a single factor
    # Use z-scores for standardization over a medium-term window (e.g., 60 days)
    combined_raw = normalized_mfi * np.log(vol_ratio + 1)

    # Standardize the combined signal
    factor = combined_raw.rolling(window=60, min_periods=10).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + 1e-12), raw=False
    )

    return factor.astype(float)
