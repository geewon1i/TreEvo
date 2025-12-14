import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input has required columns
    required_cols = {'open', 'high', 'low', 'close', 'volume', 'amount'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Typical Price (average of high, low, close)
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money Flow = Typical Price * Volume
    money_flow = typical_price * df['volume']

    # Raw Money Flow Change: compare today's money flow to yesterday's
    mf_delta = money_flow.diff()

    # Positive and Negative Money Flow
    positive_mf = mf_delta.where(mf_delta > 0, 0)
    negative_mf = -mf_delta.where(mf_delta < 0, 0)

    # Use a rolling window (e.g., 14 days) to sum positive and negative money flow
    window = 14
    pos_mf_sum = positive_mf.rolling(window=window, min_periods=1).sum()
    neg_mf_sum = negative_mf.rolling(window=window, min_periods=1).sum()

    # Avoid division by zero
    mfi_ratio = pos_mf_sum / (neg_mf_sum + 1e-12)

    # Money Flow Index (MFI) approximation
    mfi = 100 - (100 / (1 + mfi_ratio))

    # Normalize MFI to be centered around 0 (mean-subtracted over rolling window)
    mfi_norm = mfi - mfi.rolling(window=window, min_periods=1).mean()

    # Additionally, incorporate volume-weighted price momentum
    vw_price = df['amount'] / df['volume']
    vw_price = vw_price.replace([np.inf, -np.inf], np.nan).fillna(method='ffill')
    vw_momentum = vw_price / vw_price.rolling(window=5, min_periods=1).mean() - 1

    # Combine normalized MFI and volume-weighted momentum
    factor = mfi_norm * vw_momentum

    # Rank normalization across assets is not possible here (single asset assumed),
    # so we standardize over time for stability
    factor = factor.rolling(window=21, min_periods=1).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + 1e-12), raw=False
    )

    return factor.astype(np.float32)
