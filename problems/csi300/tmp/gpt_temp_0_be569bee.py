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

    # Use a rolling window (e.g., 14 days) for MFI-like calculation
    window = 14
    pos_sum = positive_mf.rolling(window=window, min_periods=1).sum()
    neg_sum = negative_mf.rolling(window=window, min_periods=1).sum()

    # Avoid division by zero
    mfi_ratio = pos_sum / (neg_sum + 1e-12)

    # Money Flow Index approximation (scaled to [0,100])
    mfi = 100 - (100 / (1 + mfi_ratio))

    # Normalize MFI to be centered around 0 (mean-zero over rolling window)
    mfi_centered = mfi - mfi.rolling(window=window, min_periods=1).mean()

    # Additionally, incorporate intraday buying pressure:
    # Ratio of close to open, adjusted for volume
    intraday_strength = (df['close'] / df['open']) * (df['volume'] / df['volume'].rolling(window=5, min_periods=1).mean())

    # Combine MFI deviation and intraday strength
    factor = mfi_centered * intraday_strength

    # Rank normalization across all stocks (if multi-stock), but here we assume single stock time series
    # So we standardize over time using rolling z-score
    factor_smooth = factor.rolling(window=21, min_periods=10).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + 1e-12), raw=False
    )

    return factor_smooth.astype(float)
