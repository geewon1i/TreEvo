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
    money_flow = typical_path = typical_price * df['volume']

    # Positive and negative money flow over rolling window
    mf_diff = money_flow.diff()
    positive_mf = mf_diff.where(mf_diff > 0, 0)
    negative_mf = -mf_diff.where(mf_diff < 0, 0)

    # Use a 14-day rolling window for MFI-like calculation
    window = 14
    pos_mf_sum = positive_mf.rolling(window=window, min_periods=1).sum()
    neg_mf_sum = negative_mf.rolling(window=window, min_periods=1).sum()

    # Avoid division by zero
    mfi_ratio = pos_mf_sum / (neg_mf_sum + 1e-12)
    mfi = 100 - (100 / (1 + mfi_ratio))

    # Normalize MFI to be centered around zero
    mfi_zscore = (mfi - mfi.rolling(window=window, min_periods=1).mean()) / (mfi.rolling(window=window, min_periods=1).std() + 1e-12)

    # Additional feature: normalized intraday momentum
    intraday_return = (df['close'] - df['open']) / df['open']
    volume_ma = df['volume'].rolling(window=5, min_periods=1).mean()
    vol_relative = df['volume'] / (volume_ma + 1e-12)
    intraday_momentum = intraday_return * vol_relative

    # Combine signals: mean of z-scored MFI and intraday momentum (with decay weighting)
    combined = 0.6 * mfi_zscore + 0.4 * intraday_momentum

    # Rank normalization across cross-section (if multiple stocks, but here per time series)
    # Since this is single-series, we apply a rolling percentile-like transform
    factor = combined.rolling(window=21, min_periods=1).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)

    return factor
