import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input DataFrame has the required columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Calculate typical price
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money flow: typical_price * volume
    money_flow = typical_price * df['volume']

    # Calculate raw money flow direction: compare typical price with previous day
    shifted_typical = typical_price.shift(1)
    pos_flow = money_flow.where(typical_price > shifted_typical, 0)
    neg_flow = money_flow.where(typical_price < shifted_typical, 0)

    # Use a 14-day rolling window for MFI-like calculation
    window = 14
    pos_sum = pos_flow.rolling(window=window, min_periods=1).sum()
    neg_sum = neg_flow.rolling(window=window, min_periods=1).sum()

    # Avoid division by zero
    mfi = np.where(neg_sum == 0, 100, 100 - (100 / (1 + pos_sum / neg_sum)))

    # Normalize MFI to [-1, 1] range for factor neutrality
    mfi_series = pd.Series(mfi, index=df.index)
    mfi_normalized = (mfi_series - 50) / 50  # maps [0,100] -> [-1,1]

    # Additionally, incorporate intraday buying pressure:
    # (close - open) / (high - low), smoothed
    intraday_pressure = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-12)
    intraday_smooth = intraday_pressure.rolling(window=5, min_periods=1).mean()

    # Combine MFI signal and intraday pressure
    combined_factor = 0.7 * mfi_normalized + 0.3 * intraday_smooth

    # Rank normalization across cross-section is not needed here since we assume single asset
    # But we standardize over time for stationarity
    factor = combined_factor.rolling(window=21, min_periods=10).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + 1e-12), raw=False
    )

    return factor.astype(float)
