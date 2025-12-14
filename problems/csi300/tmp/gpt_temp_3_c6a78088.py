import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input has the necessary columns
    required_cols = {'open', 'high', 'low', 'close', 'amount', 'volume'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Calculate typical price
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money flow (typical price * volume)
    money_flow = typical_price * df['volume']

    # Directional movement: compare typical price to previous day
    tp_shifted = typical_price.shift(1)
    positive_flow = money_flow.where(typical_price > tp_shifted, 0)
    negative_flow = money_flow.where(typical_price < tp_shifted, 0)

    # Use a rolling window (e.g., 14 days) for MFI-like calculation
    window = 14
    pos_flow_sum = positive_flow.rolling(window=window, min_periods=1).sum()
    neg_flow_sum = negative_flow.rolling(window=window, min_periods=1).sum()

    # Avoid division by zero
    mfi = np.where(neg_flow_sum == 0, 100, 
                   np.where(pos_flow_sum == 0, 0,
                            100 - (100 / (1 + pos_flow_sum / neg_flow_sum))))

    # Normalize MFI to [-1, 1] range for factor neutrality
    mfi_series = pd.Series(mfi, index=df.index)
    normalized_mfi = (mfi_series - 50) / 50  # maps [0,100] -> [-1,1]

    # Additionally, incorporate intraday buying pressure: (close - open) / (high - low)
    # Handle zero denominator
    intraday_pressure = (df['close'] - df['open']) / (df['high'] - df['low']).replace(0, np.nan)
    intraday_pressure = intraday_pressure.fillna(0)

    # Combine MFI and intraday pressure with decay weighting (more recent intraday matters more)
    combined_factor = 0.7 * normalized_mfi + 0.3 * intraday_pressure

    # Optional: z-score normalize over a trailing window (e.g., 60 days) for stationarity
    factor_zscore = combined_factor.rolling(window=60, min_periods=10).apply(
        lambda x: (x.iloc[-1] - x.mean()) / x.std() if x.std() != 0 else 0, raw=False
    )

    return factor_zscore.astype('float64')
