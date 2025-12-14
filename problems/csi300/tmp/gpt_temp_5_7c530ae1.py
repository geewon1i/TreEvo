import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input has required columns
    required_cols = {'open', 'high', 'low', 'close', 'volume', 'amount'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Calculate typical price
    typical_price = (df['high'] + df['low'] + df['close']) / 3

    # Money flow (typical price * volume)
    money_flow = typical_price * df['volume']

    # Calculate price change ratio (close / open - 1), handle division by zero
    price_change_ratio = df['close'] / df['open'] - 1
    price_change_ratio = price_change_ratio.replace([np.inf, -np.inf], 0)

    # Normalized money flow: money flow scaled by rolling median over 21 days
    rolling_median_mf = money_flow.rolling(window=21, min_periods=1).median()
    normalized_mf = money_flow / rolling_median_mf
    normalized_mf = normalized_mf.replace([np.inf, -np.inf], 0).fillna(0)

    # Intraday volatility proxy: (high - low) / open
    intraday_volatility = (df['high'] - df['low']) / df['open']
    intraday_volatility = intraday_volatility.replace([np.inf, -np.inf], 0).fillna(0)

    # Volume imbalance: compare current volume to 5-day moving average
    vol_ma5 = df['volume'].rolling(window=5, min_periods=1).mean()
    volume_imbalance = df['volume'] / vol_ma5
    volume_imbalance = volume_imbalance.replace([np.inf, -np.inf], 0).fillna(0)

    # Construct factor: combine signals with economic intuition
    # High money flow relative to history + strong positive price change + low volatility + high volume
    factor = (
        normalized_mf *
        (1 + price_change_ratio) /
        (1 + intraday_volatility) *
        volume_imbalance
    )

    # Rank normalization cross-sectionally if multi-asset; but since index is only date,
    # assume single asset time series → apply time-series z-score over 63-day window
    factor = factor.rolling(window=63, min_periods=1).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + 1e-8), raw=False
    )

    return factor.astype('float32')
