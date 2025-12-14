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

    # Raw money flow ratio over a rolling window (e.g., 5 days)
    window = 5
    positive_flow = money_flow.where(money_flow > money_flow.shift(1), 0)
    negative_flow = money_flow.where(money_flow < money_flow.shift(1), 0)

    pos_flow_sum = positive_flow.rolling(window=window, min_periods=1).sum()
    neg_flow_sum = negative_flow.rolling(window=window, min_periods=1).sum()

    # Avoid division by zero
    money_ratio = pos_flow_sum / (neg_flow_sum + 1e-12)

    # Money Flow Index-like signal (scaled to -1 to 1)
    mfi_signal = (money_ratio - 1) / (money_ratio + 1)

    # Price-volume trend confirmation
    price_change = df['close'].diff()
    volume_change = df['volume'].diff()
    pvt = (price_change / df['close'].shift(1)) * df['volume']
    pvt_smooth = pvt.rolling(window=3, min_periods=1).mean()

    # Normalized volume surge indicator
    avg_volume = df['volume'].rolling(window=10, min_periods=1).mean()
    volume_surge = (df['volume'] - avg_volume) / (avg_volume + 1e-12)

    # Combine signals
    factor = (
        0.4 * mfi_signal +
        0.3 * np.tanh(pvt_smooth / (pvt_smooth.rolling(window=10, min_periods=1).std() + 1e-12)) +
        0.3 * np.tanh(volume_surge)
    )

    # Rank-normalize cross-sectionally if multi-asset; but since index is date only,
    # we assume single asset → just z-score over time
    factor = factor.rolling(window=20, min_periods=1).apply(
        lambda x: (x.iloc[-1] - x.mean()) / (x.std() + 1e-12), raw=False
    )

    return factor.astype(np.float32)
