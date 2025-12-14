import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure the input has required columns
    required_cols = {'open', 'high', 'low', 'close', 'volume', 'amount'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input DataFrame must contain columns: {required_cols}")

    # Typical Price (TP) = (High + Low + Close) / 3
    tp = (df['high'] + df['low'] + df['close']) / 3

    # Money Flow = Typical Price * Volume
    money_flow = tp * df['volume']

    # Raw Money Flow Change: positive when today's TP > yesterday's TP
    tp_shift = tp.shift(1)
    mf_pos = money_flow.where(tp > tp_shift, 0)
    mf_neg = money_flow.where(tp < tp_shift, 0)

    # Rolling sums over 14 days (only past and current data)
    n = 14
    mf_pos_sum = mf_pos.rolling(window=n, min_periods=1).sum()
    mf_neg_sum = mf_neg.rolling(window=n, min_periods=1).sum()

    # Money Flow Ratio (MFR)
    mfr = mf_pos_sum / mf_neg_sum.replace(0, np.nan)
    mfr = mfr.fillna(0)

    # Money Flow Index (MFI)
    mfi = 100 - (100 / (1 + mfr))

    # Normalized volume spike: current volume vs 20-day average
    vol_avg_20 = df['volume'].rolling(window=20, min_periods=1).mean()
    vol_spike = df['volume'] / vol_avg_20

    # Price change momentum: close vs 5-day lag
    price_mom = df['close'] / df['close'].shift(5) - 1

    # Intraday intensity: (close - open) / (high - low), clipped to avoid division by zero
    intraday_range = df['high'] - df['low']
    intraday_intensity = (df['close'] - df['open']) / intraday_range.replace(0, np.nan)
    intraday_intensity = intraday_intensity.fillna(0)

    # Composite factor: combine MFI divergence, volume spike, momentum, and intraday strength
    # Lower MFI with rising price suggests hidden strength → negative MFI contributes positively
    mfi_divergence = -mfi * price_mom

    factor = (
        0.3 * mfi_divergence +
        0.25 * vol_spike +
        0.25 * price_mom +
        0.2 * intraday_intensity
    )

    # Rank normalization cross-sectionally is not possible without ticker info,
    # so we standardize time-series-wise (z-score over rolling 60-day window)
    factor = factor.rolling(window=60, min_periods=10).apply(
        lambda x: (x.iloc[-1] - x.mean()) / x.std() if x.std() != 0 else 0,
        raw=False
    )

    return factor
