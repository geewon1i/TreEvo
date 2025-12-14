import pandas as pd
import numpy as np
def heuristics_v2(df):
    import pandas as pd
    import numpy as np

    # Ensure we work with a copy to avoid modifying input
    df = df.copy()

    # Small epsilon to avoid division by zero
    eps = 1e-9

    # Intraday buying pressure: (close - open) / (high - low + eps)
    intraday_bp = (df['close'] - df['open']) / (df['high'] - df['low'] + eps)

    # Exhaustion gap signal: close near low and volume spike vs last 5 days
    close_to_low = (df['close'] - df['low']) < (df['high'] - df['low'] + eps) * 0.1
    median_vol_5d = df['volume'].rolling(window=5, min_periods=1).median()
    vol_spike = df['volume'] > median_vol_5d
    exhaustion = (close_to_low & vol_spike).astype(int)

    # Reversal via divergence: price up but range contracting
    price_up = df['close'] > df['close'].shift(1)
    range_now = df['high'] - df['low']
    range_prev = range_now.shift(1)
    range_contract = range_now < range_prev
    reversal_divergence = (price_up & range_contract).astype(int)

    # Multi-day directional momentum: signed sum of (close - open) over past 5 days
    daily_ret = df['close'] - df['open']
    mom_5d = daily_ret.rolling(window=5, min_periods=1).sum()

    # Up-day count in last 5 days (binary count)
    up_days = (df['close'] > df['open']).rolling(window=5, min_periods=1).sum()

    # Acceleration: second difference of close
    accel = df['close'] - 2 * df['close'].shift(1) + df['close'].shift(2)
    accel = accel.fillna(0)

    # Extreme behavior: close == high and volume > median of last 5 days
    close_eq_high = (df['close'] >= df['high'] - eps)
    extreme_buy = (close_eq_high & vol_spike).astype(int)

    # Limit-like days: high == low and volume abnormally high (vs 5-day median)
    limit_like = ((df['high'] - df['low']) < eps) & (df['volume'] > median_vol_5d)
    limit_count = limit_like.astype(int).rolling(window=5, min_periods=1).sum()

    # Volume & amount synergy
    typical_price = (df['high'] + df['low']) / 2
    expected_amount = df['volume'] * typical_price
    block_trade = (df['amount'] > expected_amount * 1.5).astype(int)

    # Volume surge: today's volume > sum of previous two days
    vol_surge = df['volume'] > (df['volume'].shift(1) + df['volume'].shift(2))
    vol_surge = vol_surge.fillna(False).astype(int)

    # Turnover intensity change
    turnover_intensity = df['amount'] / (typical_price + eps)
    ti_change = turnover_intensity - turnover_intensity.shift(1)
    ti_change = ti_change.fillna(0)

    # Combine into final alpha factors as per interpretability tree
    alpha1 = (df['close'] - df['open']) * df['volume']
    alpha2 = (df['high'] - df['close']) - (df['close'] - df['low'])
    alpha3 = (df['close'] > df['open']).rolling(window=5, min_periods=1).apply(
        lambda x: (x * df['volume'].loc[x.index]).sum(), raw=False
    )
    alpha4 = df['amount'] - df['amount'].shift(1)
    alpha4 = alpha4.fillna(0)

    # Construct composite factor using interpretable components
    # Weighted combination reflecting buying pressure, momentum, volume conviction, and reversal risk
    factor = (
        0.3 * intraday_bp +
        0.2 * mom_5d +
        0.15 * alpha1 +
        0.1 * up_days +
        0.1 * ti_change +
        0.05 * (-exhaustion) +          # negative: exhaustion is bearish
        0.05 * (-reversal_divergence) + # negative: reversal signal may indicate weakness
        0.05 * extreme_buy
    )

    return factor
