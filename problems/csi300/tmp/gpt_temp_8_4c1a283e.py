import pandas as pd
import numpy as np
import numpy as np
import pandas as pd

def heuristics_v2(df: pd.DataFrame) -> pd.Series:
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df.get("volume", pd.Series(index=df.index, dtype=float)).astype(float)
    amount = df.get("amount", pd.Series(index=df.index, dtype=float)).astype(float)

    # Pre-clean inputs
    close.ffill(inplace=True); open_.ffill(inplace=True)
    high.ffill(inplace=True);  low.ffill(inplace=True)
    volume.ffill(inplace=True); amount.ffill(inplace=True)

    # -----------------------------
    # Compute 10-day cumulative return from Close
    ret_10d = (close / close.shift(10)) - 1.0

    # Detect behavioral regime via 5-day volatility clustering: std(log(High / Low)) over past 5 days
    epsilon = 1e-8
    intraday_range_ratio = high / (low + epsilon)
    log_intraday_range = np.log(intraday_range_ratio)
    vol_5d = log_intraday_range.rolling(window=5, min_periods=1).std()

    # Median of vol_5d over past 30 days
    vol_median_30d = vol_5d.rolling(window=30, min_periods=1).median()

    # Regime mask: True if current vol < median (low-volatility regime)
    low_vol_regime = vol_5d < vol_median_30d

    # ---- Low-volatility regime components ----
    # Intraday path roughness proxy over last 10 days
    price_change_abs = (close - open_).abs()
    hl_range = high - low + epsilon
    roughness_daily = price_change_abs / hl_range
    roughness_10d = roughness_daily.rolling(window=10, min_periods=1).sum()

    # 3-day momentum
    mom_3d = (close / close.shift(3)) - 1.0

    # Inverse closing bias
    closing_bias = (close - open_) / hl_range
    inverse_closing_bias = 1.0 / (closing_bias.abs() + epsilon)

    factor_low_vol = mom_3d * inverse_closing_bias * roughness_10d

    # ---- High-volatility regime components ----
    # Daily returns
    daily_ret = close.pct_change(fill_method=None)

    # Consecutive up/down days over last 10 days
    up_day = daily_ret > 0
    down_day = daily_ret < 0

    # Count consecutive up-days and down-days ending at each day (over rolling window)
    def count_consecutive(series, window=10):
        counts = pd.Series(np.nan, index=series.index)
        for i in range(window - 1, len(series)):
            sub = series.iloc[i - window + 1:i + 1].values
            # Find length of trailing consecutive True values
            j = len(sub) - 1
            while j >= 0 and sub[j]:
                j -= 1
            counts.iloc[i] = len(sub) - 1 - j
        return counts

    consec_up = count_consecutive(up_day, window=10)
    consec_down = count_consecutive(down_day, window=10)

    # Avoid division by zero
    persistence_ratio = consec_up / (consec_down + epsilon)

    # Order-flow pressure proxy
    pos_volume = volume.where(daily_ret > 0, 0.0)
    neg_volume = volume.where(daily_ret < 0, 0.0)
    net_order_flow = (pos_volume - neg_volume).rolling(window=10, min_periods=1).sum()
    total_volume = volume.rolling(window=10, min_periods=1).sum()
    order_flow_pressure = net_order_flow / (total_volume + epsilon)

    factor_high_vol = ret_10d * persistence_ratio * order_flow_pressure

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_vol_regime] = factor_low_vol[low_vol_regime]
    factor[~low_vol_regime] = factor_high_vol[~low_vol_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
