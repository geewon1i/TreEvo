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
    # Construct the alpha factor
    epsilon = 1e-8

    # 10-day cumulative return
    ret_10d = (close / close.shift(10)) - 1.0

    # Volatility regime detection: 5-day std of log returns
    log_ret = np.log(close / close.shift(1))
    vol_5d = log_ret.rolling(window=5, min_periods=1).std()
    vol_30d_median = vol_5d.rolling(window=30, min_periods=1).median()
    low_vol_regime = vol_5d < vol_30d_median

    # In low-vol regime: path-aware scaled momentum
    abs_close_open = (close - open_).abs()
    range_hl = high - low
    roughness_3d = (abs_close_open + range_hl).rolling(window=3, min_periods=1).sum()
    momentum_3d = close - close.shift(3)
    scaled_mom_lowvol = momentum_3d * (abs_close_open + epsilon) / (roughness_3d + epsilon)

    # In high-vol regime: asymmetry-modulated momentum
    daily_ret = close.pct_change(fill_method=None)
    up_days = daily_ret > 0
    down_days = daily_ret < 0

    # Identify consecutive runs using sign changes
    sign = np.sign(daily_ret)
    sign_neutral = sign.replace(0.0, np.nan).ffill().fillna(0.0)
    run_id = (sign_neutral != sign_neutral.shift(1)).cumsum()

    # Compute run-based strength/weakness over last 10 days
    vol_weighted_ret = volume * daily_ret.abs()
    upward_strength = pd.Series(np.nan, index=df.index)
    downward_weakness = pd.Series(np.nan, index=df.index)

    for i in range(10, len(df)):
        window_start = max(0, i - 9)
        window_idx = df.index[window_start:i+1]
        runs_in_window = run_id.loc[window_idx]
        rets_in_window = daily_ret.loc[window_idx]
        vwr_in_window = vol_weighted_ret.loc[window_idx]
        up_mask = (rets_in_window > 0)
        down_mask = (rets_in_window < 0)

        up_sum = vwr_in_window[up_mask].sum() if up_mask.any() else 0.0
        down_sum = vwr_in_window[down_mask].sum() if down_mask.any() else epsilon

        upward_strength.iloc[i] = up_sum
        downward_weakness.iloc[i] = down_sum

    upward_strength.ffill(inplace=True)
    downward_weakness.ffill(inplace=True)

    asymmetry_ratio = upward_strength / (downward_weakness + epsilon)
    closing_range_bias = (close - open_) / (high - low + epsilon)
    modulated_mom_highvol = ret_10d * asymmetry_ratio * closing_range_bias

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_vol_regime] = scaled_mom_lowvol[low_vol_regime]
    factor[~low_vol_regime] = modulated_mom_highvol[~low_vol_regime]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
