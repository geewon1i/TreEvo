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
    ret_10d = close / close.shift(10) - 1.0

    # Microstructure dispersion: 5-day avg of (High - Low) / (Volume + ε)
    price_range = high - low
    micro_dispersion = (price_range / (volume + epsilon)).rolling(window=5, min_periods=1).mean()

    # Directional entropy over 7-day window
    daily_ret = close.pct_change(fill_method=None)
    up_days = (daily_ret > 0).rolling(window=7, min_periods=1).sum()
    down_days = (daily_ret < 0).rolling(window=7, min_periods=1).sum()
    total_days = up_days + down_days
    total_days = total_days.replace(0, np.nan)

    p_up = up_days / total_days
    p_down = down_days / total_days

    # Handle log(0) by masking
    p_up = p_up.clip(lower=epsilon, upper=1 - epsilon)
    p_down = p_down.clip(lower=epsilon, upper=1 - epsilon)

    entropy = -(p_up * np.log(p_up) + p_down * np.log(p_down))
    entropy = entropy.fillna(0.0)

    # Joint regime score
    joint_regime_score = micro_dispersion * (1.0 + entropy)
    regime_threshold = joint_regime_score.rolling(window=30, min_periods=1).median()

    # Short-term momentum (for low regime)
    ret_2d = close / close.shift(2) - 1.0
    bar_ratio = (high - low) / (np.abs(open_ - close) + epsilon)
    short_mom = ret_2d / (bar_ratio + epsilon)

    # Path asymmetry (for high regime)
    # Compute run-length of consecutive up/down days
    def compute_run_lengths(sign_series):
        run = pd.Series(np.nan, index=sign_series.index)
        current_run = 0
        for i in range(len(sign_series)):
            if pd.isna(sign_series.iloc[i]):
                run.iloc[i] = np.nan
                current_run = 0
            elif sign_series.iloc[i] == 1:
                current_run = current_run + 1 if i > 0 and not pd.isna(run.iloc[i-1]) else 1
                run.iloc[i] = current_run
            else:
                current_run = 0
                run.iloc[i] = 0
        return run

    up_indicator = (daily_ret > 0).astype(int)
    down_indicator = (daily_ret < 0).astype(int)

    run_up = compute_run_lengths(up_indicator)
    run_down = compute_run_lengths(down_indicator)

    # 10-day volatility
    vol_10d = daily_ret.rolling(window=10, min_periods=1).std()

    asymmetry_ratio = (run_up - run_down) / (vol_10d + epsilon)
    modulated_ret = ret_10d * np.tanh(asymmetry_ratio)

    # Final alpha: regime-adaptive
    factor = pd.Series(np.nan, index=df.index)
    low_regime = joint_regime_score < regime_threshold
    factor[low_regime] = short_mom[low_regime]
    factor[~low_regime] = modulated_ret[~low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
