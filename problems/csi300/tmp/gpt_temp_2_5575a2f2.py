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
    micro_dispersion = (high - low) / (volume + epsilon)
    micro_dispersion_avg = micro_dispersion.rolling(window=5, min_periods=1).mean()

    # Directional entropy over 7-day window
    daily_ret = close.pct_change(fill_method=None)
    up_days = (daily_ret > 0).rolling(window=7, min_periods=1).sum()
    down_days = (daily_ret < 0).rolling(window=7, min_periods=1).sum()
    total_obs = up_days + down_days
    # Avoid division by zero
    total_obs = total_obs.where(total_obs > 0, 1.0)
    p_up = up_days / total_obs
    p_down = down_days / total_obs

    # Handle log(0) by masking
    p_up = p_up.clip(lower=epsilon, upper=1 - epsilon)
    p_down = p_down.clip(lower=epsilon, upper=1 - epsilon)

    directional_entropy = -(p_up * np.log(p_up) + p_down * np.log(p_down))
    directional_entropy = directional_entropy.fillna(0.0)

    # Joint regime score
    joint_regime_score = micro_dispersion_avg * (1.0 + directional_entropy)

    # 30-day median of joint regime score
    regime_threshold = joint_regime_score.rolling(window=30, min_periods=1).median()

    # Short-term momentum (when regime is low)
    ret_2d = close / close.shift(2) - 1.0
    prev_close = close.shift(1)
    sign_open_prevclose = np.sign(open_ - prev_close)
    price_range_ratio = (high - low) / (np.abs(open_ - close) + epsilon) + epsilon
    short_mom = ret_2d * sign_open_prevclose / price_range_ratio

    # Path asymmetry (when regime is high)
    # Identify up/down days
    is_up = daily_ret > 0
    is_down = daily_ret < 0

    # Compute run-length encoding for up and down streaks
    def compute_run_lengths(series):
        # Reset index to ensure integer-based logic works
        s = series.reset_index(drop=True)
        run_lengths = pd.Series(np.nan, index=s.index)
        current_run = 0
        for i in range(len(s)):
            if pd.isna(s.iloc[i]) or not s.iloc[i]:
                current_run = 0
            else:
                current_run += 1
            run_lengths.iloc[i] = current_run
        return run_lengths.reindex(series.index)

    up_run = compute_run_lengths(is_up)
    down_run = compute_run_lengths(is_down)

    total_run = up_run + down_run
    asymmetry_weight = (up_run ** 2 - down_run ** 2) / (total_run + epsilon)
    long_signal = ret_10d * (1.0 + asymmetry_weight)

    # Combine based on regime
    factor = pd.Series(np.nan, index=df.index)
    low_regime = joint_regime_score < regime_threshold
    factor[low_regime] = short_mom[low_regime]
    factor[~low_regime] = long_signal[~low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
