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
    ret_10d = (close / close.shift(10)) - 1

    # Microstructure regime proxy: (High - Low) / (Volume + ε)
    intraday_range = high - low
    noise_proxy = intraday_range / (volume + epsilon)
    regime_proxy = noise_proxy.rolling(window=5, min_periods=1).mean()
    regime_threshold = regime_proxy.rolling(window=30, min_periods=1).median()

    # Short-term momentum and scaling factor for low-regime
    ret_3d = (close / close.shift(3)) - 1
    intraday_noise = intraday_range / (np.abs(open_ - close) + epsilon)
    short_mom_scaled = ret_3d / (intraday_noise + epsilon)

    # For high-regime: entropy, upside strength, downside inertia
    daily_ret = close.pct_change(fill_method=None)
    sign_ret = np.sign(daily_ret)
    # Encode runs: we'll use a rolling window to count unique sign patterns over 10 days
    def compute_entropy(window):
        if len(window) < 10 or window.isna().any():
            return np.nan
        signs = window.astype(int)
        # Convert sequence of signs into a tuple to hash
        pattern = tuple(signs)
        # Since we only care about diversity, we approximate entropy by counting distinct transitions
        # Simpler proxy: number of sign changes + 1 = number of runs
        runs = 1
        for i in range(1, len(signs)):
            if signs[i] != signs[i-1]:
                runs += 1
        # Normalize runs to [1,10], then invert so higher entropy = more randomness = lower score
        entropy_score = runs / 10.0
        return entropy_score

    # Apply rolling entropy (approximated by run count)
    runs_series = daily_ret.rolling(window=10).apply(
        lambda x: pd.Series([1] + [1 if x.iloc[i] * x.iloc[i-1] <= 0 else 0 for i in range(1, len(x))]).sum(),
        raw=False
    )
    entropy_score = runs_series / 10.0
    entropy_score.replace(0, np.nan, inplace=True)

    # Upside strength and downside inertia
    pos_ret = daily_ret.where(daily_ret > 0, 0)
    neg_ret = daily_ret.where(daily_ret < 0, 0).abs()
    vol_weighted_up = (volume * pos_ret).rolling(window=10, min_periods=1).sum()
    vol_weighted_down = (volume * neg_ret).rolling(window=10, min_periods=1).sum()
    total_vol = volume.rolling(window=10, min_periods=1).sum()
    upside_strength = vol_weighted_up / (total_vol + epsilon)
    downside_inertia = vol_weighted_down / (total_vol + epsilon)
    asymmetry_ratio = upside_strength / (downside_inertia + epsilon)

    # High-regime modulated return
    high_regime_factor = ret_10d * asymmetry_ratio / (entropy_score + epsilon)

    # Regime selection
    is_low_regime = regime_proxy < regime_threshold
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[is_low_regime] = short_mom_scaled.loc[is_low_regime]
    factor.loc[~is_low_regime] = high_regime_factor.loc[~is_low_regime]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
