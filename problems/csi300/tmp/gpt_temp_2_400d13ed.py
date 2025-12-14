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
    # Compute 20-day cumulative return from Close
    ret_20 = close.pct_change(periods=20, fill_method=None)

    # Intraday normalized range proxy
    epsilon = 1e-8
    intraday_proxy = (close - open_) / (high - low + epsilon)

    # Compute entropy of intraday_proxy over rolling 5-day window
    def rolling_entropy(series, window):
        # Normalize probabilities to avoid log(0)
        def entropy_single(x):
            x_clean = x.dropna()
            if len(x_clean) < 2:
                return np.nan
            # Use absolute values and normalize to form a pseudo-probability distribution
            probs = np.abs(x_clean)
            probs = probs / (probs.sum() + epsilon)
            entropy_val = -np.sum(probs * np.log(probs + epsilon))
            return entropy_val
        return series.rolling(window=window, min_periods=1).apply(entropy_single, raw=False)

    entropy_5 = rolling_entropy(intraday_proxy, 5)
    entropy_30_median = entropy_5.rolling(window=30, min_periods=1).median()

    # Regime condition: entropy < 30-day median
    regime_low_entropy = entropy_5 < entropy_30_median

    # Branch 1: Low entropy regime
    # Intraday rhythm proxy: 3-day mean of intraday_proxy
    rhythm_proxy = intraday_proxy.rolling(window=3, min_periods=1).mean()
    # Overnight gap sign: Open - previous close
    prev_close = close.shift(1)
    overnight_gap = open_ - prev_close
    overnight_sign = np.sign(overnight_gap)
    enhanced_momentum = rhythm_proxy * overnight_sign

    # Branch 2: High entropy regime
    # Path curvature adjustment: (10-day return - 5-day return)
    ret_10 = close.pct_change(periods=10, fill_method=None)
    ret_5 = close.pct_change(periods=5, fill_method=None)
    path_curvature = ret_10 - ret_5

    # Run-length of consecutive up-days in past 10 days
    daily_ret = close.pct_change(fill_method=None)
    up_day = daily_ret > 0
    # Compute run-length encoding for up_days
    # Flip boolean to use groupby trick
    up_day_filled = up_day.fillna(False)
    groups = (~up_day_filled).cumsum()
    run_length = up_day_filled.groupby(groups).cumcount() + up_day_filled.astype(int)
    # Get run-length capped at 10 days lookback (we just take current value since it's cumulative)
    # But we want max run-length in last 10 days? However, the spec says "run-length of consecutive up-days in past 10 days"
    # Interpreted as current streak length (which is already computed), but bounded by 10
    run_length_10 = run_length.clip(upper=10)

    adjusted_momentum = path_curvature * run_length_10

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[regime_low_entropy] = enhanced_momentum[regime_low_entropy]
    factor[~regime_low_entropy] = adjusted_momentum[~regime_low_entropy]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
