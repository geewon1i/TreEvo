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

    # 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1

    # Intraday rhythm: (Close - Open) / (High - Low + ε)
    intraday_rhythm = (close - open_) / (high - low + epsilon)
    
    # Rhythm stability: std of last 3 days' rhythm
    rhythm_rolling = intraday_rhythm.rolling(window=3, min_periods=1)
    rhythm_std_3d = rhythm_rolling.std()
    
    # 5-day median of absolute day-to-day rhythm changes
    rhythm_change = intraday_rhythm.diff().abs()
    rhythm_change_median_5d = rhythm_change.rolling(window=5, min_periods=1).median()
    
    # Regime condition: rhythm stability > median of abs rhythm changes
    regime_condition = rhythm_std_3d > rhythm_change_median_5d

    # Fractal path complexity: count of local extrema in 10-day Close
    def count_local_extrema(series):
        if len(series) < 3:
            return 0
        # Find local maxima and minima
        is_max = (series.shift(1) < series) & (series.shift(-1) < series)
        is_min = (series.shift(1) > series) & (series.shift(-1) > series)
        extrema = (is_max | is_min).astype(int)
        return extrema.sum()

    close_10d = close.rolling(window=10, min_periods=1)
    fractal_complexity = close_10d.apply(count_local_extrema, raw=False)
    fractal_factor = fractal_complexity / (10 + epsilon)

    # Adjusted trend in stable rhythm regime
    adjusted_trend_fractal = ret_20 * (1 + fractal_factor)

    # Overnight gap logic for unstable regime
    overnight_return = open_ / close.shift(1) - 1
    ret_5 = close / close.shift(5) - 1

    # Run-length of same-sign daily returns
    daily_ret = close.pct_change(fill_method=None)
    sign_match = np.sign(daily_ret) == np.sign(daily_ret.shift(1))
    run_length = pd.Series(index=daily_ret.index, dtype=float)
    current_run = 0
    for i in range(len(sign_match)):
        if pd.isna(sign_match.iloc[i]) or not sign_match.iloc[i]:
            current_run = 1
        else:
            current_run += 1
        run_length.iloc[i] = current_run

    # ATR proxy: 5-day average of (High - Low)
    atr_proxy = (high - low).rolling(window=5, min_periods=1).mean()

    # Amplify or attenuate logic
    same_sign = np.sign(overnight_return) == np.sign(ret_5)
    amplify_factor = 1 + run_length / 10.0  # mild amplification
    attenuate_factor = 1 - (overnight_return.abs() / (atr_proxy + epsilon)).clip(0, 1)

    adjusted_trend_gap = ret_20 * np.where(same_sign, amplify_factor, attenuate_factor)

    # Combine regimes
    factor = pd.Series(index=df.index, dtype=float)
    factor = np.where(regime_condition, adjusted_trend_fractal, adjusted_trend_gap)

    # -----------------------------

    factor = pd.Series(factor, index=df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
