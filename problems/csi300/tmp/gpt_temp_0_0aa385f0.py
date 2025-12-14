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

    # Log returns
    log_ret = np.log(close / close.shift(1))
    log_ret = log_ret.replace([np.inf, -np.inf], np.nan)

    # 20-day return volatility
    vol_20 = log_ret.rolling(window=20, min_periods=1).std()

    # Sign of log returns for entropy calculation
    sign_ret = np.sign(log_ret)
    sign_ret = sign_ret.replace(0, 1)  # Treat zero returns as positive to avoid zero in sign

    # Rolling 15-day entropy of sign(log-return)
    def rolling_entropy(series, window):
        def entropy_window(x):
            if len(x.dropna()) == 0:
                return np.nan
            values, counts = np.unique(x.dropna(), return_counts=True)
            probs = counts / np.sum(counts)
            entropy = -np.sum(probs * np.log(probs + epsilon))
            return entropy
        return series.rolling(window=window, min_periods=1).apply(entropy_window, raw=False)

    entropy_15 = rolling_entropy(sign_ret, 15)
    median_entropy_30 = entropy_15.rolling(window=30, min_periods=1).median()

    # Regime mask: low volatility regime (entropy < median)
    low_vol_regime = entropy_15 < median_entropy_30

    # Bullish path strength (last 5 days)
    daily_ret = close.pct_change(fill_method=None)
    pos_ret_mask = daily_ret > 0
    price_range = high - low + epsilon
    candle_ratio = (close - open_) / price_range
    weighted_pos_ret = daily_ret.where(pos_ret_mask, 0) * candle_ratio
    bullish_strength = weighted_pos_ret.rolling(window=5, min_periods=1).sum()

    # Morning-afternoon divergence proxy (last 3 days average)
    div_proxy = candle_ratio.rolling(window=3, min_periods=1).mean()
    bullish_factor = bullish_strength * div_proxy

    # Bearish exhaustion and asymmetric pressure
    # Down-run length: count of consecutive negative returns ending today
    neg_ret = daily_ret < 0
    down_run = neg_ret.copy()
    run_count = 0
    for i in range(len(neg_ret)):
        if neg_ret.iloc[i]:
            run_count += 1
        else:
            run_count = 0
        down_run.iloc[i] = run_count
    down_run = down_run.astype(float)

    # Asymmetric pressure index
    numerator = (volume * (high - close)).rolling(window=15, min_periods=1).sum()
    denominator = (volume * (close - low)).rolling(window=15, min_periods=1).sum() + epsilon
    pressure_index = numerator / denominator
    bearish_factor = pressure_index * (1 + down_run / 10.0)

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[low_vol_regime] = bullish_factor.loc[low_vol_regime]
    factor.loc[~low_vol_regime] = bearish_factor.loc[~low_vol_regime]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
