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
    # Step 1: Compute 20-day return volatility
    log_returns = np.log(close / close.shift(1))
    vol_20 = log_returns.rolling(window=20, min_periods=1).std()

    # Step 2: Detect volatility regime via 5-day rolling entropy of sign(returns)
    returns_sign = np.sign(log_returns)
    # To compute entropy, we count occurrences of -1, 0, +1 in rolling 5-day window
    def rolling_entropy(s):
        # s is a Series of signs over last 5 days
        counts = s.value_counts()
        probs = counts / len(s)
        entropy_val = -np.sum(probs * np.log(probs + 1e-12))  # avoid log(0)
        return entropy_val

    entropy_5 = returns_sign.rolling(window=5, min_periods=1).apply(rolling_entropy, raw=False)
    entropy_median_30 = entropy_5.rolling(window=30, min_periods=1).median()

    low_uncertainty = entropy_5 < entropy_median_30

    # Bullish path strength (last 5 days): sum(Volume * max(0, Close - Open))
    bullish_strength = (volume * np.maximum(0, close - open_)).rolling(window=5, min_periods=1).sum()
    total_volume_5 = volume.rolling(window=5, min_periods=1).sum()
    bullish_ratio = bullish_strength / (total_volume_5 + 1e-12)

    # 10-day momentum
    mom_10 = close / close.shift(10) - 1

    # High uncertainty branch
    # Bearish persistence: count of consecutive down-days in last 8 days
    down_days = (log_returns < 0).astype(int)
    def count_consecutive_down(s):
        # s is boolean-like series; count trailing consecutive 1s
        if len(s) == 0:
            return 0
        count = 0
        for i in range(len(s)-1, -1, -1):
            if s.iloc[i] == 1:
                count += 1
            else:
                break
        return count

    bearish_persistence = down_days.rolling(window=8, min_periods=1).apply(count_consecutive_down, raw=False)

    # Asymmetric pressure index
    buying_pressure = (volume * np.maximum(0, high - close)).rolling(window=5, min_periods=1).sum()
    selling_pressure = (volume * np.maximum(0, close - low)).rolling(window=5, min_periods=1).sum()
    total_vol_5_alt = volume.rolling(window=5, min_periods=1).sum()
    asym_pressure = (buying_pressure - selling_pressure) / (total_vol_5_alt + 1e-12)

    # 5-day return
    ret_5 = close / close.shift(5) - 1

    # Combine regimes
    factor_low = mom_10 * bullish_ratio
    factor_high = ret_5 * asym_pressure

    factor = pd.Series(index=df.index, dtype=float)
    factor[low_uncertainty] = factor_low[low_uncertainty]
    factor[~low_uncertainty] = factor_high[~low_uncertainty]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
