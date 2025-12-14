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

    # 10-day cumulative return from Close
    ret_10 = close.pct_change(periods=10, fill_method=None)

    # Liquidity-volatility regime: 5-day avg of (High - Low) / (Volume + ε)
    price_range = high - low
    regime_raw = price_range / (volume + epsilon)
    regime = regime_raw.rolling(window=5, min_periods=1).mean()
    regime_median_30 = regime.rolling(window=30, min_periods=1).median()

    # Short-term momentum adjustment (for low-regime days)
    ret_3 = close.pct_change(periods=3, fill_method=None)
    intraday_strength = (close - open_) / (price_range + epsilon)
    short_adj = 1 + np.sign(close - open_) * intraday_strength
    short_mom = ret_3 * short_adj

    # Long-term modulation by path asymmetry (for high-regime days)
    daily_ret = close.pct_change(fill_method=None)
    up_days = (daily_ret > 0).astype(int)
    down_days = (daily_ret < 0).astype(int)

    # Consecutive up/down counts over last 10 days
    def count_consecutive(series, window=10):
        result = pd.Series(np.nan, index=series.index)
        for i in range(window - 1, len(series)):
            seg = series.iloc[i - window + 1:i + 1].values
            # Count consecutive at end
            count = 0
            for j in reversed(range(len(seg))):
                if seg[j] == 1:
                    count += 1
                else:
                    break
            result.iloc[i] = count
        return result

    U = count_consecutive(up_days, window=10)
    D = count_consecutive(down_days, window=10)
    weight = (U - D) / (U + D + epsilon)
    long_mom = ret_10 * (1 + weight)

    # Regime-based selection
    is_low_regime = regime < regime_median_30
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[is_low_regime] = short_mom.loc[is_low_regime]
    factor.loc[~is_low_regime] = long_mom.loc[~is_low_regime]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
