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
    ret_10d = close / close.shift(10) - 1

    # Liquidity-volatility regime: 5-day avg of ((High - Low) / (Volume + ε)) * log(1 + abs(Open - Close) / (High - Low + ε))
    price_range = high - low
    price_range = price_range.replace(0, epsilon)
    microstructure_term = np.log(1 + np.abs(open_ - close) / (price_range + epsilon))
    liquidity_vol_regime_raw = (price_range / (volume + epsilon)) * microstructure_term
    regime = liquidity_vol_regime_raw.rolling(window=5, min_periods=1).mean()

    # 30-day median of regime
    regime_median_30d = regime.rolling(window=30, min_periods=1).median()

    # 3-day return
    ret_3d = close / close.shift(3) - 1

    # Consecutive up/down days in last 5 days
    daily_ret = close.pct_change(fill_method=None)
    up_days = (daily_ret > 0).astype(int)
    down_days = (daily_ret < 0).astype(int)

    # Helper to count consecutive occurrences ending at current day
    def count_consecutive(series, window=5):
        counts = pd.Series(index=series.index, dtype=float)
        for i in range(len(series)):
            if i == 0:
                counts.iloc[i] = series.iloc[i]
            else:
                if series.iloc[i] == 1:
                    counts.iloc[i] = counts.iloc[i-1] + 1 if counts.iloc[i-1] != 0 else 1
                else:
                    counts.iloc[i] = 0
        return counts.rolling(window=window, min_periods=1).apply(lambda x: x.iloc[-1], raw=False)

    consec_up = count_consecutive(up_days, window=5)
    consec_down = count_consecutive(down_days, window=5)

    # Momentum in low-regime
    momentum_low_regime = ret_3d * (1 + consec_up / (consec_down + epsilon))

    # Intra-day rhythm asymmetry over last 10 days
    intraday_rhythm = (close - open_) / (price_range + epsilon)
    rhythm_avg_10d = intraday_rhythm.rolling(window=10, min_periods=1).mean()

    # Overnight return sign: Open / PrevClose - 1
    prev_close = close.shift(1)
    overnight_ret = open_ / (prev_close + epsilon) - 1
    overnight_sign = np.sign(overnight_ret)

    # Modulated return in high-regime
    modulated_high_regime = ret_10d * rhythm_avg_10d * overnight_sign

    # Regime-adaptive selection
    factor = pd.Series(index=df.index, dtype=float)
    low_regime_mask = regime < regime_median_30d
    factor[low_regime_mask] = momentum_low_regime[low_regime_mask]
    factor[~low_regime_mask] = modulated_high_regime[~low_regime_mask]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
