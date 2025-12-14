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

    # 20-day cumulative return
    ret_20 = close / close.shift(20) - 1

    # Log returns for volatility
    log_ret = np.log(close / close.shift(1))
    vol_10 = log_ret.rolling(window=10, min_periods=1).std()
    vol_40_median = vol_10.rolling(window=40, min_periods=1).median()

    # Volatility regime mask
    low_vol_regime = vol_10 < vol_40_median

    # --- Low volatility branch ---
    # 3-day returns
    ret_3 = close / close.shift(3) - 1
    # Positive 3-day returns over past 8 days (sum of last 8 values where ret_3 > 0)
    pos_ret_3_mask = ret_3 > 0
    pos_ret_3_sum = ret_3.where(pos_ret_3_mask, 0).rolling(window=8, min_periods=1).sum()

    # Overnight gap resilience: (Open - PrevClose) / (High - Low + ε)
    prev_close = close.shift(1)
    overnight_gap = (open_ - prev_close) / (high - low + epsilon)
    # Identify up-days: close > prev_close
    up_days = close > prev_close
    # For last 5 up-days, average overnight_gap
    overnight_resilience = (
        overnight_gap.where(up_days)
        .rolling(window=5, min_periods=1)
        .apply(lambda x: x.dropna().mean() if len(x.dropna()) > 0 else 0.0, raw=False)
    )
    overnight_resilience = overnight_resilience.fillna(0.0)

    low_vol_factor = pos_ret_3_sum * overnight_resilience

    # --- High volatility branch ---
    # Days since last 5% drop and 5% rally
    drop_5pct = close <= close.shift(1) * 0.95
    rally_5pct = close >= close.shift(1) * 1.05

    def days_since(series):
        idx = series[::-1].cumsum()[::-1]
        days = series.shape[0] - np.arange(series.shape[0]) - 1
        result = pd.Series(np.nan, index=series.index)
        cumsum_val = 0
        for i in range(len(series)):
            if series.iloc[i]:
                cumsum_val = 0
            else:
                if i > 0:
                    cumsum_val += 1
            result.iloc[i] = cumsum_val
        return result

    days_since_drop = days_since(drop_5pct)
    days_since_rally = days_since(rally_5pct)

    downside_hysteresis = days_since_drop / (days_since_rally + epsilon)

    # Intraday range concentration ratio over last 12 days
    intraday_ratio = (close - open_) / (high - low + epsilon)
    range_concentration = intraday_ratio.rolling(window=12, min_periods=1).mean()

    high_vol_factor = ret_20 * downside_hysteresis * range_concentration

    # Combine regimes
    factor = low_vol_regime * low_vol_factor + (~low_vol_regime) * high_vol_factor
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
