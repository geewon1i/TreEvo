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
    # Compute 10-day cumulative return from Close
    ret_10d = close.pct_change(10, fill_method=None)

    # Compute signed intraday moves: sign(Close - Open)
    intraday_sign = np.sign(close - open_)
    intraday_sign = intraday_sign.replace(0, 1)  # treat zero as positive (neutral->bullish assumption)

    # Compute entropy over last 5 days of signed intraday moves
    def entropy_5day(series):
        window = series[-5:]
        values, counts = np.unique(window, return_counts=True)
        probs = counts / len(window)
        entropy_val = -np.sum(probs * np.log(probs + 1e-10))  # add epsilon for numerical stability
        return entropy_val

    entropy_series = intraday_sign.rolling(window=5, min_periods=5).apply(entropy_5day, raw=False)

    # 30-day rolling median of entropy
    entropy_median_30d = entropy_series.rolling(window=30, min_periods=30).median()

    # Define regime mask: low entropy => ordered regime
    ordered_regime = entropy_series < entropy_median_30d

    # Acceleration of momentum: (3-day return - 10-day return) / (7 + ε)
    ret_3d = close.pct_change(3, fill_method=None)
    acceleration = (ret_3d - ret_10d) / (7.0 + 1e-10)

    # Closing-range bias: (Close - Low) / (High - Low + ε)
    range_bias = (close - low) / (high - low + 1e-10)
    range_bias = range_bias.clip(0, 1)  # ensure within [0,1]

    # Factor in ordered regime
    factor_ordered = acceleration * range_bias

    # Bearish/bullish asymmetry score (8-day)
    daily_ret = close.pct_change(fill_method=None)
    up_magnitude = daily_ret.where(daily_ret > 0, 0).rolling(window=8, min_periods=1).sum()
    down_magnitude = (-daily_ret).where(daily_ret < 0, 0).rolling(window=8, min_periods=1).sum()
    asymmetry = down_magnitude / (up_magnitude + 1e-10)

    # Liquidity-adjusted path roughness: std(log(High/Low)) / avg(Volume)
    log_hl = np.log(high / low + 1e-10)
    roughness = log_hl.rolling(window=6, min_periods=6).std() / (volume.rolling(window=6, min_periods=6).mean() + 1e-10)

    # Factor in disordered regime
    factor_disordered = ret_10d * asymmetry * roughness

    # Combine based on regime
    factor = ordered_regime * factor_ordered + (~ordered_regime) * factor_disordered

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
