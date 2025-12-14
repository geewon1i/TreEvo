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

    # Liquidity-volatility regime proxy: (High - Low) / (Volume + ε)
    price_range = high - low
    lv_proxy = price_range / (volume + epsilon)
    lv_regime = lv_proxy.rolling(window=5, min_periods=1).mean()
    lv_median_30d = lv_regime.rolling(window=30, min_periods=1).median()

    # Ultra-short momentum (2-day return)
    ret_2d = close / close.shift(2) - 1.0

    # Intra-day dominance proxy
    intra_dom = (close - open_) / (price_range + epsilon)

    # Path asymmetry over 10 days
    daily_ret = close.pct_change(fill_method=None)
    up_returns = daily_ret.where(daily_ret > 0, 0).rolling(window=10, min_periods=1).sum()
    down_returns_abs = (-daily_ret).where(daily_ret < 0, 0).rolling(window=10, min_periods=1).sum()
    path_asymmetry = up_returns / (down_returns_abs + epsilon)

    # Overnight drift: gap returns
    gap_ret = open_ - close.shift(1)
    # Compute rolling 5-day autocorrelation of gap returns
    def rolling_autocorr(series, lag=1, window=5):
        return series.rolling(window=window).apply(
            lambda x: pd.Series(x).autocorr(lag=lag) if len(x) >= lag + 1 else np.nan,
            raw=False
        )
    overnight_persistence = rolling_autocorr(gap_ret, lag=1, window=5).fillna(0)

    # Regime-adaptive logic
    regime_low = lv_regime < lv_median_30d

    factor_low = ret_2d * intra_dom
    factor_high = ret_10d * path_asymmetry * overnight_persistence

    factor = pd.Series(np.where(regime_low, factor_low, factor_high), index=df.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
