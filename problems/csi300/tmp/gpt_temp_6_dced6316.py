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
    # Construct base momentum signal
    # Compute 10-day cumulative return
    returns = close.pct_change(fill_method=None)
    cum_return_10 = (1 + returns).rolling(window=10).apply(np.prod, raw=True) - 1

    # Adjust for path asymmetry
    pos_returns_sum = returns.clip(lower=0).rolling(window=10).sum()
    abs_returns_sum = returns.abs().rolling(window=10).sum()
    upside_participation = pos_returns_sum / abs_returns_sum
    upside_participation = upside_participation.replace([np.inf, -np.inf], np.nan)
    asymmetry_factor = 2 * upside_participation - 1
    base_momentum = cum_return_10 * asymmetry_factor

    # Detect composite volatility-liquidity regime
    # Short-term volatility: 5-day realized volatility (abs returns)
    abs_returns = returns.abs()
    vol_5 = abs_returns.rolling(window=5).mean()

    # Liquidity pressure: inverse of 5-day avg dollar volume relative to 30-day median
    dollar_volume = amount
    avg_dv_5 = dollar_volume.rolling(window=5).mean()
    med_dv_30 = dollar_volume.rolling(window=30).median()
    liquidity_pressure = med_dv_30 / avg_dv_5
    liquidity_pressure = liquidity_pressure.replace([np.inf, -np.inf], np.nan)

    # Regime intensity as product of normalized (ranked) volatility and liquidity
    # Normalize using rolling rank within stock's own history
    def rolling_rank(series, window):
        return series.rolling(window=window).apply(lambda x: pd.Series(x).rank(method='min').iloc[-1] / len(x), raw=False)

    vol_rank = rolling_rank(vol_5, 60)
    liq_rank = rolling_rank(liquidity_pressure, 60)
    regime_intensity = vol_rank * liq_rank

    # Apply continuous, sigmoidal modulation
    k = 4.0  # sensitivity constant
    theta = regime_intensity.rolling(window=60).median()
    weight = 1 / (1 + np.exp(-k * (regime_intensity - theta)))

    factor = base_momentum * weight
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
