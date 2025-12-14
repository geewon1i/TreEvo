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
    ret_10d = close / close.shift(10) - 1

    # Microstructure regime proxy: (High - Low) / (Volume + ε)
    micro_regime_proxy = (high - low) / (volume + epsilon)
    regime = micro_regime_proxy.rolling(window=5, min_periods=1).mean()
    regime_threshold = regime.rolling(window=30, min_periods=1).median()

    # Momentum definitions
    momentum_3d = close / close.shift(3) - 1

    # For simplicity, assume all stocks belong to same sector/cohort
    # In practice, this would be grouped by sector, but without sector info,
    # we use cross-sectional median across all assets (as a placeholder cohort)
    # Since function is per-asset, we cannot compute true cross-sectional rank here.
    # Therefore, we approximate cohort behavior using time-series median as proxy.
    cohort_median_momentum = momentum_3d.rolling(window=20, min_periods=1).median()
    momentum_deviation = momentum_3d - cohort_median_momentum

    # Bid-ask proxy: (High - Low) / (|Open - Close| + ε)
    bid_ask_proxy = (high - low) / (np.abs(open_ - close) + epsilon)
    inverse_bid_ask = 1.0 / (bid_ask_proxy + epsilon)

    # Regime 1: low microstructure regime
    factor_regime1 = inverse_bid_ask * (1.0 + momentum_deviation)

    # Regime 2: high microstructure regime
    # Compute log returns and second differences for curvature
    log_close = np.log(close)
    first_diff = log_close.diff()
    second_diff = first_diff.diff()
    curvature_sign = np.sign(second_diff)
    # Consistency: rolling sum of sign matches over 10 days
    mode_sign = first_diff.rolling(window=10).apply(lambda x: np.sign(x.mode().iloc[0]) if len(x.mode()) > 0 else np.sign(x.mean()), raw=False)
    # Instead, use dominant sign in the window
    sign_counts = first_diff.rolling(window=10).apply(lambda x: (x > 0).sum() - (x < 0).sum(), raw=False)
    dominant_sign = np.sign(sign_counts)

    # Upside persistence: run-length of same-sign returns weighted by volume
    daily_ret = close.pct_change(fill_method=None)
    sign_match = (np.sign(daily_ret) == dominant_sign) | (dominant_sign == 0)
    upside_persistence = (volume * sign_match).rolling(window=10).sum() / (volume.rolling(window=10).sum() + epsilon)

    factor_regime2 = ret_10d * upside_persistence * np.sign(second_diff.rolling(window=10).mean())

    # Combine regimes
    factor = pd.Series(np.where(regime < regime_threshold, factor_regime1, factor_regime2), index=df.index)

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
