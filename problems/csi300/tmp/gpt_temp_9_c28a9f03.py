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
    ret_10d = close.pct_change(10, fill_method=None)

    # Behavioral regime detection via 5-day entropy of signed intraday moves
    signed_move = np.where(close > open_, 1, -1)
    # Convert to series for rolling
    signed_move_ser = pd.Series(signed_move, index=close.index)

    def shannon_entropy(series):
        # Count occurrences of +1 and -1
        counts = series.value_counts()
        probs = counts / len(series)
        entropy = -np.sum(probs * np.log2(probs + epsilon))
        return entropy

    entropy_5d = signed_move_ser.rolling(window=5, min_periods=1).apply(shannon_entropy, raw=False)

    # 30-day rolling median of entropy
    entropy_median_30d = entropy_5d.rolling(window=30, min_periods=1).median()

    # Regime mask: low uncertainty if entropy < median
    low_uncertainty = entropy_5d < entropy_median_30d

    # Low uncertainty regime components
    momentum_3d = close.pct_change(3, fill_method=None)
    closing_range_bias = (close - low) / (high - low + epsilon)
    low_regime_factor = momentum_3d * closing_range_bias

    # High uncertainty regime components
    # Since no GICS sector info is available in df, we skip cross-sectional ranking
    # and approximate sector-relative strength by rank within the entire universe (as a proxy)
    # However, per problem statement: "using peer returns, no global norm"
    # But without sector labels, we cannot compute true sector-relative strength.
    # Therefore, we reinterpret: in absence of sector, use cross-sectional rank of 5-day return
    ret_5d = close.pct_change(5, fill_method=None)
    # Rank: higher return => higher rank (1 = best)
    rank_5d = ret_5d.rank(pct=True)  # normalized rank [0,1]

    # Liquidity-adjusted path roughness over last 5 days
    intraday_log_ratio = np.log(high / low + epsilon)
    overnight_log_ratio = np.log(close / open_ + epsilon)
    roughness_daily = np.abs(intraday_log_ratio - overnight_log_ratio) / (volume + epsilon)
    path_roughness_5d = roughness_daily.rolling(window=5, min_periods=1).sum()

    high_regime_factor = ret_10d * rank_5d * path_roughness_5d

    # Combine regimes
    factor = pd.Series(np.where(low_uncertainty, low_regime_factor, high_regime_factor), index=close.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
