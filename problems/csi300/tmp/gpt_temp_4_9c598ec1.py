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
    # Construct multi-horizon momentum signal
    # -----------------------------
    ret_5d = close / close.shift(5) - 1.0
    ret_20d = close / close.shift(20) - 1.0

    # Agreement logic for consensus strength
    consensus = pd.Series(np.nan, index=close.index)
    both_positive = (ret_5d > 0) & (ret_20d > 0)
    both_negative = (ret_5d < 0) & (ret_20d < 0)
    disagree = ~both_positive & ~both_negative

    consensus[both_positive] = ret_5d[both_positive] + ret_20d[both_positive]
    consensus[both_negative] = ret_5d[both_negative] + ret_20d[both_negative]

    # For disagreement, dampen by magnitude ratio
    mag_ratio = ret_5d.abs() / (ret_20d.abs() + 1e-8)
    dampening_factor = 1.0 / (1.0 + mag_ratio)
    consensus[disagree] = (ret_5d * dampening_factor + ret_20d * (1 - dampening_factor))[disagree]

    # -----------------------------
    # Assess liquidity regime using volume-price divergence
    # -----------------------------
    abs_ret = close.pct_change(fill_method=None).abs()
    vol_chg = volume.pct_change(fill_method=None)

    # Rolling regression slope over 10 days: vol_chg ~ abs_ret
    def rolling_slope(x, y, window=10):
        n = len(x)
        slopes = pd.Series(np.nan, index=x.index)
        for i in range(window - 1, n):
            x_win = x.iloc[i - window + 1:i + 1].values
            y_win = y.iloc[i - window + 1:i + 1].values
            valid = ~(np.isnan(x_win) | np.isnan(y_win))
            if valid.sum() < 2:
                continue
            x_clean = x_win[valid]
            y_clean = y_win[valid]
            if np.var(x_clean) == 0:
                slopes.iloc[i] = 0.0
            else:
                slope = np.cov(x_clean, y_clean)[0, 1] / np.var(x_clean)
                slopes.iloc[i] = slope
        return slopes

    elasticity = rolling_slope(abs_ret, vol_chg, window=10)

    # Since sector info (e.g., GICS) is not available in df,
    # we approximate cross-sectional peer anchoring by using universe median.
    # In practice, this would be replaced with sector-specific median.
    liquidity_regime = elasticity - elasticity.median()

    # -----------------------------
    # Modulate momentum exposure using smooth liquidity-aware scaling
    # -----------------------------
    boost = 1.0 / (1.0 + np.exp(-2.0 * consensus))
    attenuate = 1.0 - (1.0 / (1.0 + np.exp(-2.0 * consensus)))

    factor = pd.Series(np.nan, index=consensus.index)
    high_liquidity = liquidity_regime >= 0
    low_liquidity = ~high_liquidity

    factor[high_liquidity] = boost[high_liquidity]
    factor[low_liquidity] = attenuate[low_liquidity]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
