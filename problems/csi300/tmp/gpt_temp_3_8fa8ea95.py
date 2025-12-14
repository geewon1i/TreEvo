import pandas as pd
import numpy as np
import numpy as np
import pandas as pd
from scipy.stats import entropy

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
    ret_10d = close.pct_change(periods=10, fill_method=None)

    # Microstructure proxy: 5-day avg of (High - Low) / (Volume + ε)
    epsilon = 1e-8
    price_range = high - low
    micro_proxy = (price_range / (volume + epsilon)).rolling(window=5, min_periods=1).mean()

    # Entropy proxy: 5-day entropy of signed intraday moves (sign(Close - Open))
    intraday_sign = np.sign(close - open_)
    # Map signs to categories: -1 -> 0, 0 -> 1, 1 -> 2 for entropy calculation
    sign_categories = intraday_sign.replace({-1: 0, 0: 1, 1: 2})
    
    def compute_entropy(series):
        if len(series) == 0:
            return 0.0
        counts = series.value_counts()
        probs = counts / counts.sum()
        return entropy(probs, base=2)

    entropy_proxy = sign_categories.rolling(window=5, min_periods=1).apply(compute_entropy, raw=False)

    # Regime score = microstructure proxy × entropy proxy
    regime_score = micro_proxy * entropy_proxy

    # 30-day median of regime score
    regime_median = regime_score.rolling(window=30, min_periods=1).median()

    # Short-term acceleration branch
    ret_3d = close.pct_change(periods=3, fill_method=None)
    ret_5d = close.pct_change(periods=5, fill_method=None)
    st_acceleration = ret_3d - ret_5d

    # Morning-afternoon dominance ratio over last 3 days
    pos_moves = (close - open_ > 0).rolling(window=3, min_periods=1).sum()
    neg_moves = (close - open_ < 0).rolling(window=3, min_periods=1).sum()
    dom_ratio = pos_moves / (neg_moves + epsilon)

    short_term_factor = st_acceleration * dom_ratio

    # Long-term path curvature adjustment branch
    def quadratic_residual_asymmetry(window_close):
        if len(window_close) < 10:
            return 1.0
        t = np.arange(len(window_close))
        try:
            coeffs = np.polyfit(t, window_close, deg=2)
            trend = np.polyval(coeffs, t)
            residuals = window_close - trend
            pos_resid_sum = residuals[residuals > 0].sum()
            neg_resid_sum = -residuals[residuals < 0].sum()
            return pos_resid_sum / (neg_resid_sum + epsilon)
        except:
            return 1.0

    asymmetry_series = close.rolling(window=10, min_periods=1).apply(quadratic_residual_asymmetry, raw=False)
    long_term_factor = ret_10d * asymmetry_series

    # Combine based on regime
    factor = pd.Series(index=df.index, dtype=float)
    low_regime = regime_score < regime_median
    factor[low_regime] = short_term_factor[low_regime]
    factor[~low_regime] = long_term_factor[~low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
