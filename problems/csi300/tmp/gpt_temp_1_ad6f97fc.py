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
    # Compute 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1

    # Compute (Close - Open) / (High - Low + ε)
    epsilon = 1e-10
    price_range = high - low + epsilon
    candle_body_ratio = (close - open_) / price_range

    # Short-term entropy: 3-day Shannon entropy of candle_body_ratio quantized into bins
    def shannon_entropy(series, window=3, bins=5):
        # Quantize the series into bins
        rolling_cut = series.rolling(window=window).apply(
            lambda x: pd.cut(x, bins=bins, labels=False, duplicates='drop').iloc[-1] if len(x.dropna()) >= 2 else np.nan,
            raw=False
        )
        # Compute entropy over last `window` values using value counts
        entropy = series.rolling(window=window).apply(
            lambda x: -np.sum([(count / len(x)) * np.log(count / len(x) + epsilon) 
                              for count in pd.cut(x, bins=bins, duplicates='drop').value_counts()]) 
            if len(x.dropna()) >= 2 and x.std() > 1e-12 else 0.0,
            raw=False
        )
        return entropy

    entropy_3 = shannon_entropy(candle_body_ratio, window=3, bins=5)

    # Long-term path curvature: 10-day sum of signed second differences of log(Close)
    log_close = np.log(close)
    first_diff = log_close.diff()
    second_diff = first_diff.diff()
    curvature_10 = second_diff.rolling(window=10).sum()

    # Regime score = entropy * curvature
    regime_score = entropy_3 * curvature_10

    # 5-day return
    ret_5 = close / close.shift(5) - 1

    # Volume normalization
    avg_vol_20 = volume.rolling(window=20).mean()
    vol_factor = volume / (avg_vol_20 + epsilon)

    # Signal under regime_score < 0
    signal_regime_neg = -1 * ret_5 * vol_factor

    # Intra-week rhythm asymmetry (for regime_score >= 0)
    # Morning dominance: sum over last 5 days of (Open - Low)/(High - Low + ε) when Close > Open
    morning_dom = ((open_ - low) / price_range).where(close > open_, 0)
    morning_sum = morning_dom.rolling(window=5).sum()

    # Afternoon fade: sum over last 5 days of (High - Close)/(High - Low + ε) when Close < Open
    afternoon_fade = ((high - close) / price_range).where(close < open_, 0)
    afternoon_sum = afternoon_fade.rolling(window=5).sum()

    rhythm_asymmetry = morning_sum - afternoon_sum

    # 20-day return residual: Close / EMA(20) - 1
    ema_20 = close.ewm(span=20, adjust=False).mean()
    residual_20 = close / ema_20 - 1

    signal_regime_pos = rhythm_asymmetry * residual_20

    # Combine signals based on regime
    factor = pd.Series(np.where(regime_score < 0, signal_regime_neg, signal_regime_pos), index=df.index)

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
