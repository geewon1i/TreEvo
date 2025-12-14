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

    # 20-day cumulative return from Close
    ret_20 = close / close.shift(20) - 1

    # Compute (Close - Open) / (High - Low + ε)
    price_range = high - low + epsilon
    candle_ratio = (close - open_) / price_range

    # Compute 5-day entropy of candle_ratio
    def compute_entropy(series, window=5):
        # Normalize to probabilities over rolling window
        # Use rank to handle continuous values
        ranks = series.rolling(window=window).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        # Approximate entropy via Shannon entropy on quantized bins
        # Simpler: use std as proxy for dispersion; lower std => lower entropy (more ordered)
        # But per spec, we need entropy; approximate with negative log of normalized std
        # Alternative: use rolling std as inverse proxy for entropy (low std = low entropy)
        # However, to follow spec closely, we compute entropy via histogram in rolling window
        def entropy_window(x):
            if len(x.dropna()) < 2:
                return np.nan
            # Normalize to [0,1]
            x_norm = (x - x.min()) / (x.max() - x.min() + epsilon)
            # Discretize into 5 bins
            counts, _ = np.histogram(x_norm, bins=5, range=(0,1))
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            ent = -np.sum(probs * np.log(probs + epsilon))
            return ent
        return series.rolling(window=window).apply(entropy_window, raw=False)

    entropy_5 = compute_entropy(candle_ratio, window=5)
    entropy_30_median = entropy_5.rolling(window=30).median()

    # Microstructure noise proxy: Volume / (High - Low + ε)
    micro_noise_proxy = volume / price_range
    inv_micro_noise = 1.0 / (micro_noise_proxy + epsilon)

    # 2-day return
    ret_2 = close / close.shift(2) - 1

    # Signal in low entropy regime
    signal_low_entropy = ret_2 * inv_micro_noise

    # For high entropy regime: path curvature via quadratic fit residuals
    def quadratic_residuals(series, window=5):
        def fit_quadratic(x):
            if len(x) < 3:
                return np.nan
            y = x.values
            x_vals = np.arange(len(y))
            try:
                coeffs = np.polyfit(x_vals, y, deg=2)
                y_fit = np.polyval(coeffs, x_vals)
                residual = y[-1] - y_fit[-1]
                return residual
            except:
                return np.nan
        return series.rolling(window=window).apply(fit_quadratic, raw=False)

    residuals_5 = quadratic_residuals(close, window=5)
    delta_close = close.diff()
    sign_delta = np.sign(delta_close)
    weighted_residuals = sign_delta * residuals_5.abs()
    curvature_signal = weighted_residuals.rolling(window=10).sum()

    # Regime-adaptive signal
    regime_low = entropy_5 < entropy_30_median
    factor = pd.Series(np.nan, index=df.index)
    factor.loc[regime_low] = signal_low_entropy.loc[regime_low]
    factor.loc[~regime_low] = ret_20.loc[~regime_low] * curvature_signal.loc[~regime_low]
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
