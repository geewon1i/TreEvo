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

    # Intraday closing bias
    intraday_bias = (close - open_) / (high - low + epsilon)

    # Estimate co-movement stability regime
    # Since sector median return is not available, we approximate using market-wide proxy:
    # Use broad market index if available; otherwise use cross-sectional median of returns.
    # But since only single stock data is given, we cannot compute sector median.
    # As a fallback heuristic: use volatility regime as proxy for co-movement stability.
    # High volatility often coincides with idiosyncratic behavior.
    returns = close.pct_change(fill_method=None)
    vol_10d = returns.rolling(window=10).std()
    regime_proxy = -vol_10d  # Lower volatility => more stable co-movement
    regime_threshold = regime_proxy.rolling(window=20).median()
    in_idiosyncratic_phase = regime_proxy < regime_threshold

    # Ultra-short signals over last 2 days
    prev_close = close.shift(1)
    upside_signal = np.maximum(0, close - prev_close) / (high - low + epsilon)
    downside_urgency = np.maximum(0, prev_close - close) / (high - low + epsilon)

    # Volume-weighted asymmetry over 2-day window
    vol_weighted_up = (volume * upside_signal).rolling(window=2).sum()
    vol_weighted_down = (volume * downside_urgency).rolling(window=2).sum()
    total_vol_2d = volume.rolling(window=2).sum()
    short_term_asymmetry = (vol_weighted_up - vol_weighted_down) / (total_vol_2d + epsilon)

    # Stable phase components
    # Quadratic fit residual over 15 days
    def quadratic_residual(series):
        if len(series) < 3:
            return np.nan
        y = series.values
        x = np.arange(len(y))
        try:
            coeffs = np.polyfit(x, y, deg=2)
            poly = np.poly1d(coeffs)
            residual = y[-1] - poly(len(y)-1)
            return residual
        except:
            return np.nan

    curvature = close.rolling(window=15).apply(quadratic_residual, raw=False)

    # Weekly rhythm alignment
    close_5 = close.shift(5)
    ma5 = close.rolling(window=5).mean()
    weekly_rhythm = np.sign(close - close_5) * np.abs(close - ma5)

    # Earnings proximity proxy: since actual dates are unknown,
    # we assume earnings occur every ~90 days and use cyclic proxy.
    # Create synthetic earnings event every 90 days starting from first date.
    days_since_earnings = pd.Series(np.arange(len(close)), index=close.index) % 90
    earnings_decay = np.exp(-days_since_earnings / 10.0)

    long_term_signal = curvature * weekly_rhythm * earnings_decay

    # Combine regimes
    factor = pd.Series(np.nan, index=close.index)
    factor[in_idiosyncratic_phase] = short_term_asymmetry[in_idiosyncratic_phase]
    factor[~in_idiosyncratic_phase] = long_term_signal[~in_idiosyncratic_phase]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
