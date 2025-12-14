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

    epsilon = 1e-8

    # 20-day cumulative return from Close
    ret_20 = close.pct_change(periods=20, fill_method=None)

    # Microstructure-liquidity regime: 5-day avg of (High - Low) / (Volume + ε)
    hl_range = high - low
    regime_metric = (hl_range / (volume + epsilon)).rolling(window=5, min_periods=1).mean()
    regime_threshold = regime_metric.rolling(window=30, min_periods=1).median()
    low_regime = regime_metric < regime_threshold

    # Short-term price acceleration and intra-day rhythm for low regime
    ret_3 = close.pct_change(periods=3, fill_method=None)
    ret_10 = close.pct_change(periods=10, fill_method=None)
    acceleration = (ret_3 - ret_10) / (7.0 + epsilon)

    intraday_rhythm = ((close - open_) / (hl_range + epsilon)).rolling(window=3, min_periods=1).mean()

    low_regime_factor = acceleration * intraday_rhythm

    # Path asymmetry and run-length entropy for high regime
    daily_returns = close.pct_change(fill_method=None)
    up_returns = daily_returns.where(daily_returns > 0, 0)
    down_returns = daily_returns.where(daily_returns < 0, 0)
    path_asymmetry = (
        up_returns.rolling(window=15, min_periods=1).sum() 
        - down_returns.rolling(window=15, min_periods=1).sum()
    )

    # Run-length entropy over last 10 days
    signs = np.sign(daily_returns)
    signs = signs.replace(0, np.nan).ffill().fillna(1)  # Treat flat as previous direction or default up

    def compute_run_entropy(series):
        if len(series.dropna()) == 0:
            return 0.0
        s = series.dropna().values
        if len(s) == 0:
            return 0.0
        runs = []
        current_run = 1
        for i in range(1, len(s)):
            if s[i] == s[i-1]:
                current_run += 1
            else:
                runs.append(current_run)
                current_run = 1
        runs.append(current_run)
        total = sum(runs)
        if total == 0:
            return 0.0
        probs = np.array(runs) / total
        entropy = -np.sum(probs * np.log(probs + epsilon))
        return entropy

    run_entropy = signs.rolling(window=10, min_periods=1).apply(compute_run_entropy, raw=False)
    high_regime_factor = ret_20 * (-run_entropy)

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index)
    factor[low_regime] = low_regime_factor[low_regime]
    factor[~low_regime] = high_regime_factor[~low_regime]

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
