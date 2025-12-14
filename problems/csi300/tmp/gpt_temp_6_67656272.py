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
    ret_10d = (close / close.shift(10)) - 1.0

    # Liquidity-volatility regime proxy: 5-day avg of (High - Low) / (Volume + ε)
    price_range = high - low
    regime_proxy = (price_range / (volume + epsilon)).rolling(window=5, min_periods=1).mean()
    regime_threshold = regime_proxy.rolling(window=30, min_periods=1).median()
    low_regime = regime_proxy < regime_threshold

    # In low regime:
    #   intra-day rhythm imbalance over past 3 days
    intraday_imbalance = (close - open_) / (price_range + epsilon)
    rhythm_imbalance = intraday_imbalance.rolling(window=3, min_periods=1).mean()

    #   acceleration-based path curvature adjustment
    daily_ret = close.pct_change(fill_method=None)
    ret_day1 = daily_ret
    ret_day2 = daily_ret.shift(1)
    acceleration_2d = ret_day1 - ret_day2
    curvature_adj = 1.0 + np.sign(acceleration_2d) * np.abs(acceleration_2d)
    momentum_adj_low = (close / close.shift(3) - 1.0) * curvature_adj

    # In high regime:
    #   run-length asymmetry over 10 days
    def compute_run_asymmetry(series, window=10):
        signs = np.sign(series)
        up_runs = []
        down_runs = []
        current_up = 0
        current_down = 0
        for i in range(len(series)):
            if signs.iloc[i] > 0:
                current_up += 1
                if current_down > 0:
                    down_runs.append(current_down)
                    current_down = 0
            elif signs.iloc[i] < 0:
                current_down += 1
                if current_up > 0:
                    up_runs.append(current_up)
                    current_up = 0
            else:
                if current_up > 0:
                    up_runs.append(current_up)
                    current_up = 0
                if current_down > 0:
                    down_runs.append(current_down)
                    current_down = 0
        # Flush remaining
        if current_up > 0:
            up_runs.append(current_up)
        if current_down > 0:
            down_runs.append(current_down)
        longest_up = max(up_runs) if up_runs else 0
        longest_down = max(down_runs) if down_runs else 0
        return longest_up - longest_down

    run_asymmetry = daily_ret.rolling(window=10, min_periods=1).apply(
        lambda x: compute_run_asymmetry(x), raw=False
    )

    #   morning-afternoon dominance ratio over 5 days
    morning_move = (open_ - low) / (price_range + epsilon)
    afternoon_move = (high - close) / (price_range + epsilon)
    morning_avg = morning_move.rolling(window=5, min_periods=1).mean()
    afternoon_avg = afternoon_move.rolling(window=5, min_periods=1).mean()
    dominance_ratio = morning_avg / (afternoon_avg + epsilon)
    momentum_adj_high = ret_10d * dominance_ratio

    # Combine regimes
    factor = pd.Series(np.nan, index=df.index, dtype=float)
    factor.loc[low_regime] = momentum_adj_low.loc[low_regime]
    factor.loc[~low_regime] = momentum_adj_high.loc[~low_regime]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
