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
    
    # 1. Compute 20-day cumulative return from Close
    returns = close.pct_change(fill_method=None)
    cum_ret_20 = (1 + returns).rolling(window=20).apply(np.prod, raw=True) - 1

    # 2. Detect liquidity regime using 10-day average of (Volume × Close) relative to its 30-day moving median
    turnover = volume * close
    avg_turnover_10 = turnover.rolling(window=10).mean()
    median_turnover_30 = turnover.rolling(window=30).median()
    liquidity_ratio = avg_turnover_10 / median_turnover_30
    low_liquidity = liquidity_ratio < 0.8

    # 3. Calculate asymmetric volatility: 5-day upside ATR vs downside ATR
    prev_close = close.shift(1)
    up_move = high - np.maximum(low, prev_close)
    down_move = np.minimum(high, prev_close) - low

    # Positive and negative return masks
    pos_ret_mask = returns > 0
    neg_ret_mask = returns < 0

    # Upside ATR: average of up_move over days with positive returns in last 5 days
    up_atr = pd.Series(np.nan, index=close.index)
    down_atr = pd.Series(np.nan, index=close.index)

    # Vectorized rolling calculation for asymmetric ATRs
    for i in range(4, len(close)):
        window_start = i - 4
        window_end = i + 1
        pos_idx = pos_ret_mask.iloc[window_start:window_end]
        neg_idx = neg_ret_mask.iloc[window_start:window_end]
        
        up_vals = up_move.iloc[window_start:window_end][pos_idx]
        down_vals = down_move.iloc[window_start:window_end][neg_idx]
        
        up_atr.iat[i] = up_vals.mean() if len(up_vals) > 0 else np.nan
        down_atr.iat[i] = down_vals.mean() if len(down_vals) > 0 else np.nan

    # Handle edge cases where no positive/negative days in window
    up_atr.fillna(method='ffill', inplace=True)
    down_atr.fillna(method='ffill', inplace=True)
    up_atr.fillna(1e-8, inplace=True)
    down_atr.fillna(1e-8, inplace=True)

    # 4. Apply conditional scaling to momentum
    # Else branch: sign-adjusted trend consistency
    pos_count_10 = returns.rolling(window=10).apply(lambda x: (x > 0).sum(), raw=True)
    trend_consistency = (pos_count_10 / 10.0) - 0.5

    # Low liquidity scaling factor
    total_atr = up_atr + down_atr
    inv_downside_weight = down_atr / total_atr
    inv_downside_weight = 1.0 / (inv_downside_weight + 1e-8)

    # Initialize factor
    factor = pd.Series(np.nan, index=close.index)

    # Apply regime-dependent scaling
    low_liq_mask = low_liquidity.fillna(False)
    factor.loc[low_liq_mask] = cum_ret_20.loc[low_liq_mask] * inv_downside_weight.loc[low_liq_mask]
    factor.loc[~low_liq_mask] = cum_ret_20.loc[~low_liq_mask] * trend_consistency.loc[~low_liq_mask]

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
