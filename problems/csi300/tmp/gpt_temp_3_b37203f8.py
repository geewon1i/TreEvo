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

    # Microstructure regime proxy: (High - Low) / (Volume + ε), 5-day avg
    hl_vol_ratio = (high - low) / (volume + epsilon)
    regime_proxy = hl_vol_ratio.rolling(window=5, min_periods=1).mean()

    # 30-day median of regime proxy
    regime_median_30d = regime_proxy.rolling(window=30, min_periods=1).median()

    # Daily returns for momentum and other calculations
    daily_ret = close.pct_change(fill_method=None)

    # 3-day close momentum
    mom_3d = close / close.shift(3) - 1

    # Bid-ask proxy: (High - Low) / (abs(Open - Close) + ε)
    bid_ask_proxy = (high - low) / (np.abs(open_ - close) + epsilon)

    # For sector-relative strength: we don't have sector info, so skip cohort logic.
    # Instead, approximate peer-relative strength via rank of 5-day return vs its own history:
    # Rank over rolling 60-day window, then compute shift vs prior week (7 days ago)
    ret_5d = close / close.shift(5) - 1
    rolling_rank = ret_5d.rolling(window=60, min_periods=1).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    rank_shift = rolling_rank - rolling_rank.shift(7)

    # Upside persistence: count(up days) / (count(down days) + ε) over 10 days
    up_days = (daily_ret > 0).rolling(window=10, min_periods=1).sum()
    down_days = (daily_ret < 0).rolling(window=10, min_periods=1).sum()
    upside_persistence = up_days / (down_days + epsilon)

    # Volume-weighted upside strength
    pos_ret_mask = daily_ret > 0
    neg_ret_mask = daily_ret < 0
    vol_weighted_up = (volume * daily_ret.where(pos_ret_mask, 0)).rolling(window=10, min_periods=1).sum()
    vol_weighted_down_abs = (volume * (-daily_ret).where(neg_ret_mask, 0)).rolling(window=10, min_periods=1).sum()
    vol_weighted_upside_strength = vol_weighted_up / (vol_weighted_down_abs + epsilon)

    # Overnight gap resilience: abs(Close / Open - 1), smoothed over 3 days
    overnight_gap = np.abs(close / open_ - 1)
    overnight_resilience = overnight_gap.rolling(window=3, min_periods=1).mean()

    # Combine components based on regime
    regime_low = regime_proxy < regime_median_30d

    # In low microstructure regime
    factor_low_regime = mom_3d * (1.0 / (bid_ask_proxy + epsilon)) * rank_shift

    # In high microstructure regime
    factor_high_regime = (
        ret_10d *
        upside_persistence *
        vol_weighted_upside_strength *
        (1.0 / (overnight_resilience + epsilon))
    )

    factor = pd.Series(np.where(regime_low, factor_low_regime, factor_high_regime), index=df.index)
    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
