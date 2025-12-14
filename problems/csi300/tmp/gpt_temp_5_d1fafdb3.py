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

    # Step 1: Dual-horizon momentum
    ret = close.pct_change(fill_method=None)
    mom_short = (close / close.shift(5)) - 1  # 5-day cumulative return
    mom_medium = (close / close.shift(20)) - 1  # 20-day cumulative return

    # Step 2: Liquidity proxy and adjustment
    liquidity_proxy = (volume * close).rolling(window=5, min_periods=1).mean()
    # Rank liquidity cross-sectionally (higher rank = more liquid)
    # Since we are in single-asset context, we cannot rank cross-sectionally.
    # Therefore, we reinterpret "rank" as a normalized liquidity score over time.
    # We use rolling quantile-based normalization to mimic relative liquidity strength.
    liquidity_rank = liquidity_proxy.rolling(window=60, min_periods=10).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    # Avoid division by zero; ensure minimum liquidity_rank
    liquidity_rank = liquidity_rank.clip(lower=0.01)

    # Scale momentum inversely by illiquidity: higher liquidity_rank → higher weight
    # Illiquidity rank = 1 - liquidity_rank, so inverse scaling = divide by (1 - liquidity_rank + epsilon)
    # But per spec: "scale each momentum component inversely by its relative illiquidity rank"
    # Since we don't have cross-section, we treat liquidity_rank as proxy for "liquidity strength"
    # So we directly weight by liquidity_rank (more liquid → higher weight)
    mom_short_liq = mom_short * liquidity_rank
    mom_medium_liq = mom_medium * liquidity_rank

    # Step 3: Volatility-aware blending
    vol = ret.rolling(window=5, min_periods=1).std()
    # Normalize volatility to create blending weight
    # Use rolling window to stabilize volatility measure
    vol_norm = vol.rolling(window=60, min_periods=10).apply(
        lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0.5,
        raw=False
    )
    vol_norm = vol_norm.clip(0, 1)

    # In high volatility, favor short-term (weight_short ↑); in low volatility, favor medium-term
    # Blend: factor = (1 - vol_norm) * mom_medium_liq + vol_norm * mom_short_liq
    factor = (1 - vol_norm) * mom_medium_liq + vol_norm * mom_short_liq

    # -----------------------------

    factor = factor.reindex(df.index)

    factor = factor.astype(float)
    factor.replace([np.inf, -np.inf], np.nan, inplace=True)
    factor.ffill(inplace=True)
    factor.bfill(inplace=True)
    factor.fillna(0.0, inplace=True)

    return factor
