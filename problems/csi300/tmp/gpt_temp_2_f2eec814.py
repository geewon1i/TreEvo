import pandas as pd
import numpy as np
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
    # Construct multi-scale momentum base
    ret_5d = close / close.shift(5) - 1
    ret_20d = close / close.shift(20) - 1

    # Encode directional path structure via ordinal motifs
    daily_ret = close.pct_change(fill_method=None)
    signs = np.sign(daily_ret)
    signs = signs.replace(0.0, np.nan).fillna(method='bfill').fillna(0.0)  # Handle zeros carefully without look-ahead

    # Generate symbolic sequence over last 8 days and find dominant 3-day pattern recurrence
    dominant_recurrence = pd.Series(0.0, index=close.index)
    for i in range(7, len(signs)):
        window = signs.iloc[i-7:i+1].values  # 8-day window
        if len(window) < 8:
            continue
        patterns = []
        for j in range(len(window) - 2):
            patterns.append(tuple(window[j:j+3]))
        if not patterns:
            continue
        from collections import Counter
        cnt = Counter(patterns)
        most_common_count = cnt.most_common(1)[0][1] if cnt else 0
        dominant_recurrence.iloc[i] = most_common_count

    # Run-length asymmetry: (Longest up-run - Longest down-run) in last 12 days
    run_asymmetry = pd.Series(0.0, index=close.index)
    for i in range(11, len(signs)):
        window = signs.iloc[i-11:i+1].values  # 12-day window
        if len(window) < 12:
            continue

        def longest_run(arr, val):
            max_run = cur_run = 0
            for x in arr:
                if x == val:
                    cur_run += 1
                    max_run = max(max_run, cur_run)
                else:
                    cur_run = 0
            return max_run
