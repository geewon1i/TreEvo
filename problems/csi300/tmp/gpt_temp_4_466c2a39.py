def heuristics_v2(df):
    returns = df['close'].pct_change()
    autocorr_5d = returns.rolling(window=5, min_periods=2).apply(lambda x: x.autocorr(lag=1) if len(x.dropna()) > 1 else 0, raw=False)
    rolling_max_15d = df['close'].rolling(window=15, min_periods=1).max()
    price_to_max_ratio = df['close'] / (rolling_max_15d + 1e-8)
    heuristics_matrix = autocorr_5d * price_to_max_ratio
    heuristics_matrix = heuristics_matrix.replace([float('inf'), -float('inf')], 0).fillna(0)
    return heuristics_matrix
