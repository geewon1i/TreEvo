def heuristics_v2(df):
    prior_close = df['close'].shift(1)
    overnight_return = (df['open'] - prior_close) / (prior_close + 1e-12)
    intraday_return = (df['close'] - df['open']) / (df['open'] + 1e-12)
    prior_tr1 = df['high'].shift(1) - df['low'].shift(1)
    prior_tr2 = abs(df['high'].shift(1) - df['close'].shift(1))
    prior_tr3 = abs(df['low'].shift(1) - df['close'].shift(1))
    prior_true_range = prior_tr1.combine(prior_tr2, max).combine(prior_tr3, max)
    prior_dollar_volume = df['amount'].shift(1)
    heuristics_matrix = (overnight_return + intraday_return) / (prior_true_range + 1e-12) / (prior_dollar_volume + 1e-12)
    return heuristics_matrix
