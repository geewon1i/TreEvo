def heuristics_v2(df):
    prior_close = df['close'].shift(1)
    overnight_return = (df['open'] - prior_close) / (prior_close + 1e-12)
    prior_high = df['high'].shift(1)
    prior_low = df['low'].shift(1)
    prior_open = df['open'].shift(1)
    atr = (prior_high - prior_low).combine(prior_close - prior_low, max).combine(prior_high - prior_close, max)
    prior_dollar_volume = df['amount'].shift(1)
    heuristics_matrix = overnight_return / (atr + 1e-12) / (prior_dollar_volume ** 0.5 + 1e-12)
    return heuristics_matrix
