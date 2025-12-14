def heuristics_v2(df):
    prior_close = df['close'].shift(1)
    prior_high = df['high'].shift(1)
    prior_low = df['low'].shift(1)
    prior_volume = df['volume'].shift(1)
    current_volume = df['volume']
    gap_direction = df['open'] - prior_close
    prior_true_range = prior_high - prior_low
    prior_close_shifted = df['close'].shift(2)
    prior_true_range = prior_true_range.combine(prior_close - prior_low, max)
    prior_true_range = prior_true_range.combine(prior_high - prior_close, max)
    volume_ratio = (current_volume / (prior_volume + 1e-12)) ** 0.5
    heuristics_matrix = gap_direction / (prior_true_range + 1e-12) * volume_ratio
    return heuristics_matrix
