import numpy as np
import pandas as pd
import os
import sys
import logging
import importlib.util
import json

sys.path.insert(0, "../../../")

from scipy.stats import pearsonr, spearmanr
from utils.utils import get_heuristic_name


def load_heuristic_func(code_path):
    """
    动态加载临时生成的个体代码文件(如 gpt_temp_xxxx.py), 并获取启发式函数名。
    """
    spec = importlib.util.spec_from_file_location("gpt_module", code_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    possible_func_names = ["heuristics", "heuristics_v1", "heuristics_v2", "heuristics_v3"]
    heuristic_name = get_heuristic_name(module, possible_func_names)
    heuristics = getattr(module, heuristic_name)
    return heuristics


def compute_factor_and_future_return(market_data, heuristics, object_n, start_date, end_date):
    """
    计算因子值 factor 和 future_return，并按时间区间截取。
    """
    df = market_data.copy()
    # 计算每只股票的因子值
    df['factor'] = df.groupby('stock_code').apply(
        lambda x: heuristics(x)
    ).reset_index(level=0, drop=True)

    # 计算未来 object_n 日收益
    df['future_return'] = (
        df.groupby('stock_code')['close'].shift(-object_n) / df['close'] - 1
    )

    # 截取时间区间
    dates = df.index.get_level_values('date')
    mask = (dates >= start_date) & (dates <= end_date)
    df = df[mask].copy()
    df.sort_index(inplace=True)
    return df


def compute_predictive_metrics(df, min_samples_per_day=10, beta=0.5):
    """
    计算 IC、RankIC 和 PPS（预测能力）。
    """
    ic_values = []
    rankic_values = []

    for date, daily in df.groupby(level='date'):
        factors = daily['factor']
        returns = daily['future_return']
        mask = factors.notna() & returns.notna()
        mask = mask & np.isfinite(factors) & np.isfinite(returns)
        if mask.sum() >= min_samples_per_day:
            try:
                ic, _ = pearsonr(factors[mask], returns[mask])
            except Exception:
                ic = np.nan

            try:
                rank_ic, _ = spearmanr(factors[mask], returns[mask])
            except Exception:
                rank_ic = np.nan

            if not np.isnan(ic):
                ic_values.append(ic)
            if not np.isnan(rank_ic):
                rankic_values.append(rank_ic)

    ic_mean = float(np.mean(ic_values)) if ic_values else 0.0
    rankic_mean = float(np.mean(rankic_values)) if rankic_values else 0.0

    # Predictive Power Score
    pps = beta * ic_mean + (1.0 - beta) * rankic_mean

    return ic_mean, rankic_mean, pps


def compute_rre(df, min_assets=10, eps=1e-12):
    """
    稳健版 RRE（Relative Rank Entropy）计算，确保不会产生 log(<=0) 或 NaN。
    """
    # pivot: index = date, columns = stock_code, values = factor
    factor_df = df['factor'].unstack(level='stock_code')  # (T, N)
    factor_df = factor_df.sort_index()
    dates = factor_df.index.to_list()

    if len(dates) < 2:
        return 0.0

    rre_vals = []

    for i in range(1, len(dates)):
        f_t = factor_df.loc[dates[i]]
        f_prev = factor_df.loc[dates[i - 1]]

        # 1) mask 保证无 NaN 且 finite
        mask = f_t.notna() & f_prev.notna()
        mask &= np.isfinite(f_t) & np.isfinite(f_prev)

        if mask.sum() < min_assets:
            continue

        # 2) 排序
        ranks_t = f_t[mask].rank(method='dense')
        ranks_prev = f_prev[mask].rank(method='dense')

        # 3) 转概率分布，并确保没有 0/负值
        p_t = ranks_t.values.astype(float)
        p_prev = ranks_prev.values.astype(float)

        # 正规化：保证 sum > 0
        p_t = p_t - p_t.min() + eps
        p_prev = p_prev - p_prev.min() + eps

        p_t = p_t / (p_t.sum() + eps)
        p_prev = p_prev / (p_prev.sum() + eps)

        # 4) 限制概率在 [eps, 1]
        p_t = np.clip(p_t, eps, 1.0)
        p_prev = np.clip(p_prev, eps, 1.0)

        # 5) KL(p_t || p_prev)
        ratio = p_t / (p_prev + eps)
        ratio = np.clip(ratio, eps, 1e12)

        # log 不会再出 warning
        kl = float((p_t * np.log(ratio)).sum())
        if not np.isfinite(kl):
            continue

        rre_vals.append(1.0 / (1.0 + kl))

    return float(np.mean(rre_vals)) if rre_vals else 0.0



def add_noise_to_features(market_data, noise_type="gaussian", noise_scale=0.05, dfree=3):
    """
    对行情特征添加噪声，近似模拟 AlphaEval 中的市场扰动。
    - noise_scale 控制噪声强度（相对列 std），可按需调整。
    """
    noisy = market_data.copy()

    feature_cols = [c for c in ['open', 'high', 'low', 'close', 'amount',
                                'volume', 'vwap'] if c in noisy.columns]
    if not feature_cols:
        return noisy

    for col in feature_cols:
        col_series = noisy[col].astype(float)
        std = col_series.std()
        if std == 0 or np.isnan(std):
            continue

        if noise_type == "gaussian":
            noise = np.random.normal(loc=0.0, scale=std * noise_scale,
                                     size=len(col_series))
        elif noise_type == "t":
            raw = np.random.standard_t(dfree, size=len(col_series))
            raw_std = raw.std()
            if raw_std == 0 or np.isnan(raw_std):
                continue
            noise = raw * (std * noise_scale / raw_std)
        else:
            continue

        noisy[col] = col_series + noise

    return noisy


def compute_pfs(market_data, heuristics, object_n, start_date, end_date,
                noise_scale=0.05, dfree=3, min_samples=50):
    """
    计算 Perturbation Fidelity Score (PFS)：
    对行情特征添加高斯 / t 分布噪声后重新计算因子，与原始因子计算 Spearman 相关，
    取两种噪声下的最小值作为 PFS。
    """
    # 原始因子信号（只用 factor 本身，不需要 future_return）
    base_df = compute_factor_and_future_return(
        market_data, heuristics, object_n, start_date, end_date
    )
    signal_orig = base_df['factor'].values.astype(float)

    def compute_noisy_signal(noise_type):
        noisy_md = add_noise_to_features(
            market_data, noise_type=noise_type,
            noise_scale=noise_scale, dfree=dfree
        )
        noisy_df = compute_factor_and_future_return(
            noisy_md, heuristics, object_n, start_date, end_date
        )
        return noisy_df['factor'].values.astype(float)

    try:
        signal_gauss = compute_noisy_signal("gaussian")
        signal_t = compute_noisy_signal("t")
    except Exception as e:
        logging.error(f"Error in computing noisy signals: {e}")
        return 0.0  # 出错就降为 0

    def safe_spearman(a, b):
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < min_samples:
            return 0.0
        corr, _ = spearmanr(a[mask], b[mask])
        if np.isnan(corr):
            return 0.0
        return float(corr)

    pfs_gauss = safe_spearman(signal_orig, signal_gauss)
    pfs_t = safe_spearman(signal_orig, signal_t)

    pfs = min(pfs_gauss, pfs_t)
    return pfs, base_df  # 返回原始 df，后面可以复用，不用再算一遍


def evaluate_alpha(market_data, heuristics, mood, object_n, root_dir,
                   code_path, beta=0.5):
    """
    主评估函数：计算 IC / RankIC / PPS / RRE / PFS，并保存 signal。
    """
    # 设定时间区间，与原 eval 保持一致
    if mood == 'train':
        start_date, end_date = pd.Timestamp('2016-01-01'), pd.Timestamp('2020-01-01')
    elif mood == 'val':
        start_date, end_date = pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')
    else:
        start_date, end_date = pd.Timestamp('2021-01-01'), pd.Timestamp('2024-01-01')

    # 先算 PFS，会得到一个带 factor & future_return 的 base_df
    pfs, base_df = compute_pfs(
        market_data, heuristics, object_n, start_date, end_date
    )

    # Predictive: IC / RankIC / PPS
    ic_mean, rankic_mean, pps = compute_predictive_metrics(base_df, beta=beta)

    # Temporal Stability: RRE
    rre = compute_rre(base_df)

    # 保存信号向量，用于后续在 TreEvo 里做多样性计算
    signal = base_df['factor'].values.astype(float)
    signals_dir = os.path.join(root_dir, "signals")
    os.makedirs(signals_dir, exist_ok=True)

    code_basename = os.path.splitext(os.path.basename(code_path))[0]
    signal_path = os.path.join(signals_dir, f"{code_basename}_signal.npy")
    try:
        np.save(signal_path, signal)
    except Exception as e:
        logging.error(f"Error saving signal to {signal_path}: {e}")
        signal_path = None

    metrics = {
        "ic": ic_mean,
        "rank_ic": rankic_mean,
        "pps": pps,
        "rre": rre,
        "pfs": pfs,
        # logic / diversity 暂时留空，留给 TreEvo 统一计算
        "logic": None,
        "diversity": None,
        "signal_path": signal_path,
    }
    return metrics


if __name__ == "__main__":
    print("[*] Running ...")
    np.random.seed(42)  # 固定随机种子，保证 PFS 可复现

    problem_size = int(sys.argv[1])
    root_dir = sys.argv[2]
    mood = sys.argv[3]
    code_path = sys.argv[4]
    object_n = int(sys.argv[5])

    assert mood in ['train', 'val', 'test']
    basepath = os.path.dirname(__file__)
    dataset_path = os.path.join(basepath, f"{mood}_data.csv")

    market_data = pd.read_csv(dataset_path, parse_dates=['date'])
    market_data.set_index(['stock_code', 'date'], inplace=True)
    market_data.sort_index(inplace=True)

    try:
        heuristics = load_heuristic_func(code_path)
        metrics = evaluate_alpha(
            market_data, heuristics, mood, object_n,
            root_dir=root_dir, code_path=code_path
        )
    except Exception as e:
        logging.error(f"Error in evaluating heuristics from {code_path}: {e}")
        metrics = {
            "ic": 0.0,
            "rank_ic": 0.0,
            "pps": 0.0,
            "rre": 0.0,
            "pfs": 0.0,
            "logic": None,
            "diversity": None,
            "signal_path": None,
        }

    # 清理临时代码文件
    try:
        os.remove(code_path)
    except Exception:
        pass

    # 为了兼容旧 TreEvo 逻辑，仍然打印 Average + abs(ic)
    print("[*] Average:")
    print(abs(metrics["ic"]))

    # 最后一行输出 JSON，供 TreEvo 新版解析
    print(json.dumps(metrics, ensure_ascii=False))
