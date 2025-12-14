#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
从 Qlib 原始数据 (D:/MMMyProj/tree2/cndata) 导出单股票日线 CSV，
用于后续 data_process.ipynb 生成 train_data.csv / test_data.csv。
"""

import qlib
from qlib.config import REG_CN
from qlib.data import D

import pandas as pd
from pathlib import Path

# ===== 1. 初始化 Qlib =====
qlib.init(
    provider_uri=r"D:\MMMyProj\tree2\cndata",  # 你的 qlib 原始数据目录
    region=REG_CN,
)

print("Qlib inited")

# ===== 2. 导出目标目录 =====
# 建议导出到工程根目录下的 export_cn_ex 目录，你可以按需改路径
export_dir = Path(r"D:\MMMyProj\Treevo-main\problems\csi300\export_cn_ex")
export_dir.mkdir(parents=True, exist_ok=True)
print("Export dir:", export_dir)

# ===== 3. 读取 csi300 成分股列表 =====
# 确保 csi300.txt 在当前目录（problems/csi300）或给出绝对路径
csi300_file = Path("csi300.txt")
if not csi300_file.exists():
    raise FileNotFoundError(f"找不到成分股文件: {csi300_file.resolve()}")

with csi300_file.open("r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

df = pd.DataFrame(
    [line.split('\t') for line in lines],
    columns=['symbol', 'start_date', 'end_date']
)

# symbol 一般是形如 SH600000 / SZ300750 这种
symbols = df["symbol"].str[:8].tolist()

print(f"Total instruments in csi300: {len(symbols)}")

# ===== 4. 逐只股票导出日线 =====

FIELDS = ['$open', '$high', '$low', '$close', '$volume', '$amount']
START_DATE = "2015-06-30"
END_DATE = "2024-01-31"

for inst in symbols:
    print("export", inst)

    # —— 关键修改：使用 start_time / end_time，而不是 start / end ——
    feat = D.features(
        instruments=[inst],          # 这里必须是 list
        fields=FIELDS,
        start_time=START_DATE,       # 你那版 qlib 的参数名是 start_time / end_time
        end_time=END_DATE,
        freq="day",
    )

    # D.features 返回一个 MultiIndex DataFrame：index = (instrument, datetime)
    # 我们重置成普通列再改名
    feat = feat.reset_index()   # 会得到列：instrument, datetime, $open, ...
    # 统一列名，和后续 notebook / eval.py 保持一致
    feat.rename(
        columns={
            "instrument": "stock_code",
            "datetime": "date",
        },
        inplace=True,
    )

    # 去掉美元符号前缀，方便后续使用
    feat.rename(
        columns={
            "$open": "open",
            "$high": "high",
            "$low": "low",
            "$close": "close",
            "$volume": "volume",
            "$amount": "amount",
        },
        inplace=True,
    )

    # 保存到单只股票 CSV
    out_fp = export_dir / f"{inst}.csv"
    feat.to_csv(out_fp, index=False)
    print("  -> saved to", out_fp)

print("All done.")
