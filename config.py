# config.py
# 路径与全局常量，每次运行生成一个以时间命名的结果文件夹

import os
from datetime import datetime
from pathlib import Path

# 固定路径
BASE_DIR = Path(r"C:\Users\Administrator\Desktop\CORAL")
DATA_DIR = BASE_DIR / "data"
SS_DIR = DATA_DIR / "SS_spectrum"
TS_DIR = DATA_DIR / "TS_spectrum"
ELEMENT_FILE = DATA_DIR / "标准岩石样品元素含量.xlsx"
RESULTS_ROOT = BASE_DIR / "results"

# 波段截取范围（nm）
W_MIN = 260.0
W_MAX = 429.0

# 样品划分
SAMPLE_IDS = list(range(1, 46))
PRED_IDS = [9, 13, 17, 21, 25, 29, 33, 37, 41, 45]
TRAIN_IDS = [s for s in SAMPLE_IDS if s not in PRED_IDS]
# 位置索引
TRAIN_IDX = [SAMPLE_IDS.index(s) for s in TRAIN_IDS]
PRED_IDX = [SAMPLE_IDS.index(s) for s in PRED_IDS]

# 每次运行创建以时间命名的结果文件夹
_TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
RUN_DIR = RESULTS_ROOT / _TIMESTAMP
RUN_DIR.mkdir(parents=True, exist_ok=True)

# 各步骤输出子文件夹
OUT_TS_PRE = RUN_DIR / "preprocessing_TS"
OUT_SS_PRE = RUN_DIR / "preprocessing_SS"
OUT_RESIDUAL = RUN_DIR / "Residual_Model"
OUT_ELEMENT = RUN_DIR / "element_PLSR"
OUT_ELEMENT_CONT = RUN_DIR / "element_contant"

for d in [
    OUT_TS_PRE,
    OUT_SS_PRE,
    OUT_RESIDUAL,
    OUT_ELEMENT,
    OUT_ELEMENT_CONT,
]:
    d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print("本次运行结果目录：", RUN_DIR)