# step3_residual_PLSR.py
# 残差预测模型：用 (SS_pre - TS_pre_interp) 与 TS_pre_interp 做 PLSR
# 主成分范围 3-20，PCC 选择，加 1% 相对容忍防止过拟合

import numpy as np
import pandas as pd

from scipy.linalg import sqrtm

from utils import (
    load_spectra_csv,
    save_spectra_csv,
    calc_metrics,
    coral_align,
    fit_predict_lam,
    loocv_pcc

)
from config import (
    OUT_TS_PRE,
    OUT_SS_PRE,
    OUT_RESIDUAL,
    SAMPLE_IDS,
    TRAIN_IDX,
    PRED_IDX,
    RUN_DIR,
)



# ===== 指定的 20 个建模样品索引 =====
# SUBSET_IDX = [2, 10, 11, 12, 14, 18, 19, 20, 22, 26, 27, 28, 30, 34, 35, 36, 38, 42, 43, 44]

def run():
    # 插值后的 TS 与 SS 波长一致，可直接做差
    wavelength, TS_pre, _ = load_spectra_csv(OUT_TS_PRE / "preprocessed_TS.csv")
    _, TCBSS, _ = load_spectra_csv(OUT_SS_PRE / "TCBSS.csv")

    # 残差光谱
    residual_all = TCBSS - TS_pre
    save_spectra_csv(
        OUT_RESIDUAL / "residual_spectra.csv",
        wavelength,
        residual_all,
        SAMPLE_IDS,
    )

    # 训练集
    # X_res_train = np.vstack([TCBSS[TRAIN_IDX],TS_pre[TRAIN_IDX]])
    # X_res_train = TS_pre[TRAIN_IDX]
    # Y_res_train = residual_all[TRAIN_IDX]

    ts_train = TS_pre[TRAIN_IDX]
    ss_train = TCBSS[TRAIN_IDX]
    ts_pred = TS_pre[PRED_IDX]
    residual_train = residual_all[TRAIN_IDX]

    # ---------- CORAL 建模 ----------
    ts_train_coral = coral_align(ss_train, ts_train)
    n_train, n_wl = ts_train.shape

    X_train = np.hstack([ts_train_coral, np.ones((n_train, 1))])
    W, _, _, _ = np.linalg.lstsq(X_train, residual_train, rcond=None)

    X_pred = np.hstack([TS_pre, np.ones((TS_pre.shape[0], 1))])
    residual_pred = X_pred @ W

    TS_reconstructed = TS_pre + residual_pred

    save_spectra_csv(
    OUT_RESIDUAL / "reconstructed_TS.csv",
    wavelength,
    TS_reconstructed,
    SAMPLE_IDS,
    )

    # ---------- 评估 ----------
    pairs = {
        "rec": TS_reconstructed,  # reconstructed_TS vs TCBSS
        "pre": TS_pre,            # preprocessed_TS vs TCBSS
    }

    records = []
    for i, sid in enumerate(SAMPLE_IDS):
        row = {"sample": sid}
        for prefix, arr in pairs.items():
            m = calc_metrics(arr[i], TCBSS[i])
            for k, v in m.items():
                row[f"{prefix}_{k}"] = v
        records.append(row)


    sim_df = pd.DataFrame(records).set_index("sample").T
    sim_df.to_csv(RUN_DIR / "spectrum_similary.csv", encoding="utf-8-sig")

    print(f"[step3] 残差模型完成")


if __name__ == "__main__":
    run()