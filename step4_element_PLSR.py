# step4_element_PLSR.py
# 元素预测模型，三种输入分别与元素含量做 PLSR：
#   - SS_trunc      ：截取 260-429 nm 后的高质量光谱
#   - SS_full       ：不截取波段的高质量光谱
#   - TS_no_interp  ：不插值处理的低质量光谱
# 主成分范围 3-15，1-SE 准则选择
# 每个元素、每种输入分别输出 LOOCV 的 RMSE 和 ARE

import joblib
import numpy as np
import pandas as pd

from sklearn.cross_decomposition import PLSRegression

from utils import (
    load_spectra_csv,
    load_elements,
    select_n_1se,
    evaluate_splits,
)
from config import (
    OUT_TS_PRE,
    OUT_SS_PRE,
    OUT_ELEMENT,
    ELEMENT_FILE,
    SAMPLE_IDS,
    TRAIN_IDS,
    PRED_IDS,
)


def run():
    # 三种输入
    _, TCBSS, _ = load_spectra_csv(OUT_SS_PRE / "TCBSS.csv")
    _, TSS, _ = load_spectra_csv(OUT_SS_PRE / "TSS.csv")
    _, TTS, _ = load_spectra_csv(OUT_TS_PRE / "TS_no_interp.csv")

    elements = load_elements(ELEMENT_FILE, SAMPLE_IDS)
    records = []

    sources = [("TCBSS", TCBSS),("TSS", TSS),("TTS", TTS)]

    for elem in elements.columns:
        y_all = elements[elem].values.astype(float)

        # 同时要求元素值有效
        train_mask = np.array([sid in TRAIN_IDS for sid in SAMPLE_IDS])
        train_mask = train_mask & np.isfinite(y_all)
        train_idx_e = np.where(train_mask)[0]

        if len(train_idx_e) < 5:
            continue

        y_train = y_all[train_idx_e].reshape(-1, 1)

        for source_name, X_all in sources:
            X_train = X_all[train_idx_e]

            # 1-SE 准则选主成分，范围 3-15
            best_n, select_df = select_n_1se(X_train, y_train, 3, 15)

            model = PLSRegression(n_components=best_n, scale=False)
            model.fit(X_train, y_train)

            joblib.dump(
                model, OUT_ELEMENT / f"{elem}_{source_name}_model.pkl"
            )
            select_df.to_csv(
                OUT_ELEMENT / f"{elem}_{source_name}_component_selection.csv",
                index=False,
                encoding="utf-8-sig",
            )

            # 全样品预测，用于三段评估
            y_pred_all = model.predict(X_all).ravel()

            rows = evaluate_splits(
                y_all, y_pred_all, SAMPLE_IDS, TRAIN_IDS, PRED_IDS
            )
            for r in rows:
                records.append(
                    {
                        "element": elem,
                        "source": source_name,
                        "n_components": best_n,
                        "split": r["split"],
                        "RMSE": r["RMSE"],
                        "ARE(%)": r["ARE(%)"],
                    }
                )

    pd.DataFrame(records).to_csv(
        OUT_ELEMENT / "element_LOOCV.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("[step4] 元素模型完成（3 路输入）")


if __name__ == "__main__":
    run()