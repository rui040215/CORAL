# step5_element_contant.py
# 用重构 TS 光谱输入高质量仪器的元素模型，预测元素含量
# 对每个元素输出：
#   - 元素_contant.csv   预测值与真实值
#   - 元素_evaluation.csv RMSE、ARE 评估

import joblib
import numpy as np
import pandas as pd

from utils import (
    load_spectra_csv,
    load_elements,
    rmse_score,
    are_score,
    evaluate_splits,
)
from config import (
    OUT_RESIDUAL,
    OUT_ELEMENT,
    OUT_ELEMENT_CONT,
    ELEMENT_FILE,
    SAMPLE_IDS,
    TRAIN_IDS,
    PRED_IDS,
)


def run():
    _, TS_reconstructed, _ = load_spectra_csv(OUT_RESIDUAL / "reconstructed_TS.csv")
    elements = load_elements(ELEMENT_FILE, SAMPLE_IDS)

    eval_records = []

    for elem in elements.columns:
        model_path = OUT_ELEMENT / f"{elem}_TCBSS_model.pkl"
        if not model_path.exists():
            continue

        model = joblib.load(model_path)
        y_pred_all = model.predict(TS_reconstructed).ravel()
        y_true_all = elements[elem].values.astype(float)

        # 保存预测结果
        out_df = pd.DataFrame(
            {"true": y_true_all, "pred": y_pred_all},
            index=[str(s) for s in SAMPLE_IDS],
        ).T
        out_df.to_csv(
            OUT_ELEMENT_CONT / f"{elem}_contant.csv", encoding="utf-8-sig"
        )

        # 三段评估
        rows = evaluate_splits(
            y_true_all, y_pred_all, SAMPLE_IDS, TRAIN_IDS, PRED_IDS
        )
        for r in rows:
            eval_records.append(
                {
                    "element": elem,
                    "split": r["split"],
                    "RMSE": r["RMSE"],
                    "ARE(%)": r["ARE(%)"],
                }
            )

        pd.DataFrame(rows).to_csv(
            OUT_ELEMENT_CONT / f"{elem}_evaluation.csv",
            index=False,
            encoding="utf-8-sig",
        )

    pd.DataFrame(eval_records).to_csv(
        OUT_ELEMENT_CONT / "element_contant_evaluation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("[step5] 元素含量预测与评估完成")


if __name__ == "__main__":
    run()