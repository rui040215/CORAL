# step2_preprocess_SS.py
# 高质量仪器光谱预处理
# 分支 A：波段截取 260-429 nm -> SG -> SNV，输出 preprocessed_SS.csv
# 分支 B：不截取波段 -> SG -> SNV，输出 preprocessed_SS_no_trunc.csv
# 高质量光谱强度列：第 2-11 列

from utils import load_spectra, snv_sg, save_spectra_csv, truncate_wavelength
from config import SS_DIR, SAMPLE_IDS, OUT_SS_PRE, W_MIN, W_MAX

SS_COLS = (1, 11)


def run():
    SS_raw, wavelength = load_spectra(
        SS_DIR, SAMPLE_IDS, intensity_cols=SS_COLS
    )

    # ---- 分支 A：波段截取 260-429 nm ----
    w_trunc, SS_trunc = truncate_wavelength(wavelength, SS_raw, W_MIN, W_MAX)
    TCBSS = snv_sg(SS_trunc)
    save_spectra_csv(
        OUT_SS_PRE / "TCBSS.csv",
        w_trunc,
        TCBSS,
        SAMPLE_IDS,
    )

    # ---- 分支 B：不截取波段，全波段 SG + SNV ----
    TSS = snv_sg(SS_raw)
    save_spectra_csv(
        OUT_SS_PRE / "TSS.csv",
        wavelength,
        TSS,
        SAMPLE_IDS,
    )

    print(
        f"[step2] 高质量光谱预处理完成："
        f"截取后波长点数={len(w_trunc)}，"
        f"全波段波长点数={len(wavelength)}"
    )


if __name__ == "__main__":
    run()