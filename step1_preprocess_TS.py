# step1_preprocess_TS.py
# 低质量仪器光谱预处理
# 输出：
#   TS_pchip.csv            仅 pchip 插值到 SS 截取后的波长
#   TS_no_pchip.csv         不插值，直接 SG + SNV
#   preprocessed_TS.csv     插值 + SG + SNV（残差建模、残差补偿使用）

from utils import (
    load_spectra,
    snv_sg,
    save_spectra_csv,
    truncate_wavelength,
)
from config import (
    TS_DIR,
    SS_DIR,
    SAMPLE_IDS,
    OUT_TS_PRE,
    W_MIN,
    W_MAX,
)

# 低质量光谱强度列：第 2-6 列
TS_COLS = (1, 2)
# 高质量光谱强度列：第 2-11 列
SS_COLS = (1, 11)


def run():
    # 以高质量光谱截取 260-429 nm 之后的波长为目标波长
    SS_raw, ss_wavelength = load_spectra(
        SS_DIR, SAMPLE_IDS, intensity_cols=SS_COLS
    )
    target_wavelength, _ = truncate_wavelength(
        ss_wavelength, SS_raw[:1, :], W_MIN, W_MAX
    )

    # ---- 分支 A：pchip 插值到目标波长 ----
    TS_raw_interp, _ = load_spectra(
        TS_DIR,
        SAMPLE_IDS,
        target_wavelength=target_wavelength,
        intensity_cols=TS_COLS,
    )
    save_spectra_csv(
        OUT_TS_PRE / "TS_pchip.csv", target_wavelength, TS_raw_interp, SAMPLE_IDS
    )

    TS_pre_interp = snv_sg(TS_raw_interp)
    save_spectra_csv(
        OUT_TS_PRE / "preprocessed_TS.csv",
        target_wavelength,
        TS_pre_interp,
        SAMPLE_IDS,
    )

    # ---- 分支 B：不插值，直接在原始 TS 波长上做 SG + SNV ----
    TS_raw_no_interp, ts_wavelength = load_spectra(
        TS_DIR, SAMPLE_IDS, intensity_cols=TS_COLS
    )
    TS_pre_no_interp = snv_sg(TS_raw_no_interp)
    save_spectra_csv(
        OUT_TS_PRE / "TS_no_interp.csv",
        ts_wavelength,
        TS_pre_no_interp,
        SAMPLE_IDS,
    )

    print(
        f"[step1] 低质量光谱预处理完成："
        f"插值后波长点数={len(target_wavelength)}，"
        f"不插值波长点数={len(ts_wavelength)}"
    )


if __name__ == "__main__":
    run()