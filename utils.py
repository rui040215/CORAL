# utils.py
# 通用工具函数：读取、预处理、保存、PLSR、评估指标

import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import r2_score
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import LeaveOneOut

# ---------- 文件查找与读取 ----------

def find_sample_file(folder, sid):
    """根据样品序号查找光谱文件（从文件名中提取第一个数字匹配）"""
    folder = Path(folder)
    for p in folder.iterdir():
        if p.is_file():
            nums = re.findall(r"\d+", p.stem)
            if nums and int(nums[0]) == sid:
                return p
    raise FileNotFoundError(f"未找到样品 {sid} 的文件：{folder}")


def read_spectrum_file(path, intensity_cols=(1, 6)):
    """
    读取单个光谱文件。
    第一列为波长；intensity_cols 指定强度列范围（左闭右开）。
    默认 (1, 6) 表示第 2-6 列，对应低质量光谱；
    高质量光谱用 (1, 11) 表示第 2-11 列。
    """
    path = Path(path)
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path, header=None)
    else:
        try:
            df = pd.read_csv(path, header=None, sep=None, engine="python")
        except Exception:
            df = pd.read_csv(path, header=None, sep=r"\s+")

    # 若第一行不是数字，视为表头
    try:
        float(df.iloc[0, 0])
    except Exception:
        df = df.iloc[1:].reset_index(drop=True)

    wavelength = pd.to_numeric(df.iloc[:, 0], errors="coerce").values
    intensity_df = df.iloc[:, intensity_cols[0]:intensity_cols[1]].apply(
        pd.to_numeric, errors="coerce"
    )
    intensity = intensity_df.mean(axis=1).values

    mask = np.isfinite(wavelength) & np.isfinite(intensity)
    wavelength = wavelength[mask]
    intensity = intensity[mask]

    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    intensity = intensity[order]

    # 波长去重，重复波长取均值
    if len(np.unique(wavelength)) < len(wavelength):
        tmp = (
            pd.DataFrame({"w": wavelength, "i": intensity})
            .groupby("w", as_index=False)["i"]
            .mean()
        )
        wavelength = tmp["w"].values
        intensity = tmp["i"].values

    return wavelength, intensity


def load_spectra(folder, sample_ids, target_wavelength=None, intensity_cols=(1, 6)):
    """
    读取多个样品光谱。
    target_wavelength 不为 None 时，按该波长对每个样品做 pchip 插值；
    intensity_cols 用于指定强度列范围。
    """
    waves = None
    spectra = []

    for sid in sample_ids:
        p = find_sample_file(folder, sid)
        w, x = read_spectrum_file(p, intensity_cols=intensity_cols)

        if target_wavelength is not None:
            need_interp = len(w) != len(target_wavelength)
            if not need_interp:
                need_interp = not np.allclose(w, target_wavelength)

            if need_interp:
                f = PchipInterpolator(w, x, extrapolate=False)
                x_new = f(target_wavelength)
                if np.isnan(x_new).any():
                    x_new = np.interp(target_wavelength, w, x)
                x = x_new
                w = target_wavelength

        if waves is None:
            waves = w

        spectra.append(x)

    return np.asarray(spectra), waves


def load_elements(path, sample_ids):
    """读取元素含量表，整理为 index=样品序号，columns=元素"""
    raw = pd.read_excel(path)
    first_col = raw.columns[0]
    first_vals = raw[first_col].astype(str).str.extract(r"(\d+)")[0]

    if first_vals.notna().sum() >= len(raw) * 0.8:
        # 第一列是样品序号
        raw[first_col] = first_vals.values
        raw = raw.dropna(subset=[first_col])
        raw[first_col] = raw[first_col].astype(int)
        raw = raw.set_index(first_col)
    else:
        # 否则转置，列名里包含样品序号
        raw = raw.T
        idx = raw.index.astype(str).str.extract(r"(\d+)")[0]
        raw = raw.loc[idx.notna()]
        raw.index = idx[idx.notna()].astype(int)

    raw = raw.apply(pd.to_numeric, errors="coerce")
    raw = raw.loc[[s for s in sample_ids if s in raw.index]]
    raw = raw.dropna(axis=1, how="all")
    return raw


# ---------- 波段截取 ----------

def truncate_wavelength(wavelength, matrix, w_min, w_max):
    """按波长范围截取光谱矩阵，返回 (新波长, 新矩阵)"""
    mask = (wavelength >= w_min) & (wavelength <= w_max)
    if mask.sum() == 0:
        raise ValueError(f"波段 {w_min}-{w_max} nm 内没有数据点")
    return wavelength[mask], matrix[:, mask]


# ---------- 预处理 ----------

def snv_sg(X, window=9, poly=3):
    """SNV 归一化 + SG 平滑"""
    # 1. 先做 SNV（逐行归一化）
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, ddof=1, keepdims=True)
    std[std == 0] = 1.0
    X_snv = (X - mean) / std

    # 2. 再做 SG 平滑
    if X_snv.shape[1] < window:
        window = X_snv.shape[1] if X_snv.shape[1] % 2 == 1 else X_snv.shape[1] - 1
    if window < poly + 2:
        return X_snv

    return savgol_filter(X_snv, window_length=window, polyorder=poly, axis=1)


# ---------- 保存与读取 ----------

def save_spectra_csv(path, wavelength, matrix, sample_ids):
    """保存光谱矩阵，每列为一个样品序号，首列为波长"""
    df = pd.DataFrame(matrix.T, columns=[str(s) for s in sample_ids])
    df.insert(0, "wavelength", wavelength)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def load_spectra_csv(path):
    """读取光谱矩阵 CSV，返回 (wavelength, matrix, sample_ids)"""
    df = pd.read_csv(path)
    wavelength = df["wavelength"].values
    sample_ids = [int(c) for c in df.columns[1:]]
    matrix = df.iloc[:, 1:].values.T
    return wavelength, matrix, sample_ids


# ---------- PLSR ----------

def loocv_pls(X, Y, n_components):
    """
    PLSR 留一交叉验证，返回 RMSE、SE、预测值、真实值。

    - Y 为 1D 或单列 2D：走单输出逻辑。
    - Y 为多列 2D：走多输出逻辑，一次 LOOCV 预测所有列。
    """
    X = np.asarray(X)
    Y = np.asarray(Y, dtype=np.float64)

    is_single = (Y.ndim == 1) or (Y.ndim == 2 and Y.shape[1] == 1)
    if Y.ndim == 1:
        Y = Y[:, None]  # 统一成 2D 处理

    n_samples, n_targets = Y.shape
    n_components = int(min(n_components, X.shape[0] - 1, X.shape[1]))

    loo = LeaveOneOut()
    all_preds = np.empty((n_samples, n_targets), dtype=np.float64)

    for train_idx, test_idx in loo.split(X):
        model = PLSRegression(n_components=n_components, scale=False)
        model.fit(X[train_idx], Y[train_idx])
        all_preds[test_idx] = model.predict(X[test_idx])

    trues = Y
    err = all_preds - trues
    rmse = float(np.sqrt(np.mean(err ** 2)))

    sample_rmse = np.sqrt(np.mean(err ** 2, axis=1))
    se = (
        np.std(sample_rmse, ddof=1) / np.sqrt(len(sample_rmse))
        if len(sample_rmse) > 1
        else 0.0
    )

    # 单输出时，返回 1D，保持与原 _loocv_pls_single 一致
    if is_single:
        return rmse, se, all_preds.ravel(), trues.ravel()

    return rmse, se, all_preds, trues


def select_n_1se(X, Y, min_comp, max_comp):
    """根据 1-SE 准则选择 PLSR 主成分数"""
    max_comp = min(max_comp, X.shape[1], X.shape[0] - 1)
    min_comp = max(1, min_comp)
    if max_comp < min_comp:
        max_comp = min_comp

    results = []
    for n in range(min_comp, max_comp + 1):
        rmse, se, _, _ = loocv_pls(X, Y, n)
        results.append({"n_components": n, "RMSE": rmse, "SE": se})

    results_df = pd.DataFrame(results)
    min_rmse = results_df["RMSE"].min()
    min_se = results_df.loc[results_df["RMSE"].idxmin(), "SE"]
    threshold = min_rmse + min_se

    best_n = int(
        results_df.loc[results_df["RMSE"] <= threshold, "n_components"].iloc[0]
    )
    return best_n, results_df


def select_n_pcc(X, Y, min_comp, max_comp, tol=0.01):
    """
    按 LOOCV 的 PCC 找最大 PCC，直接选择最大 PCC 对应的主成分数。
    tol: 该参数保留以兼容原接口，但不再使用。
    """
    max_comp = min(max_comp, X.shape[1], X.shape[0] - 1)
    min_comp = max(1, min_comp)
    if max_comp < min_comp:
        max_comp = min_comp

    results = []
    for n in range(min_comp, max_comp + 1):
        rmse, se, preds, trues = loocv_pls(X, Y, n)
        p = preds.ravel()
        t = trues.ravel()
        if np.std(p) > 0 and np.std(t) > 0:
            pcc = float(np.corrcoef(p, t)[0, 1])
        else:
            pcc = np.nan
        results.append({"n_components": n, "RMSE": rmse, "PCC": pcc})

    results_df = pd.DataFrame(results).dropna(subset=["PCC"])
    if results_df.empty:
        return min_comp, pd.DataFrame(results)

    # 直接选 PCC 最大的主成分数
    best_idx = results_df["PCC"].idxmax()
    best_n_max_pcc = int(results_df.loc[best_idx, "n_components"])

    # 减一，且不小于 min_comp
    best_n = max(min_comp, best_n_max_pcc - 1)

    return best_n, pd.DataFrame(results)


# ---------- 评估指标 ----------

def are_score(y_true, y_pred):
    """平均相对误差 ARE，单位 %"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mask = np.abs(y_true) > 1e-12
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def rmse_score(y_true, y_pred):
    """均方根误差 RMSE"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def sam_score(x, y):
    """光谱角 SAM，单位度"""
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return np.nan
    cosv = np.clip(np.dot(x, y) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cosv))

def calc_metrics(x, y):
    """计算一组光谱对的相似性指标。"""
    rmse = np.sqrt(np.mean((x - y) ** 2))
    r2 = r2_score(y, x)
    pcc = (
        np.corrcoef(x, y)[0, 1]
        if np.std(x) > 0 and np.std(y) > 0
        else np.nan
    )
    sam = sam_score(x, y)
    return {"RMSE": rmse, "R2": r2, "PCC": pcc, "SAM(deg)": sam}

def evaluate_splits(y_true, y_pred, sample_ids, train_ids, pred_ids):
    """
    分别对训练集、预测集、全部样品计算 RMSE、ARE。
    返回一个 list[dict]，每项包含 split / RMSE / ARE(%)。
    注意：y_true / y_pred 长度必须与 sample_ids 一致。
    """
    sample_ids = list(sample_ids)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    train_mask = np.array([sid in train_ids for sid in sample_ids])
    pred_mask = np.array([sid in pred_ids for sid in sample_ids])
    all_mask = np.ones(len(sample_ids), dtype=bool)

    out = []
    for name, mask in [
        ("train", train_mask),
        ("predict", pred_mask),
        ("all", all_mask),
    ]:
        m = mask & np.isfinite(y_true)
        yt, yp = y_true[m], y_pred[m]
        if len(yt) == 0:
            out.append({"split": name, "RMSE": np.nan, "ARE(%)": np.nan})
        else:
            out.append(
                {
                    "split": name,
                    "RMSE": rmse_score(yt, yp),
                    "ARE(%)": are_score(yt, yp),
                }
            )
    return out

#------------CORAL 相关函数------------
def coral_align(Xs, Xt, lam=1e-3):
    Xs = np.asarray(Xs, dtype=float)
    Xt = np.asarray(Xt, dtype=float)

    cov_s = (Xs.T @ Xs) / max(len(Xs) - 1, 1) + lam * np.eye(Xs.shape[1])
    cov_t = (Xt.T @ Xt) / max(len(Xt) - 1, 1) + lam * np.eye(Xt.shape[1])

    ws, Vs = np.linalg.eigh(cov_s)
    wt, Vt = np.linalg.eigh(cov_t)
    ws = np.clip(ws, 1e-12, None)
    wt = np.clip(wt, 0, None)

    cov_s_inv_sqrt = Vs @ np.diag(1.0 / np.sqrt(ws)) @ Vs.T
    cov_t_sqrt = Vt @ np.diag(np.sqrt(wt)) @ Vt.T

    A = cov_s_inv_sqrt @ cov_t_sqrt
    return Xs @ A


def fit_predict_lam(lam, ts_tr, ss_tr, res_tr, ts_va):
    """用训练折拟合 W，返回验证折的预测重构光谱。"""
    ts_coral = coral_align(ss_tr, ts_tr, lam=lam)
    n_tr = ts_tr.shape[0]
    X_tr = np.hstack([ts_coral, np.ones((n_tr, 1))])
    W, _, _, _ = np.linalg.lstsq(X_tr, res_tr, rcond=None)

    X_va = np.hstack([ts_va, np.ones((ts_va.shape[0], 1))])
    return ts_va + X_va @ W


def loocv_pcc(lam, ts_train, ss_train, residual_train):
    """留一交叉验证，返回平均 PCC。"""
    n = ts_train.shape[0]
    pccs = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False

        recon_i = fit_predict_lam(
            lam,
            ts_train[mask], ss_train[mask], residual_train[mask],
            ts_train[i:i + 1],
        )
        m = calc_metrics(recon_i[0], ss_train[i])
        pccs.append(m["PCC"])
    return float(np.mean(pccs))