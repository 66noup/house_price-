"""
xu_ly.py
--------
Xử lý dữ liệu giá nhà (Kaggle: juhibhojani/house-price, file house_prices.csv),
huấn luyện các mô hình PHÂN LOẠI và vẽ các biểu đồ theo Bài 8 – Trực quan hóa mô hình học máy:
    1. Confusion Matrix (ma trận nhầm lẫn)
    2. Accuracy / Precision / Recall
    3. Decision Boundary (ranh giới quyết định)

Vì Slide 8 nói về bài toán phân loại, giá nhà (số liên tục) được chuyển thành NHÃN:
    - 2 lớp: "Giá thấp" / "Giá cao" (chia theo trung vị)
    - 3 lớp: "Thấp" / "Trung bình" / "Cao" (chia theo 3 phân vị bằng nhau)
"""

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score,
                             f1_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

# ============================================================
# 1. ĐỌC & LÀM SẠCH DỮ LIỆU
# ============================================================

# Hệ số quy đổi các đơn vị diện tích về sqft (feet vuông)
DON_VI_DIEN_TICH = {
    "sqft": 1.0, "sqyrd": 9.0, "sqm": 10.7639, "acre": 43560.0,
    "hectare": 107639.0, "ground": 2400.0, "cent": 435.6, "marla": 272.25,
    "kanal": 5445.0, "bigha": 27000.0, "biswa1": 1350.0, "biswa2": 1350.0,
}

COT_SO = ["dien_tich_sqft", "so_phong_ngu", "so_phong_tam", "so_ban_cong",
          "cho_dau_xe", "tang", "tong_so_tang"]
# Không dùng 'Status' vì gần như 100% là "Ready to Move" -> không có thông tin
COT_CHU = ["khu_vuc", "giao_dich", "noi_that", "huong", "so_huu"]

TEN_HIEN_THI = {
    "dien_tich_sqft": "Diện tích (sqft)",
    "log_dien_tich": "log10 Diện tích (sqft)",
    "so_phong_ngu": "Số phòng ngủ (BHK)",
    "so_phong_tam": "Số phòng tắm",
    "so_ban_cong": "Số ban công",
    "cho_dau_xe": "Chỗ đậu xe",
    "tang": "Tầng",
    "tong_so_tang": "Tổng số tầng",
}


def _tim_cot(df, *ung_vien):
    """Tìm tên cột trong df (không phân biệt hoa thường, khoảng trắng)."""
    chuan = {re.sub(r"[^a-z]", "", c.lower()): c for c in df.columns}
    for u in ung_vien:
        k = re.sub(r"[^a-z]", "", u.lower())
        if k in chuan:
            return chuan[k]
    return None


def doi_gia(x):
    """'42 Lac' -> 4_200_000 ; '1.40 Cr' -> 14_000_000 ; 'Call for Price' -> NaN"""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower().replace(",", "")
    m = re.match(r"([\d.]+)\s*(lac|lakh|cr|crore)?", s)
    if not m:
        return np.nan
    so = float(m.group(1))
    don_vi = m.group(2)
    if don_vi in ("lac", "lakh"):
        so *= 1e5
    elif don_vi in ("cr", "crore"):
        so *= 1e7
    return so


def doi_dien_tich(x):
    """'500 sqft' -> 500 ; '100 sqyrd' -> 900 ; '50 sqm' -> 538.2"""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower().replace(",", "")
    m = re.match(r"([\d.]+)\s*([a-z0-9]+)?", s)
    if not m:
        return np.nan
    so = float(m.group(1))
    don_vi = m.group(2) or "sqft"
    return so * DON_VI_DIEN_TICH.get(don_vi, np.nan)


def lay_so_dau(x):
    """'>10' -> 10 ; '2 Covered' -> 2 ; '3' -> 3"""
    if pd.isna(x):
        return np.nan
    m = re.search(r"\d+", str(x))
    return float(m.group()) if m else np.nan


def doi_tang(x):
    """'10 out of 11' -> (10, 11) ; 'Ground out of 4' -> (0, 4) ; 'Upper Basement out of 2' -> (-1, 2)"""
    if pd.isna(x):
        return (np.nan, np.nan)
    s = str(x).lower()
    phan = s.split("out of")
    tang_s = phan[0].strip()
    tong = lay_so_dau(phan[1]) if len(phan) > 1 else np.nan
    if "ground" in tang_s:
        tang = 0.0
    elif "basement" in tang_s:
        tang = -1.0
    else:
        tang = lay_so_dau(tang_s)
    return (tang, tong)


def lam_sach(df_goc: pd.DataFrame, so_khu_vuc_top: int = 40) -> pd.DataFrame:
    """Chuyển dữ liệu thô Kaggle thành bảng sạch, đặt tên cột tiếng Việt."""
    df = df_goc.copy()
    # Bộ dữ liệu Kaggle có ~64% dòng là tin đăng TRÙNG LẶP hoàn toàn (chỉ khác cột Index).
    # Nếu giữ lại, cùng một căn có thể vừa nằm trong tập train vừa trong tập test
    # -> accuracy bị đẩy lên cao giả tạo. Vì vậy phải loại trùng trước.
    c_index = _tim_cot(df, "Index")
    df = df.drop_duplicates(subset=[c for c in df.columns if c != c_index])
    c_gia = _tim_cot(df, "Amount(in rupees)", "Amount")
    c_tieu_de = _tim_cot(df, "Title")
    c_kv = _tim_cot(df, "location")
    c_carpet = _tim_cot(df, "Carpet Area")
    c_super = _tim_cot(df, "Super Area")
    c_tang = _tim_cot(df, "Floor")
    if c_gia is None:
        raise ValueError("Không tìm thấy cột 'Amount(in rupees)'. Hãy dùng đúng file house_prices.csv của Kaggle.")

    out = pd.DataFrame(index=df.index)
    out["gia"] = df[c_gia].map(doi_gia)

    dt = df[c_carpet].map(doi_dien_tich) if c_carpet else pd.Series(np.nan, index=df.index)
    if c_super:
        dt = dt.fillna(df[c_super].map(doi_dien_tich))
    out["dien_tich_sqft"] = dt

    if c_tieu_de:
        out["so_phong_ngu"] = df[c_tieu_de].astype(str).str.extract(r"(\d+)\s*BHK", flags=re.I)[0].astype(float)
    else:
        out["so_phong_ngu"] = np.nan

    for ten, cot in [("so_phong_tam", "Bathroom"), ("so_ban_cong", "Balcony"), ("cho_dau_xe", "Car Parking")]:
        c = _tim_cot(df, cot)
        out[ten] = df[c].map(lay_so_dau) if c else np.nan
    # Một số tin ghi chỗ đậu xe vô lý (34, 999...) -> giới hạn tối đa 10
    out["cho_dau_xe"] = out["cho_dau_xe"].clip(upper=10)

    if c_tang:
        t = df[c_tang].map(doi_tang)
        out["tang"] = t.map(lambda v: v[0])
        out["tong_so_tang"] = t.map(lambda v: v[1])
    else:
        out["tang"] = np.nan
        out["tong_so_tang"] = np.nan

    for ten, cot in [("tinh_trang", "Status"), ("giao_dich", "Transaction"), ("noi_that", "Furnishing"),
                     ("huong", "facing"), ("so_huu", "Ownership")]:
        c = _tim_cot(df, cot)
        out[ten] = df[c].astype("object") if c else np.nan

    # Khu vực: giữ top N, còn lại gộp thành "Khác"
    kv = df[c_kv].astype(str).str.strip().str.title() if c_kv else pd.Series("Khác", index=df.index)
    top = kv.value_counts().head(so_khu_vuc_top).index
    out["khu_vuc"] = np.where(kv.isin(top), kv, "Khác")

    # Bỏ dòng thiếu giá / diện tích; loại ngoại lai 1% hai đầu
    out = out.dropna(subset=["gia", "dien_tich_sqft"])
    out = out[(out["gia"] > 0) & (out["dien_tich_sqft"] > 0)]
    for c in ["gia", "dien_tich_sqft"]:
        lo, hi = out[c].quantile([0.01, 0.99])
        out = out[(out[c] >= lo) & (out[c] <= hi)]
    out["log_dien_tich"] = np.log10(out["dien_tich_sqft"])
    return out.reset_index(drop=True)


def tao_nhan(df: pd.DataFrame, so_lop: int = 2):
    """Tạo nhãn phân loại từ giá. Trả về (Series nhãn, danh sách tên lớp, ngưỡng)."""
    if so_lop == 2:
        nguong = [df["gia"].median()]
        ten = ["Giá thấp", "Giá cao"]
        y = np.where(df["gia"] > nguong[0], ten[1], ten[0])
    else:
        nguong = list(df["gia"].quantile([1 / 3, 2 / 3]))
        ten = ["Thấp", "Trung bình", "Cao"]
        y = np.select([df["gia"] <= nguong[0], df["gia"] <= nguong[1]], ten[:2], default=ten[2])
    return pd.Series(y, index=df.index, name="nhan"), ten, nguong


# ============================================================
# 2. MÔ HÌNH
# ============================================================

def danh_sach_mo_hinh():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16, n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
    }


def tao_pipeline(mo_hinh):
    tien_xu_ly = ColumnTransformer([
        ("so", Pipeline([("dien", SimpleImputer(strategy="median")),
                         ("chuan_hoa", StandardScaler())]), COT_SO),
        ("chu", Pipeline([("dien", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), COT_CHU),
    ])
    return Pipeline([("tien_xu_ly", tien_xu_ly), ("mo_hinh", mo_hinh)])


def chuan_bi_X(df):
    X = df[COT_SO + COT_CHU].copy()
    for c in COT_CHU:
        X[c] = X[c].astype("object").where(X[c].notna(), np.nan)
    return X


def huan_luyen(df, y, ten_mo_hinh, test_size=0.2):
    """Huấn luyện các mô hình được chọn. Trả về dict kết quả."""
    X = chuan_bi_X(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y,
                                              random_state=RANDOM_STATE)
    tat_ca = danh_sach_mo_hinh()
    ket_qua = {}
    for ten in ten_mo_hinh:
        pipe = tao_pipeline(tat_ca[ten])
        pipe.fit(X_tr, y_tr)
        y_du_doan = pipe.predict(X_te)
        ket_qua[ten] = {"pipeline": pipe, "y_du_doan": y_du_doan}
    return ket_qua, X_tr, X_te, y_tr, y_te


def bang_chi_so(ket_qua, y_te, nhan_duong=None):
    """Bảng Accuracy / Precision / Recall / F1 cho từng mô hình.
    - 2 lớp: precision/recall tính cho lớp positive (nhan_duong)
    - nhiều lớp: trung bình macro"""
    dong = []
    for ten, kq in ket_qua.items():
        yp = kq["y_du_doan"]
        if nhan_duong is not None:
            kw = dict(pos_label=nhan_duong, average="binary")
        else:
            kw = dict(average="macro")
        dong.append({
            "Mô hình": ten,
            "Accuracy": accuracy_score(y_te, yp),
            "Precision": precision_score(y_te, yp, zero_division=0, **kw),
            "Recall": recall_score(y_te, yp, zero_division=0, **kw),
            "F1-score": f1_score(y_te, yp, zero_division=0, **kw),
        })
    return pd.DataFrame(dong).set_index("Mô hình")


def bao_cao_tung_lop(y_te, y_du_doan, ten_lop):
    bc = classification_report(y_te, y_du_doan, labels=ten_lop, output_dict=True, zero_division=0)
    df = pd.DataFrame(bc).T
    df = df.rename(columns={"precision": "Precision", "recall": "Recall",
                            "f1-score": "F1-score", "support": "Số mẫu"})
    return df


def tp_fp_tn_fn(y_te, y_du_doan, ten_lop):
    """Với bài 2 lớp, lớp thứ 2 (ten_lop[1]) là Positive."""
    cm = confusion_matrix(y_te, y_du_doan, labels=ten_lop)
    tn, fp, fn, tp = cm.ravel()
    return {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def do_quan_trong(pipe, top=15):
    """Độ quan trọng đặc trưng (chỉ cho mô hình dạng cây)."""
    mh = pipe.named_steps["mo_hinh"]
    if not hasattr(mh, "feature_importances_"):
        return None
    ten = pipe.named_steps["tien_xu_ly"].get_feature_names_out()
    ten = [t.replace("so__", "").replace("chu__", "") for t in ten]
    ten = [TEN_HIEN_THI.get(t, t) for t in ten]
    # Gộp các cột one-hot về biến gốc (vd: khu_vuc_Mumbai -> Khu vực) để dễ đọc
    nhom = {"khu_vuc": "Khu vực", "tinh_trang": "Tình trạng", "giao_dich": "Giao dịch",
            "noi_that": "Nội thất", "huong": "Hướng", "so_huu": "Sở hữu"}
    ten = [next((v for k, v in nhom.items() if t.startswith(k + "_")), t) for t in ten]
    s = pd.Series(mh.feature_importances_, index=ten).groupby(level=0).sum().sort_values(ascending=False)
    return s.head(top)


# ============================================================
# 3. BIỂU ĐỒ
# ============================================================

MAU_LOP = ["#2E86AB", "#E4572E", "#76B041", "#9B5DE5"]


def _truc_gia(axis):
    """Định dạng trục giá (thang log) theo Lac / Cr, bỏ nhãn phụ để không chồng chữ."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    moc = [1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8]
    axis.set_major_locator(FixedLocator(moc))
    axis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v/1e7:g} Cr" if v >= 1e7 else f"{v/1e5:g} Lac"))
    axis.set_minor_formatter(NullFormatter())


def bd_phan_phoi_gia(df, nguong):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(np.log10(df["gia"]), bins=50, ax=ax, color="#2E86AB")
    for i, n in enumerate(nguong):
        ax.axvline(np.log10(n), color="#E4572E", ls="--", lw=2,
                   label=f"Ngưỡng chia lớp: {n/1e5:,.1f} Lac" if i == 0 else f"{n/1e5:,.1f} Lac")
    ax.set_xlabel("log10(Giá – rupee)")
    ax.set_ylabel("Số căn")
    ax.set_title("Phân phối giá nhà (thang log)")
    ax.legend()
    fig.tight_layout()
    return fig


def bd_so_luong_lop(y, ten_lop):
    fig, ax = plt.subplots(figsize=(5, 4))
    dem = y.value_counts().reindex(ten_lop)
    ax.bar(dem.index, dem.values, color=MAU_LOP[:len(ten_lop)])
    for i, v in enumerate(dem.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_title("Số mẫu mỗi lớp")
    ax.set_ylabel("Số căn")
    fig.tight_layout()
    return fig


def bd_scatter_dien_tich_gia(df, y, ten_lop, n_max=4000):
    d = df.assign(nhan=y.values)
    if len(d) > n_max:
        d = d.sample(n_max, random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(data=d, x="dien_tich_sqft", y="gia", hue="nhan", hue_order=ten_lop,
                    palette=MAU_LOP[:len(ten_lop)], s=12, alpha=0.6, ax=ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Diện tích (sqft, thang log)")
    ax.set_ylabel("Giá (thang log)")
    _truc_gia(ax.yaxis)
    ax.set_title("Diện tích và giá, tô màu theo lớp")
    ax.legend(title="Lớp")
    fig.tight_layout()
    return fig


def bd_gia_theo_nhom(df, cot, ten_cot):
    d = df.dropna(subset=[cot])
    thu_tu = d.groupby(cot)["gia"].median().sort_values(ascending=False).index[:15]
    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.35 * len(thu_tu) + 1)))
    sns.boxplot(data=d[d[cot].isin(thu_tu)], y=cot, x="gia", order=thu_tu,
                ax=ax, color="#9ecae1", showfliers=False)
    ax.set_xscale("log")
    ax.set_xlabel("Giá (thang log)")
    _truc_gia(ax.xaxis)
    ax.set_ylabel(ten_cot)
    ax.set_title(f"Giá theo {ten_cot.lower()}")
    fig.tight_layout()
    return fig


def bd_tuong_quan(df):
    cot = ["gia"] + COT_SO
    c = df[cot].corr(method="spearman")
    nhan = ["Giá"] + [TEN_HIEN_THI[x] for x in COT_SO]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(c, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                xticklabels=nhan, yticklabels=nhan, ax=ax)
    ax.set_title("Tương quan Spearman giữa các biến số")
    fig.tight_layout()
    return fig


def bd_confusion_matrix(y_te, y_du_doan, ten_lop, tieu_de="", chuan_hoa=False, ax=None):
    cm = confusion_matrix(y_te, y_du_doan, labels=ten_lop)
    tu_tao = ax is None
    if tu_tao:
        fig, ax = plt.subplots(figsize=(5, 4.2))
    if chuan_hoa:
        du_lieu = cm / cm.sum(axis=1, keepdims=True)
        fmt, cmap = ".1%", "Greens"
    else:
        du_lieu, fmt, cmap = cm, "d", "Blues"
    sns.heatmap(du_lieu, annot=True, fmt=fmt, cmap=cmap, cbar=False,
                xticklabels=ten_lop, yticklabels=ten_lop, ax=ax,
                annot_kws={"size": 13})
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(tieu_de)
    if tu_tao:
        fig.tight_layout()
        return fig


def bd_cm_tat_ca(ket_qua, y_te, ten_lop):
    n = len(ket_qua)
    cot = 2 if n > 1 else 1
    hang = int(np.ceil(n / cot))
    fig, axes = plt.subplots(hang, cot, figsize=(5.2 * cot, 4.3 * hang), squeeze=False)
    for ax, (ten, kq) in zip(axes.ravel(), ket_qua.items()):
        acc = accuracy_score(y_te, kq["y_du_doan"])
        bd_confusion_matrix(y_te, kq["y_du_doan"], ten_lop, f"{ten} (Accuracy={acc:.1%})", ax=ax)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def bd_so_sanh_chi_so(bang):
    d = bang[["Accuracy", "Precision", "Recall", "F1-score"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(d.index))
    w = 0.2
    for i, cot in enumerate(d.columns):
        cot_bar = ax.bar(x + (i - 1.5) * w, d[cot], w, label=cot, color=MAU_LOP[i])
        ax.bar_label(cot_bar, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(d.index)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Giá trị")
    ax.set_title("So sánh Accuracy, Precision, Recall, F1 giữa các mô hình")
    ax.legend(loc="upper center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout()
    return fig


def bd_precision_recall_tung_lop(bao_cao, ten_lop):
    d = bao_cao.loc[ten_lop, ["Precision", "Recall", "F1-score"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    d.plot(kind="bar", ax=ax, color=MAU_LOP[:3], rot=0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title("Precision / Recall / F1 theo từng lớp")
    ax.set_xlabel("")
    fig.tight_layout()
    return fig


def bd_do_quan_trong(s):
    fig, ax = plt.subplots(figsize=(7, 5))
    s.sort_values().plot(kind="barh", ax=ax, color="#2E86AB")
    ax.set_title("Độ quan trọng đặc trưng")
    ax.set_xlabel("Mức độ quan trọng")
    fig.tight_layout()
    return fig


# ---------- Ranh giới quyết định ----------

def ranh_gioi_quyet_dinh(df, y, ten_lop, dac_trung_x, dac_trung_y, ten_mo_hinh,
                         n_max=6000, do_phan_giai=250):
    """Huấn luyện mô hình CHỈ trên 2 đặc trưng để vẽ được ranh giới 2 chiều.
    Trả về (fig, accuracy trên tập kiểm tra)."""
    d = df[[dac_trung_x, dac_trung_y]].copy()
    d["nhan"] = y.values
    d = d.dropna()
    if len(d) > n_max:
        d = d.sample(n_max, random_state=RANDOM_STATE)

    X = d[[dac_trung_x, dac_trung_y]].values
    nhan_so = pd.Categorical(d["nhan"], categories=ten_lop).codes
    X_tr, X_te, y_tr, y_te = train_test_split(X, nhan_so, test_size=0.25, stratify=nhan_so,
                                              random_state=RANDOM_STATE)

    mo_hinh = Pipeline([("chuan_hoa", StandardScaler()),
                        ("mo_hinh", danh_sach_mo_hinh()[ten_mo_hinh])])
    mo_hinh.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, mo_hinh.predict(X_te))

    # Lưới điểm phủ không gian 2 đặc trưng
    x_min, x_max = np.percentile(X[:, 0], [0.5, 99.5])
    y_min, y_max = np.percentile(X[:, 1], [0.5, 99.5])
    px = (x_max - x_min) * 0.05 or 0.5
    py = (y_max - y_min) * 0.05 or 0.5
    xx, yy = np.meshgrid(np.linspace(x_min - px, x_max + px, do_phan_giai),
                         np.linspace(y_min - py, y_max + py, do_phan_giai))
    Z = mo_hinh.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    from matplotlib.colors import ListedColormap
    k = len(ten_lop)
    cmap = ListedColormap(MAU_LOP[:k])
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.contourf(xx, yy, Z, levels=np.arange(-0.5, k), cmap=cmap, alpha=0.25)
    ax.contour(xx, yy, Z, levels=np.arange(0.5, k - 0.5), colors="k", linewidths=1)

    # Rung nhẹ các điểm (jitter) cho biến rời rạc như số phòng để thấy được mật độ
    rng = np.random.default_rng(0)
    xs, ys = X_te[:, 0].astype(float), X_te[:, 1].astype(float)
    if len(np.unique(xs)) < 30:
        xs = xs + rng.uniform(-0.2, 0.2, len(xs))
    if len(np.unique(ys)) < 30:
        ys = ys + rng.uniform(-0.2, 0.2, len(ys))
    for i, ten in enumerate(ten_lop):
        m = y_te == i
        ax.scatter(xs[m], ys[m], s=10, alpha=0.6, color=MAU_LOP[i], label=ten, edgecolor="none")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(TEN_HIEN_THI.get(dac_trung_x, dac_trung_x))
    ax.set_ylabel(TEN_HIEN_THI.get(dac_trung_y, dac_trung_y))
    ax.set_title(f"Ranh giới quyết định – {ten_mo_hinh} (Accuracy={acc:.1%})")
    ax.legend(title="Lớp thực tế", loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig, acc
