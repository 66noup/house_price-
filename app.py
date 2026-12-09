"""
app.py – Ứng dụng Streamlit: Trực quan hóa mô hình học máy trên dữ liệu giá nhà (Kaggle)
Chạy:  streamlit run app.py
Dữ liệu: https://www.kaggle.com/datasets/juhibhojani/house-price  (file house_prices.csv)
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import xu_ly as xl

st.set_page_config(page_title="Trực quan hóa mô hình – Giá nhà", page_icon="🏠", layout="wide")


def ve(fig):
    """Hiển thị hình matplotlib rồi đóng lại để giải phóng bộ nhớ."""
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ------------------------------------------------------------
# THANH BÊN: chọn dữ liệu và tham số
# ------------------------------------------------------------
st.sidebar.header("⚙️ Thiết lập")
file_tai_len = st.sidebar.file_uploader("Tải lên house_prices.csv", type=["csv"])
DUONG_DAN_MAC_DINH = "house_prices.csv"

so_lop = st.sidebar.radio("Số lớp giá", [2, 3], index=0,
                          format_func=lambda k: "2 lớp (Thấp / Cao)" if k == 2 else "3 lớp (Thấp / TB / Cao)")
so_mau = st.sidebar.slider("Số mẫu dùng để huấn luyện", 5_000, 60_000, 30_000, step=5_000,
                           help="Sau khi bỏ tin trùng còn ~62 nghìn căn; lấy mẫu để chạy nhanh hơn.")
ti_le_test = st.sidebar.slider("Tỷ lệ tập kiểm tra", 0.1, 0.4, 0.2, step=0.05)
mo_hinh_chon = st.sidebar.multiselect("Mô hình", list(xl.danh_sach_mo_hinh()),
                                      default=list(xl.danh_sach_mo_hinh()))


@st.cache_data(show_spinner="Đang đọc và làm sạch dữ liệu...")
def doc_du_lieu(nguon):
    return xl.lam_sach(pd.read_csv(nguon, low_memory=False))


@st.cache_resource(show_spinner="Đang huấn luyện mô hình...")
def huan_luyen_cache(_df, khoa, so_lop, mo_hinh, ti_le_test):
    y, ten_lop, nguong = xl.tao_nhan(_df, so_lop)
    kq, X_tr, X_te, y_tr, y_te = xl.huan_luyen(_df, y, list(mo_hinh), ti_le_test)
    return y, ten_lop, nguong, kq, y_te


# ------------------------------------------------------------
# NẠP DỮ LIỆU
# ------------------------------------------------------------
st.title("🏠 Trực quan hóa mô hình học máy – Dữ liệu giá nhà Ấn Độ")
st.caption("Bài 8: Confusion Matrix • Accuracy / Precision / Recall • Decision Boundary")

if file_tai_len is not None:
    df_full = doc_du_lieu(file_tai_len)
    ten_nguon = file_tai_len.name
elif os.path.exists(DUONG_DAN_MAC_DINH):
    df_full = doc_du_lieu(DUONG_DAN_MAC_DINH)
    ten_nguon = DUONG_DAN_MAC_DINH
else:
    st.info("👈 Hãy tải lên file **house_prices.csv** (tải từ Kaggle: juhibhojani/house-price) "
            "hoặc đặt file cùng thư mục với app.py.")
    st.stop()

if not mo_hinh_chon:
    st.warning("Hãy chọn ít nhất một mô hình ở thanh bên.")
    st.stop()

df = df_full.sample(min(so_mau, len(df_full)), random_state=xl.RANDOM_STATE).reset_index(drop=True)
khoa = (ten_nguon, len(df_full), so_mau)
y, ten_lop, nguong, ket_qua, y_te = huan_luyen_cache(df, khoa, so_lop, tuple(mo_hinh_chon), ti_le_test)
nhan_duong = ten_lop[1] if so_lop == 2 else None

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Tổng quan dữ liệu", "🔲 2. Confusion Matrix", "🎯 3. Accuracy / Precision / Recall",
    "🗺️ 4. Decision Boundary", "📝 5. Kết luận"])

# ------------------------------------------------------------
# TAB 1 – TỔNG QUAN
# ------------------------------------------------------------
with tab1:
    st.subheader("1. Tổng quan dữ liệu & cách đặt bài toán")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số dòng sau làm sạch", f"{len(df_full):,}")
    c2.metric("Số dòng dùng huấn luyện", f"{len(df):,}")
    c3.metric("Giá trung vị", f"{df['gia'].median() / 1e5:,.1f} Lac")
    c4.metric("Diện tích trung vị", f"{df['dien_tich_sqft'].median():,.0f} sqft")

    if so_lop == 2:
        st.markdown(f"**Bài toán phân loại:** căn có giá > **{nguong[0] / 1e5:,.1f} Lac** (trung vị) "
                    f"→ *Giá cao* (Positive), còn lại → *Giá thấp* (Negative).")
    else:
        st.markdown(f"**Bài toán phân loại 3 lớp:** Thấp ≤ {nguong[0] / 1e5:,.1f} Lac < Trung bình ≤ "
                    f"{nguong[1] / 1e5:,.1f} Lac < Cao.")
    st.caption("1 Lac = 100.000 rupee; 1 Cr = 10.000.000 rupee. Cột 'Price (in rupees)' (giá/sqft) KHÔNG "
               "được đưa vào mô hình vì nó suy ra trực tiếp từ giá → gây rò rỉ dữ liệu (data leakage).")

    with st.expander("Xem 10 dòng dữ liệu đã làm sạch"):
        st.dataframe(df.head(10))

    a, b = st.columns([3, 2])
    with a:
        ve(xl.bd_phan_phoi_gia(df, nguong))
    with b:
        ve(xl.bd_so_luong_lop(y, ten_lop))
    a, b = st.columns(2)
    with a:
        ve(xl.bd_scatter_dien_tich_gia(df, y, ten_lop))
    with b:
        ve(xl.bd_tuong_quan(df))
    a, b = st.columns(2)
    with a:
        ve(xl.bd_gia_theo_nhom(df, "khu_vuc", "Khu vực"))
    with b:
        ve(xl.bd_gia_theo_nhom(df, "noi_that", "Nội thất"))

# ------------------------------------------------------------
# TAB 2 – CONFUSION MATRIX
# ------------------------------------------------------------
with tab2:
    st.subheader("2. Ma trận nhầm lẫn (Confusion Matrix)")
    st.markdown("Bảng n×n so sánh **nhãn dự đoán** (cột) với **nhãn thực tế** (hàng). "
                "Đường chéo chính là các dự đoán đúng.")
    mh = st.selectbox("Chọn mô hình", list(ket_qua), key="cm_mh")
    y_dd = ket_qua[mh]["y_du_doan"]

    a, b = st.columns(2)
    with a:
        ve(xl.bd_confusion_matrix(y_te, y_dd, ten_lop, f"{mh} – số lượng"))
    with b:
        ve(xl.bd_confusion_matrix(y_te, y_dd, ten_lop, f"{mh} – tỷ lệ theo hàng", chuan_hoa=True))

    if so_lop == 2:
        d = xl.tp_fp_tn_fn(y_te, y_dd, ten_lop)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("TP – đoán Cao, thật Cao", d["TP"])
        c2.metric("FP – đoán Cao, thật Thấp", d["FP"])
        c3.metric("TN – đoán Thấp, thật Thấp", d["TN"])
        c4.metric("FN – đoán Thấp, thật Cao", d["FN"])
        st.info(f"Trên {sum(d.values()):,} căn kiểm tra, {mh} đoán đúng {d['TP'] + d['TN']:,} căn. "
                f"Có {d['FP']:,} căn bị **định giá quá cao** (FP) và {d['FN']:,} căn bị **định giá quá thấp** (FN).")

    st.markdown("#### So sánh ma trận nhầm lẫn của tất cả mô hình")
    ve(xl.bd_cm_tat_ca(ket_qua, y_te, ten_lop))

# ------------------------------------------------------------
# TAB 3 – ACCURACY / PRECISION / RECALL
# ------------------------------------------------------------
with tab3:
    st.subheader("3. Accuracy, Precision, Recall")
    st.latex(r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}\quad Precision=\frac{TP}{TP+FP}\quad "
             r"Recall=\frac{TP}{TP+FN}\quad F1=\frac{2\cdot P\cdot R}{P+R}")
    if so_lop == 2:
        st.caption(f"Lớp Positive = '{nhan_duong}'.")
    else:
        st.caption("Bài 3 lớp: Precision/Recall/F1 là trung bình macro của 3 lớp.")

    bang = xl.bang_chi_so(ket_qua, y_te, nhan_duong)
    st.dataframe(bang.style.format("{:.3f}").highlight_max(axis=0, color="#c7e9c0"))
    ve(xl.bd_so_sanh_chi_so(bang))

    st.markdown("#### Chi tiết theo từng lớp")
    mh3 = st.selectbox("Chọn mô hình", list(ket_qua), key="m3")
    bc = xl.bao_cao_tung_lop(y_te, ket_qua[mh3]["y_du_doan"], ten_lop)
    a, b = st.columns([3, 2])
    with a:
        ve(xl.bd_precision_recall_tung_lop(bc, ten_lop))
    with b:
        st.dataframe(bc.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}",
                                      "F1-score": "{:.3f}", "Số mẫu": "{:,.0f}"}))

    if so_lop == 2:
        d = xl.tp_fp_tn_fn(y_te, ket_qua[mh3]["y_du_doan"], ten_lop)
        tp, fp, tn, fn = d["TP"], d["FP"], d["TN"], d["FN"]
        st.markdown(
            f"**Tính tay cho {mh3}:** Accuracy = ({tp}+{tn}) / {tp + tn + fp + fn} = "
            f"**{(tp + tn) / (tp + tn + fp + fn):.3f}** · Precision = {tp} / ({tp}+{fp}) = "
            f"**{tp / max(tp + fp, 1):.3f}** · Recall = {tp} / ({tp}+{fn}) = **{tp / max(tp + fn, 1):.3f}**")

    for ten in ("Random Forest", "Decision Tree"):
        if ten in ket_qua:
            s = xl.do_quan_trong(ket_qua[ten]["pipeline"])
            st.markdown(f"#### Đặc trưng ảnh hưởng nhiều nhất ({ten})")
            ve(xl.bd_do_quan_trong(s))
            break

# ------------------------------------------------------------
# TAB 4 – DECISION BOUNDARY
# ------------------------------------------------------------
with tab4:
    st.subheader("4. Ranh giới quyết định (Decision Boundary)")
    st.markdown("Để vẽ được trên mặt phẳng, mô hình được **huấn luyện lại chỉ với 2 đặc trưng** "
                "bạn chọn. Mỗi vùng màu là lớp mà mô hình sẽ dự đoán; đường đen là ranh giới; "
                "các chấm là căn nhà thật trong tập kiểm tra.")
    lua_chon = ["log_dien_tich", "so_phong_ngu", "so_phong_tam", "so_ban_cong",
                "cho_dau_xe", "tang", "tong_so_tang"]
    c1, c2, c3 = st.columns(3)
    fx = c1.selectbox("Trục X", lua_chon, index=0, format_func=lambda c: xl.TEN_HIEN_THI[c])
    fy = c2.selectbox("Trục Y", lua_chon, index=2, format_func=lambda c: xl.TEN_HIEN_THI[c])
    che_do = c3.radio("Hiển thị", ["Một mô hình", "So sánh tất cả"], horizontal=True)

    if fx == fy:
        st.warning("Hãy chọn 2 đặc trưng khác nhau.")
    elif che_do == "Một mô hình":
        mh4 = st.selectbox("Mô hình", list(ket_qua), key="m4")
        fig, acc = xl.ranh_gioi_quyet_dinh(df, y, ten_lop, fx, fy, mh4)
        ve(fig)
    else:
        cot = st.columns(2)
        for i, ten in enumerate(ket_qua):
            with cot[i % 2]:
                fig, acc = xl.ranh_gioi_quyet_dinh(df, y, ten_lop, fx, fy, ten)
                ve(fig)
    st.caption("Logistic Regression cho ranh giới gần thẳng; Decision Tree cho ranh giới dạng bậc thang; "
               "Random Forest và KNN cho ranh giới mềm/phức tạp hơn. Accuracy ở đây thấp hơn mô hình đầy đủ "
               "vì chỉ dùng 2 đặc trưng.")

# ------------------------------------------------------------
# TAB 5 – KẾT LUẬN (tự sinh từ kết quả)
# ------------------------------------------------------------
with tab5:
    st.subheader("5. Kết luận")
    bang = xl.bang_chi_so(ket_qua, y_te, nhan_duong)
    tot_nhat = bang["Accuracy"].idxmax()
    kem_nhat = bang["Accuracy"].idxmin()
    y_tot = ket_qua[tot_nhat]["y_du_doan"]
    dong = [
        f"- Mô hình tốt nhất theo Accuracy: **{tot_nhat}** ({bang.loc[tot_nhat, 'Accuracy']:.1%}); "
        f"kém nhất: **{kem_nhat}** ({bang.loc[kem_nhat, 'Accuracy']:.1%}).",
        f"- {tot_nhat}: Precision = {bang.loc[tot_nhat, 'Precision']:.1%}, Recall = {bang.loc[tot_nhat, 'Recall']:.1%}.",
    ]
    if so_lop == 2:
        d = xl.tp_fp_tn_fn(y_te, y_tot, ten_lop)
        loai = "định giá quá cao (FP)" if d["FP"] > d["FN"] else "định giá quá thấp (FN)"
        dong.append(f"- Lỗi phổ biến hơn của {tot_nhat} là **{loai}**: FP = {d['FP']:,}, FN = {d['FN']:,}.")
    else:
        cm = xl.confusion_matrix(y_te, y_tot, labels=ten_lop)
        lien_ke = cm[0, 1] + cm[1, 0] + cm[1, 2] + cm[2, 1]
        xa = cm[0, 2] + cm[2, 0]
        dong.append(f"- Trong các lỗi của {tot_nhat}, {lien_ke:,} lỗi là nhầm giữa 2 lớp liền kề, "
                    f"chỉ {xa:,} lỗi nhầm Thấp ↔ Cao.")
    for ten in ("Random Forest", "Decision Tree"):
        if ten in ket_qua:
            s = xl.do_quan_trong(ket_qua[ten]["pipeline"], top=3)
            dong.append(f"- Theo {ten}, 3 đặc trưng quan trọng nhất: " + ", ".join(f"**{i}**" for i in s.index) + ".")
            break
    st.markdown("\n".join(dong))
    st.download_button("⬇️ Tải bảng chỉ số (CSV)", bang.to_csv().encode("utf-8-sig"),
                       "chi_so_mo_hinh.csv", "text/csv")
