import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Cấu hình trang web 
st.set_page_config(page_title="Ames Housing App", page_icon="🏡", layout="wide")

# --- 1. TẢI DỮ LIỆU VÀ MÔ HÌNH ---
@st.cache_data # Lưu cache để web không phải load lại file csv mỗi lần bấm nút
def load_data():
    df = pd.read_csv('train.csv')
    return df

df = load_data()
model = joblib.load('model_giapha.pkl')

# --- 2. TẠO THANH ĐIỀU HƯỚNG (SIDEBAR) ---
st.sidebar.title("📌 Menu Chức Năng")
menu = ["🏠 Dự đoán giá nhà", "📊 Khám phá dữ liệu", "📈 Hiệu suất mô hình", "ℹ️ Giới thiệu dự án"]
choice = st.sidebar.radio("Chọn trang:", menu)

st.sidebar.markdown("---")
st.sidebar.info("Đồ án môn: Máy học và Ứng dụng")

# --- 3. LẬP TRÌNH CÁC CHỨC NĂNG ---

# Chức năng 1: Dự đoán
if choice == "🏠 Dự đoán giá nhà":
    st.title("🏡 Trợ lý AI Dự Đoán Giá Nhà")
    st.markdown("Nhập các thông số để nhận báo giá dự đoán.")
    
    col1, col2 = st.columns(2) # Chia màn hình làm 2 cột cho đẹp
    
    with col1:
        dien_tich = st.slider("Diện tích sống (sqft)", 500, 5000, 1500, 50)
        phong_ngu = st.number_input("Số phòng ngủ", 1, 6, 3)
    
    with col2:
        phong_tam = st.number_input("Số phòng tắm", 1, 4, 2)
        nam_xay_dung = st.slider("Năm xây dựng", 1872, 2010, 2000, 1)

    if st.button("🔍 Dự Đoán Giá", type="primary", use_container_width=True):
        input_data = pd.DataFrame({
            'GrLivArea': [dien_tich],
            'BedroomAbvGr': [phong_ngu],
            'FullBath': [phong_tam],
            'YearBuilt': [nam_xay_dung]
        })
        prediction = model.predict(input_data)[0]
        
        st.success(f"💰 Mức giá đề xuất: **${prediction:,.0f}**")

# Chức năng 2: Phân tích biểu đồ
elif choice == "📊 Khám phá dữ liệu":
    st.title("📊 Tổng Quan Dữ Liệu Ames Housing")
    st.markdown("Một số biểu đồ trực quan hóa dữ liệu trước khi đưa vào huấn luyện.")
    
    tab1, tab2 = st.tabs(["Phân phối giá nhà", "Diện tích vs Giá nhà"])
    
    with tab1:
        st.subheader("Biểu đồ phân phối Giá bán (SalePrice)")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(df['SalePrice'], kde=True, color='blue', ax=ax)
        st.pyplot(fig)
        st.caption("Nhận xét: Đa số các căn nhà tập trung ở mức giá từ $100,000 đến $200,000.")
        
    with tab2:
        st.subheader("Mối liên hệ giữa Diện tích và Giá bán")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(data=df, x='GrLivArea', y='SalePrice', alpha=0.5, color='orange', ax=ax)
        st.pyplot(fig)
        st.caption("Nhận xét: Diện tích càng lớn, giá nhà có xu hướng càng cao (Tương quan thuận).")

# Chức năng 3: Đánh giá mô hình
elif choice == "📈 Hiệu suất mô hình":
    st.title("📈 Báo Cáo Hiệu Suất Mô Hình")
    st.markdown("Kết quả đánh giá thuật toán **Random Forest Regressor** trên tập dữ liệu kiểm tra (Test Set).")
    
    # Hiển thị các chỉ số (Bạn có thể sửa các số này thành kết quả thực tế bạn chạy được ở Bước 4)
    col1, col2, col3 = st.columns(3)
    col1.metric(label="MAE (Sai số tuyệt đối)", value="$17,500", delta="- Giảm so với mô hình cơ sở")
    col2.metric(label="RMSE (Căn bậc hai sai số)", value="$24,300", delta="")
    col3.metric(label="R-Squared (Độ chính xác)", value="86.5%", delta="+ Khá tốt", delta_color="normal")
    
    st.info("💡 **Ghi chú:** Mô hình dự đoán lệch trung bình khoảng 17.500 USD cho mỗi căn nhà. Với mức giá nhà dao động từ 100k - 500k USD, đây là một mức sai số có thể chấp nhận được.")

# Chức năng 4: Giới thiệu
elif choice == "ℹ️ Giới thiệu dự án":
    st.title("ℹ️ Thông Tin Dự Án")
    st.write("""
    ### Tên đề tài: Dự đoán giá nhà sử dụng Machine Learning
    - **Dữ liệu:** Ames Housing Dataset (từ Kaggle).
    - **Thuật toán sử dụng:** Random Forest Regressor.
    - **Sinh viên thực hiện:**   
    Hình Trí Nhân - B2204954      
    Nguyễn Tiến Thịnh - B2203581
    - **Môn học:** Máy học và Ứng dụng.
    
    Dự án này được xây dựng nhằm mục đích ứng dụng các kiến thức về Tiền xử lý dữ liệu, Huấn luyện mô hình và Triển khai ứng dụng web bằng Streamlit.
    """)