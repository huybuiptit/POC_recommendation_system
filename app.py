import ast
import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import boto3
import io
from annoy import AnnoyIndex
from dotenv import load_dotenv
from typing import Tuple, Any

# --- 0. HELPER CLASS ---
class FittedTfidfVectorizer:
    """Wrapper class combining CountVectorizer and TfidfTransformer"""
    def __init__(self, count_vectorizer, tfidf_transformer):
        self.count_vec = count_vectorizer
        self.tfidf_tr = tfidf_transformer
        
    def transform(self, X):
        """Transform text to TF-IDF matrix"""
        tf = self.count_vec.transform(X)
        return self.tfidf_tr.transform(tf)
    
    def get_feature_names_out(self):
        """Get feature names from count vectorizer"""
        return self.count_vec.get_feature_names_out()

# --- 1. CẤU HÌNH ---
load_dotenv()
st.set_page_config(page_title="AI Product Discovery", layout="wide", page_icon="🛍️")

# Kết nối R2 để lấy Metadata (Hình ảnh, Giá, Tiêu đề)
s3_client = boto3.client(
    's3',
    endpoint_url=os.getenv("R2_ENDPOINT_URL"),
    aws_access_key_id=os.getenv("R2_ACCESS_KEY"),
    aws_secret_access_key=os.getenv("R2_SECRET_KEY")
)
BUCKET_NAME = os.getenv("BUCKET_NAME")

# --- 2. HÀM LOAD DỮ LIỆU ---
@st.cache_resource
def load_assets() -> Tuple[pd.DataFrame, Any, AnnoyIndex]:
    # 2.1 Load Vectorizer từ R2 (để biến câu query của user thành vector)
    vectorizer = None
    
    # Try to load from local cache first
    local_vectorizer_path = "local_data/vectorizer.pkl"
    if os.path.exists(local_vectorizer_path):
        with st.spinner("🚀 Đang tải Vectorizer từ cache..."):
            try:
                with open(local_vectorizer_path, 'rb') as f:
                    vectorizer = pickle.load(f)
                    # Validate that it's the correct type
                    if not hasattr(vectorizer, 'count_vec') or not hasattr(vectorizer, 'tfidf_tr'):
                        st.warning("⚠️ Vectorizer format không hợp lệ. Sử dụng Vectorizer mặc định...")
                        vectorizer = None
            except Exception as e:
                st.warning(f"⚠️ Lỗi khi đọc vectorizer cache: {e}")
                vectorizer = None
    
    # Nếu không có vectorizer hợp lệ
    if vectorizer is None:
        st.error("❌ Không tìm thấy vectorizer! Vui lòng chạy extract_vectorizer.py trước.")
        st.stop()
    
    # 2.2 Load mapping ID từ local (đã build từ script trước)
    df_map = pd.read_parquet("local_data/id_map.parquet")
    
    # 2.3 Load Annoy Index từ local (Dùng cơ chế mmap cực nhanh)
    dim = len(vectorizer.get_feature_names_out())
    annoy_idx = AnnoyIndex(dim, 'angular')
    annoy_idx.load("local_data/products.ann")
    
    return df_map, vectorizer, annoy_idx

@st.cache_data(ttl=3600)  # Cache for 1 hour
def get_metadata_from_r2_cached(asin_tuple, cat_tuple):
    """Truy xuất Metadata trực tiếp từ các partition trên R2 - OPTIMIZED (cached)"""
    asin_list = list(asin_tuple)
    cat_list = list(cat_tuple)
    all_meta = []
    unique_cats = set(cat_list)
    
    for cat in unique_cats:
        prefix = f"parquet-data/meta/{cat}/"
        try:
            resp = s3_client.list_objects_v2(Bucket=BUCKET_NAME, Prefix=prefix, MaxKeys=100)
            # Chỉ lấy các file parquet
            parts = [o['Key'] for o in resp.get('Contents', []) if '.parquet' in o['Key'] and '_SUCCESS' not in o['Key']]
            
            if not parts:
                continue
            
            # Giới hạn số file để tránh quá lâu (lấy file đầu tiên chứa items)
            for p_key in parts[:5]:  # Chỉ check 5 file đầu tiên
                try:
                    obj = s3_client.get_object(Bucket=BUCKET_NAME, Key=p_key)
                    pdf = pd.read_parquet(io.BytesIO(obj['Body'].read()))
                    # Lọc lấy những sản phẩm nằm trong danh sách gợi ý
                    matched = pdf[pdf['parent_asin'].isin(asin_list)]
                    if not matched.empty:
                        all_meta.append(matched)
                        # Nếu tìm được đủ kết quả, dừng
                        if len(pd.concat(all_meta, ignore_index=True)) >= len(asin_list):
                            break
                except Exception as e:
                    continue
        except Exception as e:
            continue
                
    return pd.concat(all_meta, ignore_index=True) if all_meta else pd.DataFrame()

def get_metadata_from_r2(asin_list, cat_list):
    """Wrapper để gọi cached version"""
    return get_metadata_from_r2_cached(tuple(asin_list), tuple(cat_list))

# --- 3. GIAO DIỆN NGƯỜI DÙNG ---
st.title("🛒 Amazon Smart Recommender")
st.markdown("Hệ thống gợi ý sử dụng **TF-IDF** + **Annoy** trên Cloudflare R2.")

# Khởi tạo engine
if not os.path.exists("local_data/products.ann"):
    st.error("❌ Không tìm thấy file index local! Hãy chạy script tạo index trước.")
    st.stop()

df_map, vectorizer, annoy_idx = load_assets()

# Thanh tìm kiếm
query = st.text_input("Tìm kiếm sản phẩm tương tự:", placeholder="Ví dụ: 'a math book for beginners' hoặc 'gaming mouse'")

if query:
    with st.spinner("🔍 Đang tính toán và gợi ý..."):
        # Bước 1: Vector hóa text query
        q_vec = vectorizer.transform([query]).toarray()[0]
        
        # Bước 2: Search top 6 sản phẩm gần nhất
        neighbor_ids = annoy_idx.get_nns_by_vector(q_vec, 6)
        res_brief = df_map.iloc[neighbor_ids]
        
        # Bước 3: Lấy Metadata từ R2
        df_meta = get_metadata_from_r2(res_brief['parent_asin'].tolist(), res_brief['main_category'].tolist())
        
        # Bước 4: Hiển thị
        st.subheader(f"Kết quả cho: '{query}'")
        cols = st.columns(3)
        
        for i, asin in enumerate(res_brief['parent_asin']):
            # Kiểm tra xem có lấy được metadata không
            if asin in df_meta['parent_asin'].values:
                item = df_meta[df_meta['parent_asin'] == asin].iloc[0]
                with cols[i % 3]:
                    # Xử lý ảnh - parse raw parquet image string or dict
                    img = "https://via.placeholder.com/150"
                    try:
                        images = item.get('images')
                        if isinstance(images, str):
                            try:
                                images = ast.literal_eval(images)
                            except Exception:
                                images = None
                        if isinstance(images, dict):
                            # images may contain lists of URLs under 'large', 'hi_res', or 'thumb'
                            for key in ('large', 'hi_res', 'thumb'):
                                value = images.get(key)
                                if isinstance(value, list) and value:
                                    candidate = value[0]
                                    if isinstance(candidate, str) and candidate.startswith('http'):
                                        img = candidate
                                        break
                        elif isinstance(images, list) and images:
                            first_img = images[0]
                            if isinstance(first_img, str) and first_img.startswith('http'):
                                img = first_img
                            elif isinstance(first_img, dict):
                                for key in ('large', 'hi_res', 'thumb'):
                                    value = first_img.get(key)
                                    if isinstance(value, list) and value:
                                        candidate = value[0]
                                        if isinstance(candidate, str) and candidate.startswith('http'):
                                            img = candidate
                                            break
                    except Exception:
                        pass
                    
                    try:
                        st.image(img, use_container_width=True)
                    except Exception:
                        st.warning("❌ Ảnh không khả dụng")
                    
                    title = item.get('title', 'N/A')
                    if isinstance(title, str):
                        st.write(f"**{title[:65]}...** " if len(title) > 65 else f"**{title}**")
                    
                    price = item.get('price', 'Liên hệ')
                    st.success(f"💰 {price}")
                    
                    rating = item.get('average_rating', 'N/A')
                    store = item.get('store', 'Amazon')
                    st.caption(f"⭐ {rating} | {store}")
                    st.divider()
            else:
                with cols[i % 3]:
                    st.warning(f"Sản phẩm {asin} (No Metadata)")