import pandas as pd
import numpy as np
import boto3
import io
import os
from annoy import AnnoyIndex
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor

# --- 1. CẤU HÌNH ---
load_dotenv()
s3_client = boto3.client(
    's3',
    endpoint_url=os.getenv("R2_ENDPOINT_URL"),
    aws_access_key_id=os.getenv("R2_ACCESS_KEY"),
    aws_secret_access_key=os.getenv("R2_SECRET_KEY")
)
BUCKET_NAME = os.getenv("BUCKET_NAME")
SOURCE_PREFIX = "output/tfidf_results_v1/"

def download_one_file(f_key):
    """Tải một file parquet từ R2"""
    try:
        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key=f_key)
        return pd.read_parquet(io.BytesIO(obj['Body'].read()))
    except Exception as e:
        print(f"❌ Lỗi khi tải {f_key}: {e}")
        return None

def convert_spark_vector(vec):
    """Giải mã SparseVector từ Spark sang Dense cho Annoy"""
    if isinstance(vec, dict) and 'indices' in vec:
        size = int(vec['size'])
        dense_vec = np.zeros(size)
        dense_vec[vec['indices']] = vec['values']
        return dense_vec
    return np.array(vec)

def run_sampling_process():
    # Bước 1: Lấy danh sách file
    response = s3_client.list_objects_v2(Bucket=BUCKET_NAME, Prefix=SOURCE_PREFIX)
    files = [obj['Key'] for obj in response.get('Contents', []) if "part-" in obj['Key'] and ".parquet" in obj['Key']]
    
    # Chỉ lấy khoảng 20-30 file đầu tiên để đủ 500k items (tránh tải hết 100GB phí phạm)
    # Giả sử mỗi file part có khoảng 20k-50k items
    files_to_download = files[:20] 

    print(f"🚀 Đang tải song song {len(files_to_download)} file để lấy mẫu dữ liệu...")
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(download_one_file, files_to_download))
    
    # Gộp dữ liệu
    df_all = pd.concat([r for r in results if r is not None], ignore_index=True)
    
    # --- DÒNG QUAN TRỌNG: GIỚI HẠN CHÍNH XÁC 500,000 ITEMS ---
    if len(df_all) > 500000:
        print(f"✂️ Đang cắt bớt dữ liệu từ {len(df_all)} xuống còn 500,000 items...")
        df_all = df_all.head(500000)
    
    print(f"✅ Dữ liệu sẵn sàng: {len(df_all)} dòng.")

    # Bước 2: Khởi tạo Annoy
    sample_vec = convert_spark_vector(df_all['features'].iloc[0])
    true_dim = len(sample_vec)
    annoy_idx = AnnoyIndex(true_dim, 'angular')
    
    print(f"🧠 Đang nạp {len(df_all)} items vào Annoy (True Dim: {true_dim})...")
    for i, raw_vec in enumerate(df_all['features']):
        annoy_idx.add_item(i, convert_spark_vector(raw_vec))
        if i % 50000 == 0: print(f"  Đã xử lý {i} items...")

    print("🌳 Đang xây dựng cây chỉ mục (Building Trees)...")
    annoy_idx.build(10)

    # Bước 3: Lưu vào thư mục project
    target_dir = "local_data"
    if not os.path.exists(target_dir): os.makedirs(target_dir)
    
    annoy_idx.save(f"{target_dir}/products.ann")
    df_all[['parent_asin', 'main_category']].to_parquet(f"{target_dir}/id_map.parquet")
    
    print(f"✨ HOÀN TẤT! File đã nằm tại: {target_dir}/")
    print("👉 Bây giờ bạn có thể mở Streamlit và tận hưởng thành quả.")

if __name__ == "__main__":
    run_sampling_process()
