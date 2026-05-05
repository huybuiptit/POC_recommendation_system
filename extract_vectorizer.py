"""
Script để extract TF-IDF vectorizer từ IDF model và lưu dưới dạng pickle
"""
import pandas as pd
import pickle
import os
import io
import boto3
import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

load_dotenv()

s3_client = boto3.client(
    's3',
    endpoint_url=os.getenv("R2_ENDPOINT_URL"),
    aws_access_key_id=os.getenv("R2_ACCESS_KEY"),
    aws_secret_access_key=os.getenv("R2_SECRET_KEY")
)
BUCKET_NAME = os.getenv("BUCKET_NAME")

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

def extract_vectorizer():
    """
    Tạo vectorizer từ IDF model data
    """
    print("🔍 Đang trích xuất vectorizer từ model IDF...")
    
    try:
        # Đọc IDF model data
        print("  📖 Đang tải IDF model data...")
        key = 'models/idf_model_v1/data/part-00000-e9c72000-7c0c-4c99-a006-6af180eb154c-c000.snappy.parquet'
        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key=key)
        df_idf = pd.read_parquet(io.BytesIO(obj['Body'].read()))
        
        print(f"  ✅ Loaded IDF model, Shape: {df_idf.shape}")
        
        # Trích xuất thông tin từ IDF sparse vector
        idf_sparse = df_idf['idf'].iloc[0]
        docfreq_array = df_idf['docFreq'].iloc[0]
        num_docs = df_idf['numDocs'].iloc[0]
        
        print(f"  📊 IDF sparse vector size: {idf_sparse.get('size')}")
        print(f"  📊 Num docs: {num_docs}")
        print(f"  📊 DocFreq shape: {docfreq_array.shape}")
        
        # Tạo vectorizer giả với vocabulary size từ IDF model
        # vocab_size từ docFreq array shape
        vocab_size = len(docfreq_array)
        
        print(f"  📊 Inferred vocab size from docFreq: {vocab_size}")
        
        # Tạo vocabulary giả (word_0, word_1, ..., nếu không có mapping từ S3)
        vocab = {f'word_{i}': i for i in range(vocab_size)}
        
        # Approach 1: Create CountVectorizer then TfidfTransformer separately
        print(f"  🛠️  Tạo Count vectorizer với {vocab_size} features...")
        count_vec = CountVectorizer(vocabulary=vocab)
        
        # Fit with dummy single document to ensure proper initialization
        dummy_texts = ["word_0 word_1 word_2"]
        count_vec.fit(dummy_texts)
        
        # Create TfidfTransformer and fit it
        print(f"  📚 Creating TF-IDF transformer...")
        tfidf_transformer = TfidfTransformer(use_idf=True, smooth_idf=False, norm='l2')
        
        # Create a simple TF matrix from dummy text
        tf_matrix = count_vec.transform(dummy_texts)
        tfidf_transformer.fit(tf_matrix)
        
        # Now set the custom IDF weights
        idf_values = np.ones(vocab_size)  # Default to 1
        
        # Trích xuất IDF values từ sparse vector
        idf_sparse_indices = idf_sparse.get('indices')
        idf_sparse_values = idf_sparse.get('values')
        
        if idf_sparse_indices is not None and idf_sparse_values is not None:
            print(f"  📍 Setting {len(idf_sparse_indices)} IDF values from model...")
            for idx, val in zip(idf_sparse_indices, idf_sparse_values):
                if idx < vocab_size:
                    idf_values[idx] = val
        
        # Override IDF in transformer
        tfidf_transformer.idf_ = idf_values
        
        # Create wrapper using the module-level class
        vec = FittedTfidfVectorizer(count_vec, tfidf_transformer)
        
        # Lưu vectorizer
        os.makedirs("local_data", exist_ok=True)
        local_path = "local_data/vectorizer.pkl"
        with open(local_path, 'wb') as f:
            pickle.dump(vec, f)
        
        print(f"💾 Vectorizer đã lưu tại: {local_path}")
        print(f"✅ Vectorizer có {len(vec.get_feature_names_out())} features")
        return True
            
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = extract_vectorizer()
    if success:
        print("\n✨ Done! Bây giờ bạn có thể chạy Streamlit app.")
    else:
        print("\n❌ Không thể tạo vectorizer. Vui lòng kiểm tra S3 credentials.")
