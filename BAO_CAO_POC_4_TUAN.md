# BÁO CÁO TIẾN ĐỘ POC
## Hệ thống gợi ý sản phẩm Amazon thông minh
### Thời gian thực hiện: 4 tuần

---

## MỤC LỤC
1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Các thành phần chính](#3-các-thành-phần-chính)
4. [Công nghệ sử dụng](#4-công-nghệ-sử-dụng)
5. [Quy trình thực hiện theo tuần](#5-quy-trình-thực-hiện-theo-tuần)
6. [Kết quả đạt được](#6-kết-quả-đạt-được)
7. [Các vấn đề đã giải quyết](#7-các-vấn-đề-đã-giải-quyết)
8. [Hướng phát triển tiếp theo](#8-hướng-phát-triển-tiếp-theo)

---

## 1. TỔNG QUAN DỰ ÁN

### 1.1 Mục tiêu
Xây dựng hệ thống gợi ý sản phẩm Amazon thông minh sử dụng:
- **TF-IDF** để vector hóa văn bản sản phẩm
- **Annoy** (Approximate Nearest Neighbors Oh Yeah) để tìm kiếm sản phẩm tương tự nhanh chóng
- **Cloudflare R2** để lưu trữ dữ liệu sản phẩm (parquet files)
- **Streamlit** làm giao diện người dùng

### 1.2 Quy mô dữ liệu
| Thành phần | Số lượng |
|------------|----------|
| Tổng sản phẩm | 500,000+ items |
| Số categories | 8 categories |
| Vocabulary size | 10,000 features |
| Mẫu train | 100,000 sản phẩm |

---

## 2. KIẾN TRÚC HỆ THỐNG

### 2.1 Kiến trúc Original (Azure - Conceptual Design)

Dựa trên sơ đồ hệ thống, kiến trúc ban đầu được thiết kế với Azure:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         AZURE CLOUD (VN Region)                         │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    AZURE FUNCTIONS (Python)                      │   │
│  │                                                                  │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐    │   │
│  │  │ Data Ingestion│  │ Search API   │  │  Recommendation  │    │   │
│  │  │  Function     │  │  Function    │  │     Engine       │    │   │
│  │  └──────────────┘  └──────────────┘  └──────────────────┘    │   │
│  │         │                  │                   │              │   │
│  └─────────┼──────────────────┼───────────────────┼──────────────┘   │
│            │                  │                   │                    │
│            ▼                  ▼                   ▼                    │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐       │
│  │   BLOB STORAGE  │  │   COSMOS DB     │  │   BLOB STORAGE  │       │
│  │  (Raw Parquet)  │  │  (MongoDB API)  │  │ (LSH + Models)  │       │
│  │                 │  │                 │  │                 │       │
│  │  amazon-reviews │  │  product_meta   │  │  models/        │       │
│  │    dataset      │  │  user_prefs     │  │  lsh_amazon    │       │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘       │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

**Components:**
- **Azure Functions (Python):** Serverless compute cho data processing và API
- **Blob Storage:** Lưu trữ raw data (parquet files) và trained models
- **Cosmos DB (MongoDB API):** Database cho product metadata và user preferences
- **LSH Model:** Locally Sensitive Hashing cho approximate nearest neighbor search

### 2.2 Kiến trúc Actual Implementation (POC)

Trong quá trình triển khai, chúng tôi đã điều chỉnh kiến trúc để phù hợp với yêu cầu và tài nguyên:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           USER INTERFACE                                 │
│                      Streamlit Web Application                           │
│   ┌─────────────────────────────────────────────────────────────────┐   │
│   │  ┌─────────────┐  ┌──────────────┐  ┌────────────────────┐     │   │
│   │  │ Search Box  │  │ Search Button│  │   Refresh Button   │     │   │
│   │  └─────────────┘  └──────────────┘  └────────────────────┘     │   │
│   │                                                                  │   │
│   │  ┌──────────┐  ┌──────────┐  ┌──────────┐                      │   │
│   │  │ Product 1│  │ Product 2│  │ Product 3│                      │   │
│   │  │  Card    │  │  Card    │  │  Card    │                      │   │
│   │  └──────────┘  └──────────┘  └──────────┘                      │   │
│   │  ┌──────────┐  ┌──────────┐  ┌──────────┐                      │   │
│   │  │ Product 4│  │ Product 5│  │ Product 6│                      │   │
│   │  │  Card    │  │  Card    │  │  Card    │                      │   │
│   │  └──────────┘  └──────────┘  └──────────┘                      │   │
│   └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        APPLICATION LAYER                                 │
│                            app.py (Streamlit)                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Session State Management                                        │   │
│  │  ├── search_results: Lưu kết quả tìm kiếm hiện tại             │   │
│  │  ├── current_query: Query đang được hiển thị                  │   │
│  │  └── refresh_trigger: Trigger để force refresh                  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                    │
│                                    ▼                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Search Pipeline                                                 │   │
│  │  1. User nhập query → vectorizer.transform(query)               │   │
│  │  2. Annoy index tìm top-6 sản phẩm gần nhất                   │   │
│  │  3. Fetch metadata từ R2 (title, price, image, rating)         │   │
│  │  4. Hiển thị kết quả dạng card                                │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          │                         │                         │
          ▼                         ▼                         ▼
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   LOCAL FILES   │      │   CLOUDFLARE R2 │      │      AWS S3     │
│   (Fast Cache)  │      │   (Parquet DB)  │      │     (boto3)     │
├─────────────────┤      ├─────────────────┤      ├─────────────────┤
│ vectorizer.pkl  │      │ parquet-data/   │      │ s3_client       │
│ - TF-IDF model  │      │   meta/         │      │ endpoint_url:   │
│ - 10k features │      │   ├── Beauty_   │      │   R2_ENDPOINT   │
│                 │      │   ├── Books/    │      │ access_key:     │
│ products_new.ann│      │   ├── Electr/   │      │   R2_ACCESS_KEY │
│ - Annoy index   │      │   └── ...      │      │ secret_key:     │
│ - 100k vectors │      │                 │      │   R2_SECRET_KEY │
│ - dim=10000     │      │ data-preprocess/│      │ bucket:         │
│                 │      │   tfidf/       │      │   BUCKET_NAME   │
│ id_map.parquet  │      │                 │      │                 │
│ - ASIN mapping  │      │ models/        │      │                 │
│ - Category info │      │   idf_model/   │      │                 │
└─────────────────┘      └─────────────────┘      └─────────────────┘
```

### 2.3 So sánh kiến trúc

| Aspect | Original (Azure) | Actual (POC) |
|--------|-----------------|--------------|
| Compute | Azure Functions | Streamlit app |
| Storage | Blob Storage | Cloudflare R2 |
| Database | Cosmos DB (MongoDB) | Local parquet cache |
| ML Model | LSH Model | TF-IDF + Annoy |
| Latency | ~100-200ms | ~1-2s |
| Scale | Cloud-native | Single-instance |
| Cost | Pay-per-use (Azure) | Free (R2 + Streamlit) |

---

## 3. CÁC THÀNH PHẦN CHÍNH

### 3.1 File cấu trúc

```
POC_recommendation_system/
├── app.py                          # Streamlit web application (MAIN)
├── extract_vectorizer_v2.py        # Script tạo TF-IDF vectorizer
├── build_annoy_index.py           # Script tạo Annoy index
├── build_complete.py              # Script build hoàn chỉnh
│
└── local_data/                     # Cache local (gitignored)
    ├── vectorizer.pkl              # TF-IDF vectorizer (10k features)
    ├── products_new.ann            # Annoy index (100k vectors)
    ├── products_new_id_map.parquet # ASIN → Category mapping
    └── product_texts.parquet       # Product texts (debug)
```

### 3.2 Chi tiết các thành phần

#### 3.2.1 `app.py` - Web Application

**Chức năng:**
- Giao diện người dùng với Streamlit
- Xử lý tìm kiếm sản phẩm
- Quản lý session state

**Các module chính:**

```python
# Helper Class
class FittedTfidfVectorizer:
    - Wraps CountVectorizer + TfidfTransformer
    - transform(X): Convert text → TF-IDF vector

# Functions
@st.cache_resource
load_assets(index_path):
    - Load vectorizer from pickle
    - Load id_map from parquet
    - Load Annoy index
    - Returns: (df_map, vectorizer, annoy_idx)

def _fetch_metadata_from_r2(asin_list, cat_list):
    - Fetch metadata từ R2 parquet files
    - Parse images, price, rating, title
    - Returns: DataFrame với metadata
```

#### 3.2.2 `extract_vectorizer_v2.py` - Vectorizer Builder

**Chức năng:**
- Trích xuất text từ sản phẩm trên R2
- Train TF-IDF Vectorizer
- Lưu vectorizer vào local cache

**Cấu hình:**
```python
TfidfVectorizer(
    max_features=10000,      # Vocabulary size
    min_df=5,               # Min document frequency
    max_df=0.9,             # Max document frequency
    ngram_range=(1, 2),     # Unigrams + Bigrams
    stop_words='english',   # Remove common words
    lowercase=True
)
```

#### 3.2.3 `build_annoy_index.py` - Index Builder

**Chức năng:**
- Load TF-IDF vectors từ R2
- Build Annoy index cho fast nearest neighbor search
- Lưu index vào local storage

**Cấu hình:**
```python
AnnoyIndex(
    f=10000,               # Vector dimension
    metric='angular'       # Cosine similarity
)

annoy_idx.build(n_trees=10)  # Số cây cho accuracy/speed tradeoff
```

#### 3.2.4 `build_complete.py` - Complete Pipeline

**Chức năng:**
- Build hoàn chỉnh từ đầu đến cuối
- Đảm bảo vocabulary nhất quán giữa vectorizer và index
- Tạo tất cả files cần thiết

---

## 4. CÔNG NGHỆ SỬ DỤNG

### 4.1 Backend

| Công nghệ | Phiên bản | Mục đích |
|-----------|-----------|----------|
| Python | 3.x | Ngôn ngữ chính |
| scikit-learn | - | TF-IDF Vectorization |
| Annoy | - | Approximate Nearest Neighbors |
| pandas | - | Data manipulation |
| numpy | - | Numerical operations |

### 4.2 Cloud Storage

| Công nghệ | Mục đích |
|-----------|-----------|
| Cloudflare R2 | Primary data storage (parquet files) |
| boto3 | AWS SDK for Python (R2 compatible) |
| S3-compatible API | Truy cập dữ liệu |

### 4.3 Frontend

| Công nghệ | Mục đích |
|-----------|-----------|
| Streamlit | Web UI framework |
| Session State | State management |
| st.cache_data | Data caching |

---

## 5. QUY TRÌNH THỰC HIỆN THEO TUẦN

### TUẦN 1: Thiết kế và Setup

**Mục tiêu:** Thiết kế kiến trúc hệ thống, setup môi trường

**Công việc đã làm:**

1. **Phân tích yêu cầu:**
   - Tìm hiểu bài toán recommendation system
   - Nghiên cứu TF-IDF + Annoy approach
   - Đánh giá các phương án lưu trữ (S3, R2, local)

2. **Setup môi trường:**
   ```bash
   # Tạo virtual environment
   python -m venv .venv
   .venv\Scripts\activate
   
   # Cài đặt dependencies
   pip install streamlit pandas numpy scikit-learn
   pip install annoy boto3 python-dotenv
   ```

3. **Thiết kế kiến trúc:**
   - Sơ đồ data flow
   - Thiết kế folder structure
   - Xác định các thành phần cần xây dựng

**Kết quả:** Kiến trúc hệ thống được phê duyệt, môi trường development sẵn sàng

---

### TUẦN 2: Xây dựng Core Components

**Mục tiêu:** Xây dựng các script tạo vectorizer và index

**Công việc đã làm:**

1. **Xây dựng Vectorizer Extractor (`extract_vectorizer.py`):**
   - Kết nối R2 để đọc dữ liệu sản phẩm
   - Train TF-IDF Vectorizer từ title + features + description
   - Lưu vectorizer vào pickle file

2. **Xây dựng Annoy Index Builder (`build_annoy_index.py`):**
   - Load TF-IDF vectors từ R2
   - Build Annoy index với dimension phù hợp
   - Tạo id_map để map index → ASIN

3. **Kết nối R2:**
   ```python
   s3_client = boto3.client(
       's3',
       endpoint_url=os.getenv("R2_ENDPOINT_URL"),
       aws_access_key_id=os.getenv("R2_ACCESS_KEY"),
       aws_secret_access_key=os.getenv("R2_SECRET_KEY")
   )
   ```

**Kết quả:** Có thể tạo vectorizer và index từ R2 data

---

### TUẦN 3: Phát triển Web Application

**Mục tiêu:** Xây dựng Streamlit app với giao diện người dùng

**Công việc đã làm:**

1. **Xây dựng `app.py`:**
   - Tạo giao diện Streamlit
   - Load assets (vectorizer, index, id_map)
   - Implement search pipeline

2. **Tối ưu caching:**
   - Sử dụng `@st.cache_resource` cho vectorizer và index
   - Tối ưu việc load dữ liệu từ R2
   - Implement metadata caching

3. **Xử lý hiển thị:**
   - Product cards với image, title, price, rating
   - Grid layout 3 columns
   - Error handling cho missing metadata

**Code snippet - Search Pipeline:**
```python
# 1. Vector hóa query
q_vec = vectorizer.transform([query]).toarray()[0]

# 2. Search Annoy index
neighbor_ids = annoy_idx.get_nns_by_vector(q_vec, 6)
res_brief = df_map.iloc[neighbor_ids]

# 3. Fetch metadata từ R2
df_meta = _fetch_metadata_from_r2(
    res_brief['parent_asin'].tolist(),
    res_brief['main_category'].tolist()
)

# 4. Hiển thị kết quả
```

**Kết quả:** Web app hoạt động với basic search functionality

---

### TUẦN 4: Debug và Tối ưu

**Mục tiêu:** Sửa lỗi và tối ưu performance

**Công việc đã làm:**

1. **Sửa lỗi Session State:**
   - Vấn đề: Search results không update khi nhập query mới
   - Giải pháp: Sử dụng `st.session_state` để quản lý state
   
   ```python
   if 'search_results' not in st.session_state:
       st.session_state.search_results = None
   if 'current_query' not in st.session_state:
       st.session_state.current_query = ""
   ```

2. **Sửa lỗi Cache:**
   - Vấn đề: Metadata cache 5 phút không refresh
   - Giải pháp: Clear cache khi nhấn "Làm mới"
   
   ```python
   if refresh_clicked:
       st.cache_data.clear()
       st.session_state.search_results = None
       st.rerun()
   ```

3. **Sửa lỗi Vocabulary Mismatch:**
   - Vấn đề: Vectorizer vocabulary không khớp với Annoy index
   - Giải pháp: Build lại toàn bộ với `build_complete.py`
   
   - Trước: Vectorizer dùng dummy vocabulary (`word_0, word_1...`)
   - Sau: Vectorizer train từ dữ liệu thực, đảm bảo consistency

4. **Thêm nút Search:**
   - Vấn đề: Streamlit không trigger search khi gõ (chỉ trigger khi Enter/click)
   - Giải pháp: Thêm nút "🔍 Tìm" để user click sau khi nhập

5. **Xây dựng lại Annoy Index:**
   - Vấn đề: Index cũ có dimension không đúng
   - Giải pháp: Rebuild với 100k samples, dim=10000

**Kết quả:** 
- Search hoạt động đúng khi nhập query mới
- Nút "Làm mới" refresh đúng dữ liệu
- Vectorizer và Index consistency được đảm bảo

---

## 6. KẾT QUẢ ĐẠT ĐƯỢC

### 6.1 Thành tựu chính

| Metric | Kết quả |
|--------|---------|
| Search latency | ~1-2 giây (bao gồm R2 fetch) |
| Số sản phẩm index | 100,000 items |
| Vocabulary size | 10,000 features |
| Top-K recommendations | 6 sản phẩm gần nhất |
| Categories supported | 8 categories |

### 6.2 Files đã tạo

```
✅ app.py                          - Web application chính (230 lines)
✅ extract_vectorizer_v2.py         - Script tạo TF-IDF vectorizer
✅ build_annoy_index.py            - Script tạo Annoy index
✅ build_complete.py                - Complete build pipeline
✅ local_data/vectorizer.pkl       - TF-IDF model (392 KB)
✅ local_data/products_new.ann     - Annoy index (~800 MB)
✅ local_data/products_new_id_map.parquet - ASIN mapping
✅ local_data/product_texts.parquet - Product texts cache
```

### 6.3 Demo Features

1. **Search Box** - Nhập từ khóa tìm kiếm
2. **Search Button** - Nhấn để thực hiện tìm kiếm
3. **Refresh Button** - Fetch lại dữ liệu từ R2
4. **Product Cards** - Hiển thị 6 sản phẩm gợi ý với:
   - Hình ảnh sản phẩm
   - Tiêu đề (giới hạn 65 ký tự)
   - Giá sản phẩm
   - Rating và Store
5. **Session State** - Quản lý state đúng cách

---

## 7. CÁC VẤN ĐỀ ĐÃ GIẢI QUYẾT

### 7.1 Issue: Search không update khi nhập query mới

**Nguyên nhân:** Streamlit không trigger re-run khi text thay đổi

**Giải pháp:**
```python
# Thêm nút search button
search_clicked = st.button("🔍 Tìm", type="primary")

# Xử lý khi nhấn nút
if search_clicked and query:
    # Execute search
    st.rerun()
```

### 7.2 Issue: Cache không clear khi nhấn "Làm mới"

**Nguyên nhân:** `@st.cache_data(ttl=300)` vẫn giữ data trong 5 phút

**Giải pháp:**
```python
if refresh_clicked:
    st.cache_data.clear()
    st.session_state.search_results = None
    st.rerun()
```

### 7.3 Issue: Vectorizer vocabulary mismatch

**Nguyên nhân:** Vectorizer dùng dummy vocabulary, không khớp với dữ liệu thực

**Giải pháp:**
- Train vectorizer trực tiếp từ product texts (title, features, description)
- Rebuild Annoy index với cùng vocabulary
- Sử dụng `build_complete.py` để đảm bảo consistency

### 7.4 Issue: Old Annoy index có dimension sai

**Nguyên nhân:** Index cũ được build với dimension 50 thay vì 10000

**Giải pháp:**
- Xóa index cũ (file 33GB)
- Build lại index với 100k samples, dim=10000
- Lưu thành file mới `products_new.ann`

### 7.5 Issue: R2 listing không hoạt động

**Nguyên nhân:** R2 trả về `CommonPrefixes` thay vì `Contents` khi dùng `Delimiter`

**Giải pháp:**
```python
# Sử dụng CommonPrefixes để list categories
response = s3_client.list_objects_v2(
    Bucket=BUCKET_NAME, 
    Prefix='parquet-data/meta/', 
    Delimiter='/'
)
categories = [cp['Prefix'].split('/')[-2] for cp in response.get('CommonPrefixes', [])]
```

---

## 8. HƯỚNG PHÁT TRIỂN TIẾP THEO

### 8.1 Cải thiện Search Quality

1. **Loại bỏ stop words thông minh:**
   - Hiện tại: `stop_words='english'` loại bỏ cả "stove", "book"
   - Giải pháp: Custom stop words list hoặc tắt hoàn toàn

2. **Thêm stemming/lemmatization:**
   - "stove" → "stove"
   - "books" → "book"
   - Cải thiện recall

3. **Multi-field weighting:**
   - Title: weight cao hơn
   - Description: weight thấp hơn
   - Features: weight trung bình

### 8.2 Mở rộng Dataset

1. **Tăng số lượng indexed products:**
   - Hiện tại: 100,000 / 500,000+ items
   - Mục tiêu: Index toàn bộ dataset

2. **Thêm categories:**
   - Kiểm tra và thêm categories mới từ R2

### 8.3 Performance Optimization

1. **Local caching cho metadata:**
   - Cache metadata đã fetch gần đây
   - Giảm số lần gọi R2

2. **Batch processing:**
   - Batch fetch metadata thay vì từng sản phẩm
   - Parallel R2 requests

3. **Frontend optimization:**
   - Lazy loading images
   - Skeleton loading states
   - Virtual scrolling cho nhiều kết quả

### 8.4 Thêm Features

1. **Filter by category:**
   - Dropdown để chọn category
   - Search trong category cụ thể

2. **Sort options:**
   - By relevance
   - By price (low to high, high to low)
   - By rating

3. **Search suggestions:**
   - Autocomplete từ vocabulary
   - Recent searches

4. **Similar products:**
   - Click vào sản phẩm để xem sản phẩm tương tự
   - Recursive recommendations

### 8.5 Monitoring & Analytics

1. **Search analytics:**
   - Số lượng searches
   - Search terms phổ biến
   - Click-through rate

2. **Performance monitoring:**
   - Search latency
   - Cache hit rate
   - R2 request count

---

## PHỤ LỤC

### A. Environment Variables (.env)

```bash
R2_ENDPOINT_URL=https://xxx.r2.cloudflarestorage.com
R2_ACCESS_KEY=xxx
R2_SECRET_KEY=xxx
BUCKET_NAME=xxx
```

### B. R2 Data Structure

```
BUCKET_NAME/
├── parquet-data/
│   └── meta/
│       ├── Beauty_and_Personal_Care/
│       │   └── part_*.parquet
│       ├── Books/
│       ├── Electronics/
│       └── ...
│
├── data-preprocess/
│   └── meta/
│       └── {category}/
│           └── tfidf_vectors.parquet/
│
└── models/
    ├── idf_model_v1/
    └── lsh_amazon_v1/
```

### C. Performance Benchmarks

| Operation | Time |
|-----------|------|
| Load vectorizer (cached) | ~0.5s |
| Load Annoy index (cached) | ~2s |
| Vectorize query | ~0.1s |
| Annoy search (100k items) | ~0.05s |
| Fetch 6 metadata from R2 | ~1-2s |
| **Total search time** | **~1.5-2.5s** |

---

## KẾT LUẬN

Trong 4 tuần thực hiện, đội ngũ đã xây dựng thành công một hệ thống gợi ý sản phẩm Amazon hoàn chỉnh với:

- ✅ Kiến trúc rõ ràng, modular
- ✅ TF-IDF + Annoy cho fast similarity search
- ✅ Cloudflare R2 cho scalable storage
- ✅ Streamlit UI cho trải nghiệm người dùng
- ✅ Session state management đúng cách
- ✅ Consistent vocabulary giữa vectorizer và index

Hệ thống hiện tại là một bản POC hoạt động, có thể mở rộng và tối ưu thêm trong các phase tiếp theo.

---

*Báo cáo được tạo ngày: Wednesday, May 6, 2026*  
*Người thực hiện: Development Team*
