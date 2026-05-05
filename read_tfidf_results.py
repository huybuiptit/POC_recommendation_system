import boto3
import os
from dotenv import load_dotenv
import pandas as pd
import io

load_dotenv()
s3 = boto3.client('s3', endpoint_url=os.getenv('R2_ENDPOINT_URL'), 
                  aws_access_key_id=os.getenv('R2_ACCESS_KEY'),
                  aws_secret_access_key=os.getenv('R2_SECRET_KEY'))

bucket = os.getenv('BUCKET_NAME')

# Read first TF-IDF result file
print("📖 Reading TF-IDF result file:")
try:
    key = 'output/tfidf_results_v1/part-00000-610a3862-38a4-43a0-9016-3030d114d02e-c000.snappy.parquet'
    obj = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_parquet(io.BytesIO(obj['Body'].read()))
    
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"\n  Dtypes:\n{df.dtypes}\n")
    print(f"  First row:")
    for col in df.columns:
        val = df[col].iloc[0]
        if isinstance(val, dict):
            print(f"    {col}: [dict with size={val.get('size')}, types={val.get('type')}]")
        else:
            val_str = str(val)[:100]
            print(f"    {col}: {val_str}")
            
except Exception as e:
    print(f"  Error: {e}")
    import traceback
    traceback.print_exc()
