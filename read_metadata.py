import boto3
import os
from dotenv import load_dotenv
import pandas as pd
import io
import json

load_dotenv()
s3 = boto3.client('s3', endpoint_url=os.getenv('R2_ENDPOINT_URL'), 
                  aws_access_key_id=os.getenv('R2_ACCESS_KEY'),
                  aws_secret_access_key=os.getenv('R2_SECRET_KEY'))

bucket = os.getenv('BUCKET_NAME')

# Read metadata
print("📖 Reading metadata file:")
try:
    resp = s3.list_objects_v2(Bucket=bucket, Prefix='models/idf_model_v1/metadata/')
    for obj in resp['Contents']:
        key = obj['Key']
        if 'part-' in key:
            obj_data = s3.get_object(Bucket=bucket, Key=key)
            df_meta = pd.read_parquet(io.BytesIO(obj_data['Body'].read()))
            print(f"  Shape: {df_meta.shape}")
            print(f"  Columns: {df_meta.columns.tolist()}")
            print(f"\n  First row:\n{df_meta.iloc[0]}\n")
            break
except Exception as e:
    print(f"  Error: {e}")

# Read data  
print("📊 Reading data file:")
try:
    resp = s3.list_objects_v2(Bucket=bucket, Prefix='models/idf_model_v1/data/')
    for obj in resp['Contents']:
        key = obj['Key']
        if 'part-' in key and '.parquet' in key:
            obj_data = s3.get_object(Bucket=bucket, Key=key)
            df_data = pd.read_parquet(io.BytesIO(obj_data['Body'].read()))
            print(f"  Shape: {df_data.shape}")
            print(f"  Columns: {df_data.columns.tolist()}")
            print(f"\n  Content type (first idf): {type(df_data['idf'].iloc[0])}")
            print(f"  idf sample: {str(df_data['idf'].iloc[0])[:100]}")
            print(f"  docFreq sample: {str(df_data['docFreq'].iloc[0])[:100]}")
            
            # Try to parse as JSON
            try:
                if isinstance(df_data['idf'].iloc[0], str):
                    idf_obj = json.loads(df_data['idf'].iloc[0])
                    print(f"\n  IDF is JSON! Keys: {list(idf_obj.keys())[:10]}")
            except:
                pass
            break
except Exception as e:
    print(f"  Error: {e}")
