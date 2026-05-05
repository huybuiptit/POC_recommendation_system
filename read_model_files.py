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

print("📂 Contents of models/idf_model_v1/:")
resp = s3.list_objects_v2(Bucket=bucket, Prefix='models/idf_model_v1/', Delimiter='/')
if 'CommonPrefixes' in resp:
    for prefix in resp['CommonPrefixes']:
        print(f"  📁 {prefix['Prefix']}")

# Check data subfolder
print("\n📄 Files in models/idf_model_v1/data/:")
resp = s3.list_objects_v2(Bucket=bucket, Prefix='models/idf_model_v1/data/', MaxKeys=10)
if 'Contents' in resp:
    for obj in resp['Contents']:
        print(f"  - {obj['Key'].split('/')[-1]} ({obj['Size']} bytes)")

# Check metadata subfolder
print("\n📄 Files in models/idf_model_v1/metadata/:")
resp = s3.list_objects_v2(Bucket=bucket, Prefix='models/idf_model_v1/metadata/', MaxKeys=10)
if 'Contents' in resp:
    for obj in resp['Contents']:
        print(f"  - {obj['Key'].split('/')[-1]} ({obj['Size']} bytes)")

# Try reading the data file
print("\n\n🔍 Attempting to read data file:")
resp = s3.list_objects_v2(Bucket=bucket, Prefix='models/idf_model_v1/data/')
if 'Contents' in resp:
    for obj in resp['Contents']:
        key = obj['Key']
        if not key.endswith('/') and '_SUCCESS' not in key:
            try:
                print(f"Reading {key.split('/')[-1]}...")
                obj_data = s3.get_object(Bucket=bucket, Key=key)
                df = pd.read_parquet(io.BytesIO(obj_data['Body'].read()))
                print(f"  ✅ Shape: {df.shape}")
                print(f"  Columns: {df.columns.tolist()}")
                print(f"  Dtypes:\n{df.dtypes}\n")
                break
            except Exception as e:
                print(f"  ❌ Error: {e}")
