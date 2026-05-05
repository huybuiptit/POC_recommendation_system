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

# Try to read the metadata part file
try:
    print("📥 Trying to read: amazon-reviews-test/models/idf_model_v1/metadata/part-00000")
    obj = s3.get_object(Bucket=bucket, Key='amazon-reviews-test/models/idf_model_v1/metadata/part-00000')
    df = pd.read_parquet(io.BytesIO(obj['Body'].read()))
    print(f"✅ Success! Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nFirst few rows:\n{df.head()}")
except Exception as e:
    print(f"❌ Error: {e}")

# Try data folder
try:
    print("\n\n📥 Trying to list data folder:")
    resp = s3.list_objects_v2(Bucket=bucket, Prefix='amazon-reviews-test/models/idf_model_v1/data/')
    if 'Contents' in resp:
        for obj in resp['Contents']:
            print(f"  Found: {obj['Key']}")
    else:
        print("  No contents found")
except Exception as e:
    print(f"❌ Error: {e}")
