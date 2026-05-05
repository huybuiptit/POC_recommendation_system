import boto3
import os
from dotenv import load_dotenv
import pandas as pd

load_dotenv()
s3 = boto3.client('s3', endpoint_url=os.getenv('R2_ENDPOINT_URL'), 
                  aws_access_key_id=os.getenv('R2_ACCESS_KEY'),
                  aws_secret_access_key=os.getenv('R2_SECRET_KEY'))

bucket = os.getenv('BUCKET_NAME')

# List what's in output folder
print("📂 Contents of output/ folder:")
resp = s3.list_objects_v2(Bucket=bucket, Prefix='output/', Delimiter='/')
if 'CommonPrefixes' in resp:
    for prefix in resp['CommonPrefixes']:
        print(f"  📁 {prefix['Prefix']}")

# List what's in output/tfidf_results_v1/
print("\n📂 Contents of output/tfidf_results_v1/:")
resp = s3.list_objects_v2(Bucket=bucket, Prefix='output/tfidf_results_v1/', Delimiter='/')
if 'CommonPrefixes' in resp:
    for prefix in resp['CommonPrefixes']:
        print(f"  📁 {prefix['Prefix']}")

# List files in output/tfidf_results_v1/ root
print("\n📄 Files in output/tfidf_results_v1/ root:")
resp = s3.list_objects_v2(Bucket=bucket, Prefix='output/tfidf_results_v1/', MaxKeys=20)
if 'Contents' in resp:
    file_count = 0
    for obj in resp['Contents']:
        key = obj['Key']
        if not key.endswith('/'):
            print(f"  - {key.split('/')[-1] if '/' in key else key} ({obj['Size']} bytes)")
            file_count += 1
            if file_count > 5:
                print(f"  ... and more files")
                break
