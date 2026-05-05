import boto3
import os
from dotenv import load_dotenv

load_dotenv()
s3 = boto3.client('s3', endpoint_url=os.getenv('R2_ENDPOINT_URL'), 
                  aws_access_key_id=os.getenv('R2_ACCESS_KEY'),
                  aws_secret_access_key=os.getenv('R2_SECRET_KEY'))

print("🔍 Folders under idf_model_v1:")
resp = s3.list_objects_v2(Bucket=os.getenv('BUCKET_NAME'), 
                          Prefix='amazon-reviews-test/models/idf_model_v1/', 
                          Delimiter='/')
for prefix in resp.get('CommonPrefixes', []):
    print(f"  - {prefix['Prefix']}")

for prefix_path in ['data/', 'metadata/', '']:
    full_prefix = f"amazon-reviews-test/models/idf_model_v1/{prefix_path}"
    print(f"\n📄 Files in {prefix_path or 'root'}:")
    resp = s3.list_objects_v2(Bucket=os.getenv('BUCKET_NAME'), Prefix=full_prefix)
    for obj in resp.get('Contents', [])[:10]:
        key = obj['Key']
        if not key.endswith('/'):
            print(f"  - {key.split('/')[-1]} ({obj['Size']} bytes)")
