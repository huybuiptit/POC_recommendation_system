import boto3
import os
from dotenv import load_dotenv

load_dotenv()
s3 = boto3.client('s3', endpoint_url=os.getenv('R2_ENDPOINT_URL'), 
                  aws_access_key_id=os.getenv('R2_ACCESS_KEY'),
                  aws_secret_access_key=os.getenv('R2_SECRET_KEY'))

bucket = os.getenv('BUCKET_NAME')

print("🔍 Listing all top-level prefixes in bucket:")
resp = s3.list_objects_v2(Bucket=bucket, Delimiter='/')
if 'CommonPrefixes' in resp:
    for prefix in resp['CommonPrefixes']:
        print(f"  📁 {prefix['Prefix']}")

print("\n🔍 Looking for 'output' or 'models' prefixes:")
# List under amazon-reviews-test
for search_prefix in ['amazon-reviews-test/', 'output/', 'models/']:
    print(f"\n  Under '{search_prefix}':")
    try:
        resp = s3.list_objects_v2(Bucket=bucket, Prefix=search_prefix, Delimiter='/', MaxKeys=20)
        if 'CommonPrefixes' in resp:
            for prefix in resp['CommonPrefixes']:
                print(f"    - {prefix['Prefix']}")
        if 'Contents' in resp:
            for obj in resp['Contents'][:3]:
                print(f"    - {obj['Key']}")
    except Exception as e:
        print(f"    Error: {e}")
