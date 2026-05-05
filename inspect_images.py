import os
import io
import boto3
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
s3 = boto3.client(
    's3',
    endpoint_url=os.getenv('R2_ENDPOINT_URL'),
    aws_access_key_id=os.getenv('R2_ACCESS_KEY'),
    aws_secret_access_key=os.getenv('R2_SECRET_KEY')
)
bucket = os.getenv('BUCKET_NAME')

prefix = 'parquet-data/meta/Books/'
resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=50)
keys = [obj['Key'] for obj in resp.get('Contents', []) if obj['Key'].endswith('.parquet')]
print('Found metadata files:', keys[:5])
if not keys:
    raise SystemExit('no metadata parquet files found')

key = keys[0]
print('Reading', key)
obj = s3.get_object(Bucket=bucket, Key=key)
df = pd.read_parquet(io.BytesIO(obj['Body'].read()))
print('Shape', df.shape)
print(df.columns.tolist())

for i, row in df.head(10).iterrows():
    print('--- row', i)
    print('asin', row.get('parent_asin'))
    images = row.get('images')
    print('images type', type(images))
    if isinstance(images, list):
        print('images len', len(images))
        if len(images) > 0:
            print('first image type', type(images[0]), 'value', images[0])
    else:
        print('images raw', repr(images))
    print('title', row.get('title'))
    print('price', row.get('price'))
    print()

print('Image types in first 50 rows:')
for images in df.head(50)['images']:
    print(type(images), len(images) if isinstance(images, (list, tuple)) else 'N/A')
