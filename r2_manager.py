import boto3
import os
from dotenv import load_dotenv

load_dotenv() # Load key từ file .env

def get_r2_client():
    return boto3.client(
        's3',
        endpoint_url=os.getenv("R2_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("R2_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("R2_SECRET_KEY")
    )

def download_file_from_r2(object_name, local_path):
    s3 = get_r2_client()
    bucket = os.getenv("BUCKET_NAME")
    s3.download_file(bucket, object_name, local_path)