
import boto3
from pathlib import Path
import os

bucket_name = 'vdnk-mlops-test-bucket'
root_dir = '10_11-ML_Model_Serving_Over_REST_API_for_Production/practice/ml_model_rest_API_production'
local_path1 = os.path.join(root_dir, 'model/sentiment_analysis')
local_path2 = os.path.join(root_dir, 'model/pose_classification')

prefix1 = 'model/custom-tinybert-sentiment-analysis'
prefix2 = 'model/custom-ViT-human-pose-classification'

s3_client = boto3.client('s3')


def download_model(local_path: str, prefix: str):
    local_dir = Path(local_path)
    local_dir.mkdir(parents=True, exist_ok=True)

    paginator = s3_client.get_paginator('list_objects_v2')

    downloaded = 0

    print(f"\nDownloading: {prefix}")

    for result in paginator.paginate(
        Bucket=bucket_name,
        Prefix=prefix.rstrip('/') + '/'
    ):
        for obj in result.get('Contents', []):
            s3_key = obj['Key']

            # Get the relative path inside the S3 prefix
            relative_path = s3_key[len(prefix.rstrip('/')) + 1:]

            if not relative_path:
                continue

            local_file = local_dir / relative_path
            local_file.parent.mkdir(parents=True, exist_ok=True)

            s3_client.download_file(
                bucket_name,
                s3_key,
                str(local_file)
            )

            print(f"Downloaded: {s3_key} -> {local_file}")
            downloaded += 1

    print(f"Total downloaded: {downloaded} files")


# download_model(local_path1, prefix1)
# download_model(local_path2, prefix2)

# print("\nCurrent working directory:", os.getcwd())

# function to upload image object (not local file) to S3 to ease data load for image tasks
def upload_imgobj_2S3(fileobj, prefix: str = "images", obj_name=None):
    if obj_name is None:
        obj_name = os.path.basename(fileobj)

    obj_name = f"{prefix}/{obj_name}"

    s3_client.upload_fileobj(
        fileobj,
        bucket_name,
        obj_name,
    )

    response = s3_client.generate_presigned_url(
        'get_object',
        Params={
            "Bucket": bucket_name,
            "Key": obj_name,
        },
        ExpiresIn=600, # URL expires in 10 mins
    ) # generate a temporary url that grants users access to the object stored in S3,
    # the url will expire after some set time

    return response

def upload_img_2S3(file_name: str, prefix: str = "images", obj_name=None):
    if obj_name is None:
        obj_name = os.path.basename(file_name)

    obj_name = f"{prefix}/{obj_name}"

    s3_client.upload_file(
        file_name,
        bucket_name,
        obj_name,
    )

    response = s3_client.generate_presigned_url(
        'get_object',
        Params={
            "Bucket": bucket_name,
            "Key": obj_name,
        },
        ExpiresIn=600, # URL expires in 10 mins
    ) # generate a temporary url that grants users access to the object stored in S3,
    # the url will expire after some set time

    return response