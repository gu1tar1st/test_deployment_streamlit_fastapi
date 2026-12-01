from scripts.pydantic_data_model import (
    NLPDataInput, NLPDataOutput,
    ImageDataInput, ImageDataOutput
)
from fastapi import FastAPI
import uvicorn
import torch
from transformers import pipeline, AutoImageProcessor, AutoTokenizer
import time
import os
from scripts import s3
from pathlib import Path

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

SENTIMENT_PATH = MODEL_DIR / "sentiment_analysis"
POSE_PATH = MODEL_DIR / "pose_classification"

# Download models BEFORE loading pipelines
os.makedirs(MODEL_DIR, exist_ok=True)

s3.download_model(
    str(SENTIMENT_PATH),
    "model/custom-tinybert-sentiment-analysis"
)

s3.download_model(
    str(POSE_PATH),
    "model/custom-ViT-human-pose-classification"
)

# Initialize models
device = -1  # CPU

model_checkpoint = 'google/vit-base-patch16-224'
image_processor = AutoImageProcessor.from_pretrained(model_checkpoint)
tokenizer = AutoTokenizer.from_pretrained(
    "huawei-noah/TinyBERT_General_4L_312D"
)

sentiment_model = pipeline(
    task='text-classification',
    model=SENTIMENT_PATH,
    device=device,
    tokenizer=tokenizer,
)

pose_model = pipeline(
    task='image-classification',
    model=POSE_PATH,
    device=device,
    image_processor=image_processor,
)

# Sentiment classification endpoint
@app.post("/api/v1/classify_sentiment")
def sentiment_classification(data: NLPDataInput) -> NLPDataOutput:
    start = time.time()
    output = sentiment_model(data.text)
    pred_time = time.time() - start

    labels = [x['label'] for x in output]
    scores = [x['score'] for x in output]

    return NLPDataOutput(
        model_name='TINYBERT_SENTIMENT_ANALYSIS',
        text=data.text,
        labels=labels,
        scores=scores,
        pred_time=pred_time,
    )


# Pose classification endpoint
@app.post("/api/v1/classify_pose")
def pose_classification(data: ImageDataInput) -> ImageDataOutput:
    labels = []
    scores = []
    urls = []

    start = time.time()

    for url in data.url:
        prediction = pose_model(str(url))
        best_prediction = max(prediction, key=lambda x: x['score'])

        labels.append(best_prediction['label'])
        scores.append(best_prediction['score'])
        urls.append(url)

    pred_time = time.time() - start

    return ImageDataOutput(
        model_name='Google-ViT-pose-classification',
        url=urls,
        labels=labels,
        scores=scores,
        pred_time=pred_time,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8502, reload=False)