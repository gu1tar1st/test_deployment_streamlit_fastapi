# Since 'scripts' module already have __init__.py, we can import it as module
from scripts.pydantic_data_model import NLPDataInput, NLPDataOutput
from scripts.pydantic_data_model import ImageDataInput, ImageDataOutput
from fastapi import FastAPI, Request
import uvicorn
import torch
from transformers import pipeline, AutoImageProcessor
import time
import os

app = FastAPI()
device = torch.device('cpu')
model_checkpoint = 'google/vit-base-patch16-224'
image_processor = AutoImageProcessor.from_pretrained(model_checkpoint)

### Loading models ###

root_dir = '10_11-ML_Model_Serving_Over_REST_API_for_Production/practice/ml_model_rest_API_production/model'

sentiment_model = pipeline(
    task='text-classification',
    model=os.path.join(root_dir, 'sentiment_analysis'),
    device=device,
)
pose_model = pipeline(
    task='image-classification',
    model=os.path.join(root_dir, 'pose_classification'),
    device=device,
    image_processor=image_processor,
)

### End loading models ###

@app.post("/api/v1/classify_sentiment")
def sentiment_classification(data: NLPDataInput) -> NLPDataOutput:
    start = time.time()
    output = sentiment_model(data.text)
    end = time.time()
    pred_time = end - start

    labels = [
        x['label'] for x in output
    ]
    scores =[
        x['score'] for x in output
    ]

    return NLPDataOutput(
        model_name='TINYBERT_SENTIMENT_ANALYSIS',
        text=data.text,
        labels=labels,
        scores=scores,
        pred_time=pred_time,
    )

@app.post("/api/v1/classify_pose")
def pose_classification(data: ImageDataInput) -> ImageDataOutput:
    labels = []
    scores = []
    urls = []
    start = time.time()
    for url in data.url:
        prediction = pose_model(str(url))
        labels.append(
            max(prediction, key=lambda x: x['score'])['label']
        )
        scores.append(
            max(prediction, key=lambda x: x['score'])['score']
        )
        urls.append(url)
    end = time.time()
        
    return ImageDataOutput(
        model_name='Google-ViT-pose-classification',
        url=urls,
        labels=labels,
        scores=scores,
        pred_time=end-start,
    )

# Anyfile that is run on will have __name__ as __main__, else will be the module's name
# with this, we don't have to run command in terminal
if __name__ == "__main__":
    # uvicorn.run(app="app:app", port=8001, reload=True)
    uvicorn.run(app="app:app", port=8001, reload=False)