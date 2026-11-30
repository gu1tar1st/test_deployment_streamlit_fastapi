# pydantic model is mostly used for post/put, not get

# accept input params, output model evaluation result (accuracy, pred, etc.)
from pydantic import BaseModel, HttpUrl

## Input
class NLPDataInput(BaseModel):
    text: list[str]
    uid: str # can also check valid email with EmailStr from pydantic
class ImageDataInput(BaseModel):
    url: list[HttpUrl] # can also check valid URL with HttpUrl
    uid: str

## Output
class NLPDataOutput(BaseModel):
    model_name: str
    text: list[str]
    labels: list[str]
    scores: list[float]
    pred_time: float
class ImageDataOutput(BaseModel):
    model_name: str
    url: list[HttpUrl]
    labels: list[str]
    scores: list[float]
    pred_time: float