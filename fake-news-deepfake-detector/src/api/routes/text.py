from fastapi import APIRouter
from pydantic import BaseModel
from src.inference.text_infer import TextPredictor

router = APIRouter()
predictor = TextPredictor("./models/text/roberta-base")

class TextIn(BaseModel):
    text: str

@router.post("/predict")
def predict(payload: TextIn):
    return predictor.predict(payload.text)
