
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
import torch

app = FastAPI(
    title="DistilBERT Sentiment API",
    description="REST API for sentiment classification"
)

MODEL_PATH = "saved_distilbert"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()


class PredictionRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "message": "DistilBERT Sentiment API is running"
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[0][prediction].item()

    sentiment = (
        "Positive" if prediction == 1 else "Negative"
    )

    return {
        "input_text": request.text,
        "sentiment": sentiment,
        "confidence": round(confidence, 4)
    }
