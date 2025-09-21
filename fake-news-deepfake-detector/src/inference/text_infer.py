from transformers import pipeline

class TextPredictor:
    def __init__(self, model_dir):
        self.classifier = pipeline("text-classification", model=model_dir, tokenizer=model_dir, return_all_scores=True)

    def predict(self, text):
        out = self.classifier(text)[0]
        return {"predictions": out}
