from transformers import pipeline
from PIL import Image

# General image classification model
classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224"
)

def detect_waste(image_path):
    image = Image.open(image_path).convert("RGB")

    predictions = classifier(image, top_k=3)

    return {
        "category": predictions[0]["label"],
        "confidence": round(predictions[0]["score"] * 100, 2),
        "predictions": predictions
    }
