from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image
from transformers import pipeline
from pathlib import Path
import uuid
import os

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# SIX CATEGORIES INCLUDING UNKNOWN / OTHER

WASTE_LABELS = [
    "plastic waste such as plastic bottles, bags and containers",
    "paper waste such as newspapers, cardboard and paper sheets",
    "metal waste such as aluminium cans and metal scraps",
    "glass waste such as glass bottles and containers",
    "organic food waste such as fruit peels, vegetable scraps and leftovers",
    "an image of other objects or materials that are not plastic, paper, metal, glass or organic waste"
]

# WASTE INFORMATION

WASTE_INFO = {
    "plastic": {
        "category": "Plastic Waste",
        "description": "Waste made from plastic materials.",
        "disposal": "Keep plastic waste separate. Clean and dry recyclable items before disposal.",
        "recycling": "Plastic bottles and containers may be sent to authorised recycling centres.",
        "reuse": "Reuse suitable plastic bottles as planters or pen holders.",
        "products": "Recycled plastic pots, storage containers and recycled plastic products."
    },

    "paper": {
        "category": "Paper Waste",
        "description": "Waste made from paper and cardboard.",
        "disposal": "Keep paper dry and separate from wet and food waste.",
        "recycling": "Clean paper and cardboard can be sent for paper recycling.",
        "reuse": "Reuse paper for notes, crafts and cardboard organisers.",
        "products": "Recycled notebooks, paper bags and cardboard organisers."
    },

    "metal": {
        "category": "Metal Waste",
        "description": "Waste containing recyclable metal materials.",
        "disposal": "Separate metal cans and scrap. Handle sharp edges carefully.",
        "recycling": "Send recyclable metal to an authorised scrap or recycling centre.",
        "reuse": "Suitable clean metal containers can be reused for storage.",
        "products": "Recycled metal containers and metal household products."
    },

    "glass": {
        "category": "Glass Waste",
        "description": "Waste made from glass bottles and containers.",
        "disposal": "Keep glass separate and handle broken glass carefully.",
        "recycling": "Reusable and recyclable glass can be given to a suitable collection centre.",
        "reuse": "Clean, undamaged glass jars can be reused for storage.",
        "products": "Recycled glass jars, bottles and decorative products."
    },

    "organic": {
        "category": "Organic Waste",
        "description": "Biodegradable food and plant waste.",
        "disposal": "Separate food scraps from dry waste.",
        "recycling": "Suitable organic waste can be converted into compost or biogas.",
        "reuse": "Suitable fruit and vegetable scraps can be used to make compost.",
        "products": "Compost and organic manure for plants."
    },

    "other": {
        "category": "Unknown / Other Waste",
        "description": "The uploaded image does not clearly match the five supported waste categories.",
        "disposal": "Identify the material before disposal. Keep unknown waste separate until it can be identified.",
        "recycling": "Recycling depends on the actual material. Check with an authorised waste collection centre.",
        "reuse": "Reuse only when the material and its condition are known to be safe.",
        "products": "No product suggestion is available until the material is identified."
    }
}

# LOAD AI MODEL

classifier = None


def get_classifier():
    global classifier

    if classifier is None:
        classifier = pipeline(
            "zero-shot-image-classification",
            model="openai/clip-vit-base-patch32"
        )

    return classifier


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":
        return render_template("index.html")

    image = request.files.get("image")

    if not image or not image.filename:
        return render_template(
            "index.html",
            message="Please select a waste image."
        )

    if not allowed_file(image.filename):
        return render_template(
            "index.html",
            message="Upload JPG, JPEG, PNG or WEBP images only."
        )

    filename = secure_filename(image.filename)

    if not filename:
        return render_template(
            "index.html",
            message="Invalid filename."
        )

    extension = filename.rsplit(".", 1)[1].lower()
    unique_filename = f"{uuid.uuid4().hex}.{extension}"
    image_path = UPLOAD_FOLDER / unique_filename

    try:
        image.save(str(image_path))

        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            img = img.convert("RGB")

            predictions = get_classifier()(
                img,
                candidate_labels=WASTE_LABELS
            )

        best_prediction = predictions[0]
        predicted_label = best_prediction["label"]

        # IDENTIFY CATEGORY

        if "plastic waste" in predicted_label:
            key = "plastic"

        elif "paper waste" in predicted_label:
            key = "paper"

        elif "metal waste" in predicted_label:
            key = "metal"

        elif "glass waste" in predicted_label:
            key = "glass"

        elif "organic food waste" in predicted_label:
            key = "organic"

        else:
            key = "other"

        info = WASTE_INFO[key]

        return render_template(
            "index.html",
            uploaded_image=f"/static/uploads/{unique_filename}",
            category=info["category"],
            confidence=round(best_prediction["score"] * 100, 2),
            description=info["description"],
            disposal=info["disposal"],
            recycling=info["recycling"],
            reuse=info["reuse"],
            products=info["products"],
            predictions=predictions
        )

    except Exception:
        app.logger.exception("Waste detection failed")

        return render_template(
            "index.html",
            message="Detection failed. Check your internet connection and try again."
        )


@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        message="Image is too large. Please upload an image below 10 MB."
    ), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5006))
    app.run(host="0.0.0.0", port=port)