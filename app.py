
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
import cv2
import joblib
import os

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)
CORS(app, origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173"
])

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Project folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained AI models
print("Loading AI models...")

rf_model = joblib.load(
    os.path.join(BASE_DIR, "random_forest_model.pkl")
)

cnn_model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "cnn_model.keras")
)

thresholds = joblib.load(
    os.path.join(BASE_DIR, "model_thresholds.pkl")
)

print("AI models loaded successfully!")


# Home API
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Skin Cancer Detection API is running",
        "status": "success"
    })


# Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image"
        }), 400

    file = request.files["image"]

    model_name = request.form.get("model", "cnn")

    if model_name not in ["cnn", "random_forest"]:
        return jsonify({
            "error": "Invalid model selected"
        }), 400

    try:
        # Read uploaded image
        image = Image.open(file.stream).convert("RGB")
        image = np.array(image)

        # Random Forest prediction
        if model_name == "random_forest":

            processed = cv2.resize(image, (64, 64))

            processed = processed.astype("float32") / 255.0

            processed = processed.reshape(1, -1)

            probability = float(
                rf_model.predict_proba(processed)[0][1]
            )

            threshold = thresholds["random_forest"]
            model_used = "Random Forest"
            accuracy = 93.26

        # CNN prediction
        else:

            processed = cv2.resize(
                image, (224, 224),
                interpolation=cv2.INTER_NEAREST
            )

            processed = processed.astype("float32")

            processed = preprocess_input(processed)

            processed = np.expand_dims(processed, axis=0)

            probability = float(
                cnn_model.predict(processed, verbose=0)[0][0]
            )

            threshold = thresholds["cnn"]
            model_used = "CNN MobileNetV2"
            accuracy = 95.91

        # Final model classification
        if probability >= threshold:
            result = "Malignant"
        else:
            result = "Benign"

        return jsonify({
            "prediction": result,
            "model": model_used,
            "malignant_score": round(probability * 100, 2),
            "threshold": round(float(threshold), 2),
            "test_accuracy": accuracy,
            "disclaimer": (
                "Educational AI prediction only. "
                "This is not a medical diagnosis. "
                "Consult a qualified dermatologist."
            )
        })

    except Exception as e:

        print("Prediction error:", e)

        return jsonify({
            "error": "Unable to process the uploaded image"
        }), 400


# Model performance API
@app.route("/performance", methods=["GET"])
def performance():

    return jsonify({
        "random_forest": {
            "accuracy": 93.26,
            "precision": 9.56,
            "recall": 25.00,
            "f1_score": 0.1383,
            "roc_auc": 0.8431
        },

        "cnn": {
            "accuracy": 95.91,
            "precision": 17.53,
            "recall": 24.11,
            "f1_score": 0.2030,
            "roc_auc": 0.8286
        }
    })


# Run Flask server
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
