#!/usr/bin/env python3
"""
A tiny Flask HTTP server that wraps the disease prediction model.

How it works (quick tour for beginners):

1. When the server starts, we load the trained model from
   `best_disease_model.pkl` ONE TIME. Loading a model is slow, so we do it
   once at startup and then reuse it for every request.

2. Flask is a small library that lets us turn Python functions into web
   endpoints. Each function below that has `@app.route(...)` above it
   becomes a URL you can visit in a browser or call with `curl`.

3. We expose two endpoints:
     GET  /           -> a friendly welcome message + usage example
     POST /predict    -> send patient data as JSON, get a prediction back

How to run it:

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000/ in your browser.

How to call /predict from the command line:

    curl -X POST http://127.0.0.1:5000/predict ^
         -H "Content-Type: application/json" ^
         -d "{\"age\": 45, \"gender\": \"male\", \"blood_pressure\": 130, \"glucose_level\": 110, \"bmi\": 27.5, \"symptoms\": \"fatigue, thirst\"}"
"""

import sys

from flask import Flask, jsonify, request

# We reuse the helpers that already exist in predict_disease.py so we don't
# duplicate any logic. Think of it like importing tools from another file
# in the same folder.
from predict_disease import (
    _extract_model_and_features,
    _map_feature_values,
    resolve_model_path,
)

from joblib import load
import pandas as pd


# Create the Flask application object. `__name__` just tells Flask the
# name of the current module so it can find files relative to it.
app = Flask(__name__)


# ---------------------------------------------------------------------------
# CORS (Cross-Origin Resource Sharing).
# ---------------------------------------------------------------------------
# When a browser loads `webui/index.html` and that page tries to call this
# server, the browser will refuse unless the server explicitly says "it's
# OK for other origins to talk to me". The headers below do exactly that.
# This is a wide-open policy suitable for local development only — do NOT
# use it as-is on a public server.
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


# Browsers send a "preflight" OPTIONS request before a POST with JSON.
# We just need to answer it with 204 No Content and the CORS headers above.
@app.route("/predict", methods=["OPTIONS"])
def predict_preflight():
    return ("", 204)


# ---------------------------------------------------------------------------
# Load the model ONCE at startup.
# ---------------------------------------------------------------------------
# `resolve_model_path` looks for `best_disease_model.pkl` next to this file.
# `load(...)` reads the file back into a Python object (the trained model).
# `_extract_model_and_features` pulls out the actual model, the list of
# feature column names it expects, and any extra metadata.
MODEL_PATH = resolve_model_path(None)

# The model was pickled while `train_model.py` was running as `__main__`,
# so it references a helper called `_symptom_text` that Python expects to
# find inside `__main__`. When we run `app.py`, *this* file is `__main__`
# and that helper is not here. We import it from `train_model` and attach
# it to the current `__main__` module so joblib can unpickle the model.
try:
    from train_model import _symptom_text as _train_symptom_text

    setattr(sys.modules["__main__"], "_symptom_text", _train_symptom_text)
except Exception:
    # If the helper is not needed (e.g. a newer model artifact), just move on.
    pass

_artifact = load(MODEL_PATH)
MODEL, FEATURE_COLUMNS, METADATA = _extract_model_and_features(_artifact)


# A small helper object that mimics the `args` Namespace that
# `_map_feature_values` expects. Using a class keeps things readable.
class _Args:
    def __init__(self, age, gender, blood_pressure, glucose_level, bmi, symptoms):
        self.age = age
        self.gender = gender
        self.blood_pressure = blood_pressure
        self.glucose_level = glucose_level
        self.bmi = bmi
        self.symptoms = symptoms


@app.route("/", methods=["GET"])
def home():
    """Friendly landing page. Visit http://127.0.0.1:5000/ to see this."""
    return jsonify(
        {
            "message": "Disease Prediction API is running.",
            "endpoints": {
                "GET /": "this help message",
                "POST /predict": "send patient data, receive a prediction",
            },
            "example_request_body": {
                "age": 45,
                "gender": "male",
                "blood_pressure": 130,
                "glucose_level": 110,
                "bmi": 27.5,
                "symptoms": "fatigue, thirst",
            },
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Expects a JSON body like:
        {
          "age": 45,
          "gender": "male",
          "blood_pressure": 130,
          "glucose_level": 110,
          "bmi": 27.5,
          "symptoms": "fatigue, thirst"
        }

    Returns a JSON object containing the predicted class and, when the
    model supports it, the probability of each class.
    """
    # `request.get_json()` reads the JSON body the client sent us.
    # `silent=True` makes it return `None` instead of crashing if the body
    # is missing or not valid JSON.
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON."}), 400

    # The six fields the model needs. If any are missing we tell the user.
    required = ["age", "gender", "blood_pressure", "glucose_level", "bmi", "symptoms"]
    missing = [field for field in required if field not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    # Build the same kind of single-row DataFrame that the CLI script builds.
    try:
        args = _Args(
            age=float(data["age"]),
            gender=str(data["gender"]),
            blood_pressure=float(data["blood_pressure"]),
            glucose_level=float(data["glucose_level"]),
            bmi=float(data["bmi"]),
            symptoms=str(data["symptoms"]),
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid field value: {exc}"}), 400

    row = _map_feature_values(FEATURE_COLUMNS, args)
    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    # Ask the model for a prediction.
    predicted = MODEL.predict(input_df)[0]

    # Build the response step by step.
    response = {
        "predicted_class": str(predicted),
        "focused_disease": METADATA.get("focused_disease"),
    }

    # Some models can also report a probability for each class. If ours
    # can, include those numbers so the caller sees the model's confidence.
    if hasattr(MODEL, "predict_proba"):
        probabilities = MODEL.predict_proba(input_df)[0]
        classes = list(getattr(MODEL, "classes_", []))
        if classes and len(classes) == len(probabilities):
            response["class_probabilities"] = {
                str(cls): float(prob) for cls, prob in zip(classes, probabilities)
            }

    return jsonify(response)


if __name__ == "__main__":
    # `debug=True` auto-reloads the server when you edit this file and
    # prints nicer error pages. Turn it off before deploying anywhere real.
    app.run(host="127.0.0.1", port=5000, debug=True)
