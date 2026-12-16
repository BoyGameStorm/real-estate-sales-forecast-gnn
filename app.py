import json
import os
import torch
from flask import Flask, render_template, jsonify
from ml.model import RealEstateGNN

app = Flask(__name__)

DATA_JSON = "data/mock_db.json"
DATASET_PT = "data/dataset.pt"
MODEL_PATH = "ml/gnn_model.pth"

def load_db():
    with open(DATA_JSON, "r", encoding="utf-8") as f:
        return json.load(f)

def load_model_and_data():
    data = torch.load(DATASET_PT, weights_only=False)
    model = RealEstateGNN(in_channels=data.x.shape[1])
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    with torch.no_grad():
        pred = model(data).squeeze().tolist()
    return data, pred

@app.route("/")
def index():
    db = load_db()
    data, pred = load_model_and_data()
    complexes = db["complexes"]
    for i, c in enumerate(complexes):
        c["predicted_units"] = round(float(pred[i]), 1)
    return render_template("index.html", complexes=complexes, news=db["news"][:15])

@app.route("/api/predict")
def api_predict():
    db = load_db()
    _, pred = load_model_and_data()
    return jsonify([
        {"complex": c["name"], "predicted_units": round(float(pred[i]), 1)}
        for i, c in enumerate(db["complexes"])
    ])

@app.route("/api/news")
def api_news():
    db = load_db()
    return jsonify(db["news"])

if __name__ == "__main__":
    app.run(debug=True, port=5000)