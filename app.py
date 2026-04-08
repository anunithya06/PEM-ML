import json
import pickle
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

BASE = Path(r"D:\Drive\Anu\MME\PEM ML PROJECT\flotation-app")

app = Flask(__name__, static_folder=str(BASE), static_url_path="")
CORS(app)

with open(BASE / "feature_cols.json", "r", encoding="utf-8") as f:
    feature_cols = json.load(f)

with open(BASE / "encoders.json", "r", encoding="utf-8") as f:
    encoders = json.load(f)

with open(BASE / "xgb_cu.pkl", "rb") as f:
    model_cu = pickle.load(f)

with open(BASE / "xgb_zn.pkl", "rb") as f:
    model_zn = pickle.load(f)

with open(BASE / "xgb_pb.pkl", "rb") as f:
    model_pb = pickle.load(f)

print("Expected feature columns:")
print(feature_cols)
print("Encoder keys:")
print(list(encoders.keys()))
for k, v in encoders.items():
    print(f"Allowed values for {k}: {list(v.keys())}")

def normalize_text(s):
    if s is None:
        return ""
    s = str(s).strip()
    s = s.replace("μ", "µ")
    s = s.replace("–", "-")
    s = s.replace("°", "°")
    return s

def normalize_key(s):
    s = normalize_text(s)
    return s.lower()

def encode_value(feature_name, value):
    if feature_name in encoders:
        mapping = encoders[feature_name]

        if str(value) in mapping:
            return mapping[str(value)]

        for key in mapping:
            if normalize_text(key).lower() == normalize_text(value).lower():
                return mapping[key]

        raise ValueError(
            f"Invalid category '{value}' for {feature_name}. Allowed values: {list(mapping.keys())}"
        )

    return value

@app.route("/")
def home():
    return send_from_directory(BASE, "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    print("Incoming payload:")
    print(data)

    normalized_data = {}
    for k, v in data.items():
        normalized_data[normalize_key(k)] = v

    row = []
    missing = []

    for col in feature_cols:
        norm_col = normalize_key(col)

        if norm_col not in normalized_data:
            missing.append(col)
            continue

        raw_val = normalized_data[norm_col]

        try:
            val = encode_value(col, raw_val)
            row.append(float(val))
        except Exception as e:
            return jsonify({
                "error": f"Invalid value for {col}: {raw_val}",
                "details": str(e)
            }), 400

    if missing:
        return jsonify({
            "error": "Missing fields",
            "missing": missing,
            "expected": feature_cols
        }), 400

    X = np.array([row], dtype=float)

    pred_cu = float(model_cu.predict(X)[0])
    pred_zn = float(model_zn.predict(X)[0])
    pred_pb = float(model_pb.predict(X)[0])

    return jsonify({
        "cu_recovery": round(pred_cu, 2),
        "zn_recovery": round(pred_zn, 2),
        "pb_recovery": round(pred_pb, 2)
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
