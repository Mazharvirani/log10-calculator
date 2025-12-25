from flask import Flask, request, jsonify, render_template
import torch
import numpy as np
import torch.nn as nn

class LogPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

model = LogPredictor()
model.load_state_dict(torch.load("log_model_minimal.pth", map_location="cpu"))
model.eval()

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    x_val = float(request.json["number"])
    if x_val <= 0:
        return jsonify({"error": "Input must be > 0"})

    x_ln = np.log([[x_val]])
    x_tensor = torch.tensor(x_ln, dtype=torch.float32)

    with torch.no_grad():
        y_pred = model(x_tensor).item()

    return jsonify({
        "input": x_val,
        "log10": round(y_pred, 6)
    })

if __name__ == "__main__":
    app.run(debug=True)
